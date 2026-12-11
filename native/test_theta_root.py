#!/usr/bin/env python3
"""Check DNA spectral category scores from the experimental CUDA C API."""

import argparse
from ctypes import CDLL, POINTER, c_double, c_int
from ctypes.util import find_library
import random
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import Mock


def expected_category(values, left, right, fused, fma):
    size = len(values)
    add_product = fma if fused else lambda a, b, c: a * b + c
    first = [a * b for a, b in zip(values, left)]
    if size == 4 and right is None and fused:
        return fma(values[1], left[1], first[0]) + fma(values[3], left[3], first[2])
    partials = first[:4] if right is None else [first[i] * right[i] for i in range(4)]
    complete = size - size % 4
    for offset in range(4, complete, 4):
        for lane in range(4):
            i = offset + lane
            a, b = (values[i], left[i]) if right is None else (first[i], right[i])
            partials[lane] = add_product(a, b, partials[lane])
    if size != complete and right is None:
        partials[0] = add_product(values[complete], left[complete], partials[0])
    result = (partials[0] + partials[1]) + (partials[2] + partials[3])
    if size != complete and right is not None:
        result = add_product(first[complete], right[complete], result)
    return result


def root_symbol(library, supports_fma, model_states=None):
    expected = 3 if model_states is not None else 2 if supports_fma else 1
    abi = getattr(library, "iqgpu_theta_root_abi_version", None)
    if abi is None:
        raise RuntimeError("Theta root ABI query is missing. Build a spectral root library with ABI metadata.")
    abi.argtypes = []
    abi.restype = c_int
    observed = abi()
    if observed != expected:
        raise RuntimeError(f"Theta root ABI mismatch: requested {expected}, library exports {observed}")
    return library.iqgpu_theta_root_categories


def check(library, supports_fma, model_states=None):
    score = root_symbol(CDLL(library), supports_fma, model_states)
    integer_arguments = 4 + int(supports_fma) + int(model_states is not None)
    score.argtypes = [POINTER(c_double)] * 3 + [POINTER(c_int)] + [c_int] * integer_arguments + [POINTER(c_double)]
    score.restype = c_int
    fma = None
    if supports_fma:
        fma = CDLL(find_library("m")).fma
        fma.argtypes = [c_double] * 3
        fma.restype = c_double
    verified = 0
    states = model_states or 4
    for width in (1, 2, 4, 8):
        patterns = 37 * width
        for categories in (1, 2, 4, 8):
            modes = [(False, False), (True, False)]
            if supports_fma:
                modes.append((True, True))
            if model_states is not None and model_states != 4:
                modes.append((False, True))
            for tip, fused in modes:
                generator = random.Random(4249)
                count = patterns * categories * states
                state_count = min(states + 4, 64) if tip else 0
                first = (c_double * count)(*(generator.uniform(-1.0, 1.0) for _ in range(count)))
                second = None if tip else (c_double * count)(
                    *(generator.uniform(-1.0, 1.0) for _ in range(count)))
                coefficient_count = categories * states * max(1, state_count)
                coefficients = (c_double * coefficient_count)(
                    *(generator.uniform(-1.0, 1.0) for _ in range(coefficient_count)))
                observed = (c_int * patterns)(*(p % state_count for p in range(patterns))) if tip else None
                output = (c_double * (patterns * categories))()
                rounding = (int(fused),) if supports_fma else ()
                if model_states is not None:
                    rounding = (model_states, *rounding)
                operands = (first, second, coefficients, observed, state_count, patterns)
                status = score(*operands, width, categories, *rounding, output)
                if status != 0:
                    raise RuntimeError(f"CUDA score failed for width={width} categories={categories} tip={tip}")
                for pattern in range(patterns):
                    lane = pattern % width
                    batch = (pattern - lane) * categories
                    for category in range(categories):
                        offset = batch + category * width + lane
                        coefficient = ((observed[pattern] if tip else 0) * categories + category) * states
                        state_start = (batch + category * width) * states + lane
                        positions = range(state_start, state_start + states * width, width)
                        left = [first[i] for i in positions]
                        right = None if tip else [second[i] for i in positions]
                        expected = expected_category(coefficients[coefficient:coefficient + states],
                                                     left, right, fused, fma)
                        if struct.pack("=d", expected) != struct.pack("=d", output[offset]):
                            raise AssertionError((width, categories, tip, fused, pattern, category, expected, output[offset]))
                        verified += 1

                status = score(*operands, 3, categories, *rounding, output)
                assert status == -1, "Invalid SIMD width must be rejected"
                if tip:
                    observed[0] = state_count
                    status = score(*operands, width, categories, *rounding, output)
                    assert status == -1, "Invalid tip state must be rejected"
    return verified


class ThetaRootAbiTest(unittest.TestCase):
    def test_missing_abi_query_is_rejected_before_resolving_score_symbol(self):
        with self.assertRaisesRegex(RuntimeError, "ABI query is missing"):
            root_symbol(SimpleNamespace(), False)

    def test_wrong_abi_is_rejected_before_resolving_score_symbol(self):
        library = SimpleNamespace(iqgpu_theta_root_abi_version=Mock(return_value=3))
        with self.assertRaisesRegex(RuntimeError, "requested 2, library exports 3"):
            root_symbol(library, True)

    def test_matching_abi_returns_the_score_symbol(self):
        library = SimpleNamespace(iqgpu_theta_root_abi_version=Mock(return_value=3),
                                  iqgpu_theta_root_categories=Mock())
        self.assertIs(root_symbol(library, True, 20), library.iqgpu_theta_root_categories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", help="Path to the experimental libiqgpu_likelihood.so")
    parser.add_argument("--fma", action="store_true", help="Exercise the C API with selectable FMA rounding")
    parser.add_argument("--model-states", type=int, choices=(4, 20, 61), help="Exercise the multi-model C API")
    args = parser.parse_args()
    print(f"{check(args.library, args.fma or args.model_states is not None, args.model_states):,} "
          "CUDA category likelihoods match bitwise")

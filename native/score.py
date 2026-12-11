#!/usr/bin/env python3
"""Run the experimental native CUDA FP64 backend on the stage-one fixed inputs."""

import ctypes as ct
import heapq
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1"))
from beagle_score import (
    alignment_patterns, argument_parser, gamma_rates, model, operations_for, read_tree,
    parse_args, pointer, tip_lookup, transition_matrices,
)


class Operation(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in
                ("destination", "left", "left_matrix", "right", "right_matrix")]


class Result(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in ("log_likelihood", "first", "second")]


def make_plan(operations, tip_count):
    free_slots, active_slots, plan = [], {}, []
    slots = 0
    for step, item in enumerate(operations):
        children = [child if child >= tip_count else -child - 1
                    for child in (item.left, item.right)]
        allocated = [active_slots.pop(child) if child >= 0 else child for child in children]
        if step == len(operations) - 1:
            dest = -1
        elif free_slots:
            dest = heapq.heappop(free_slots)
        else:
            dest = slots
            slots += 1
        plan.append(Operation(dest, allocated[0], item.left_matrix, allocated[1], item.right_matrix))
        for slot in allocated:
            if slot >= 0:
                heapq.heappush(free_slots, slot)
        active_slots[item.destination] = dest
    return (Operation * len(plan))(*plan), slots


def load_library(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Native likelihood library does not exist: {path}")
    library = ct.CDLL(str(path.resolve()))
    ip = ct.c_int
    rp = ct.POINTER(ct.c_double)
    vp = ct.c_void_p
    for name in ("iqgpu_available", "iqgpu_runtime_failed", "iqgpu_take_cuda_failure"):
        function = getattr(library, name)
        function.argtypes = []
        function.restype = ip
    library.iqgpu_create.argtypes = [ip] * 6 + [
        ct.POINTER(Operation), ip, ct.POINTER(ct.c_uint64), rp, rp, rp,
    ]
    library.iqgpu_create.restype = vp
    library.iqgpu_set_matrices.argtypes = [vp, rp]
    library.iqgpu_set_matrices.restype = ip
    library.iqgpu_set_matrix.argtypes = [vp, ip, rp]
    library.iqgpu_set_matrix.restype = ip
    library.iqgpu_score.argtypes = [vp, rp, rp, ct.POINTER(Result), rp]
    library.iqgpu_score.restype = ip
    library.iqgpu_error.argtypes = []
    library.iqgpu_error.restype = ct.c_char_p
    library.iqgpu_destroy.argtypes = [vp]
    library.iqgpu_destroy.restype = None
    return library


def checked_array(name, array, dtype, shape, *, output=False):
    if not isinstance(array, np.ndarray) or array.dtype != np.dtype(dtype):
        raise TypeError(f"{name} must be a NumPy array of dtype {np.dtype(dtype)}")
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if output:
        if not (array.flags.c_contiguous and array.flags.aligned and array.flags.writeable):
            raise ValueError(f"{name} must be C-contiguous, aligned and writable")
        return array
    return np.require(array, requirements=["C", "A"])


def array_dimensions(name, array, ndim):
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    return array.shape


class Likelihood:
    def __init__(self, lib, masks, weights, pi, mix, matrices, ops, slots):
        (states,) = array_dimensions("frequencies", pi, 1)
        (categories,) = array_dimensions("category_weights", mix, 1)
        (patterns,) = array_dimensions("pattern_weights", weights, 1)
        tips, _ = array_dimensions("tip_masks", masks, 2)
        if isinstance(matrices, list):
            for matrix in matrices:
                checked_array("matrix", matrix, np.float64, (categories, states, states))
            matrices = np.stack(matrices)
        count, _, _, _ = array_dimensions("matrices", matrices, 4)
        self.matrix_shape = (categories, states, states)
        self.matrices_shape = (count, *self.matrix_shape)
        self.site_shape = (patterns,)
        masks = checked_array("tip_masks", masks, np.uint64, (tips, patterns))
        weights = checked_array("pattern_weights", weights, np.float64, self.site_shape)
        pi = checked_array("frequencies", pi, np.float64, (states,))
        mix = checked_array("category_weights", mix, np.float64, (categories,))
        matrices = checked_array("matrices", matrices, np.float64, self.matrices_shape)
        self.lib = lib
        self.handle = lib.iqgpu_create(
            states, categories, patterns, tips, slots, count, ops, len(ops),
            masks.ctypes.data_as(ct.POINTER(ct.c_uint64)), pointer(weights), pointer(pi), pointer(mix))
        if not self.handle:
            raise RuntimeError(self.lib.iqgpu_error().decode())
        try:
            self.matrices(matrices)
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.handle:
            self.lib.iqgpu_destroy(self.handle)
            self.handle = None

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.iqgpu_error().decode())

    def matrices(self, matrices):
        matrices = checked_array("matrices", matrices, np.float64, self.matrices_shape)
        self.check(self.lib.iqgpu_set_matrices(self.handle, pointer(matrices)))

    def update_matrix(self, index, matrix):
        matrix = checked_array("matrix", matrix, np.float64, self.matrix_shape)
        self.check(self.lib.iqgpu_set_matrix(self.handle, index, pointer(matrix)))

    def score(self, first=None, second=None, site_log_likelihoods=None):
        result = Result()
        if (first is None) != (second is None):
            raise ValueError("first and second derivative matrices must be provided together")
        if first is not None:
            first = checked_array("first", first, np.float64, self.matrix_shape)
            second = checked_array("second", second, np.float64, self.matrix_shape)
        if site_log_likelihoods is not None:
            site_log_likelihoods = checked_array(
                "site_log_likelihoods", site_log_likelihoods, np.float64, self.site_shape, output=True)
        self.check(self.lib.iqgpu_score(
            self.handle, pointer(first) if first is not None else None,
            pointer(second) if second is not None else None, ct.byref(result),
            pointer(site_log_likelihoods) if site_log_likelihoods is not None else None))
        return result

def marginal_derivatives(length, rates, sqrt_freq, eigenvalues, eigenvectors):
    rate = rates[:, None] * eigenvalues[None, :]
    exponent = np.exp(length * rate)
    return [
        np.ascontiguousarray(
            ((eigenvectors[None, :, :] * (exponent * rate ** order)[:, None, :]) @ eigenvectors.T)
            * sqrt_freq[None, None, :] / sqrt_freq[None, :, None])
        for order in (1, 2)
    ]


def main():
    parser = argument_parser(__doc__, library_help="Path to libiqgpu_likelihood.so")
    parser.add_argument("--derivatives", action="store_true")
    args = parse_args(parser)
    if args.backend != "cuda":
        parser.error("the native experimental backend requires --backend cuda")
    if args.compact_tips:
        parser.error("--compact-tips is a BEAGLE option. Native CUDA already packs tip masks.")
    if os.environ.get("OPENBLAS_NUM_THREADS") not in {"1", None}:
        print("Set OPENBLAS_NUM_THREADS=1 for comparable setup measurements.", file=sys.stderr)
    begin = time.perf_counter()
    alphabet, pi, sqrt_pi, eigenvalues, eigenvectors = model(args)
    file_format = args.format or ("phylip" if args.alignment.suffix == ".phy" else "fasta")
    names, data, weights = alignment_patterns(args.alignment, file_format, alphabet)
    lookup = tip_lookup(alphabet)
    symbols = np.unique(data)
    if np.isnan(lookup[symbols]).any():
        raise ValueError("Unsupported alignment symbol")
    bit_values = 1 << np.arange(len(alphabet), dtype=np.uint64)
    masks_by_byte = np.nan_to_num(lookup, nan=0).astype(np.uint64) @ bit_values
    masks = masks_by_byte[data]
    operations, lengths, _ = operations_for(read_tree(args.tree), names)
    plan, slots = make_plan(operations, len(names))
    rates = gamma_rates(args.alpha, args.categories)
    def recompute_matrices():
        return np.ascontiguousarray(transition_matrices(lengths, rates, sqrt_pi, eigenvalues, eigenvectors))

    matrices = recompute_matrices()
    mix = np.full(len(rates), 1.0 / len(rates))
    length = lengths[plan[-1].right_matrix]
    derivative_args = marginal_derivatives(length, rates, sqrt_pi, eigenvalues, eigenvectors)
    preparation_seconds = time.perf_counter() - begin
    lib = load_library(args.library)
    scores, setup_times, runtimes = [], [], []
    requested = (derivative_args if args.derivatives else [])
    for begin_pattern in range(0, len(weights), args.chunk_patterns):
        chunk = slice(begin_pattern, begin_pattern + args.chunk_patterns)
        start = time.perf_counter()
        with Likelihood(lib, np.ascontiguousarray(masks[:, chunk]), weights[chunk], pi, mix,
                        matrices, plan, slots) as context:
            setup_times.append(time.perf_counter() - start)
            context.score(*requested)
            timings = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                if args.recompute_matrices:
                    context.matrices(recompute_matrices())
                result = context.score(*requested)
                timings.append(time.perf_counter() - start)
            scores.append(result)
            runtimes.append(timings)
    elapsed = np.sum(runtimes, axis=0)
    print(json.dumps({
        "backend": "native_cuda", "model": args.model, "taxa": len(names),
        "sites": int(weights.sum()), "patterns": len(weights), "batches": len(scores),
        "chunk_patterns": args.chunk_patterns, "partial_slots": slots, "root_right_length": length,
        "used_derivatives": args.derivatives,
        "recomputed_matrices": args.recompute_matrices,
        "timing_scope": ("recompute_matrices_and_score" if args.recompute_matrices else
                         "cached_sides_with_derivatives" if args.derivatives else "full_prune_and_sum"),
        "log_likelihood": math.fsum(item.log_likelihood for item in scores),
        "first_derivative": math.fsum(item.first for item in scores),
        "second_derivative": math.fsum(item.second for item in scores),
        "preparation_seconds": preparation_seconds, "setup_seconds": math.fsum(setup_times),
        "repeated_score_seconds": elapsed.tolist(), "median_score_seconds": float(np.median(elapsed)),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

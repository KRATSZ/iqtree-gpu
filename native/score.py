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
    Phylo, alignment_patterns, argument_parser, gamma_rates, model, operations_for,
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
    library = ct.CDLL(str(path.resolve()))
    ip = ct.c_int
    rp = ct.POINTER(ct.c_double)
    vp = ct.c_void_p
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


class Likelihood:
    def __init__(self, lib, masks, weights, pi, mix, matrices, ops, slots):
        self.lib = lib
        self.handle = lib.iqgpu_create(
            len(pi), len(mix), len(weights), masks.shape[0], slots, len(matrices), ops,
            len(ops), masks.ctypes.data_as(ct.POINTER(ct.c_uint64)), pointer(weights),
            pointer(pi), pointer(mix))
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
        self.check(self.lib.iqgpu_set_matrices(self.handle, pointer(np.ascontiguousarray(matrices))))

    def update_matrix(self, index, matrix):
        self.check(self.lib.iqgpu_set_matrix(self.handle, index, pointer(matrix)))

    def score(self, first=None, second=None, site_log_likelihoods=None):
        result = Result()
        first = pointer(first) if first is not None else None
        second = pointer(second) if second is not None else None
        site = pointer(site_log_likelihoods) if site_log_likelihoods is not None else None
        self.check(self.lib.iqgpu_score(self.handle, first, second, ct.byref(result), site))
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
    operations, lengths, _ = operations_for(Phylo.read(args.tree, "newick"), names)
    plan, slots = make_plan(operations, len(names))
    rates = gamma_rates(args.alpha, args.categories)
    matrices = np.ascontiguousarray(
        transition_matrices(lengths, rates, sqrt_pi, eigenvalues, eigenvectors)
    )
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
        "timing_scope": "cached_sides_with_derivatives" if args.derivatives else "full_prune_and_sum",
        "log_likelihood": math.fsum(item.log_likelihood for item in scores),
        "first_derivative": math.fsum(item.first for item in scores),
        "second_derivative": math.fsum(item.second for item in scores),
        "preparation_seconds": preparation_seconds, "setup_seconds": math.fsum(setup_times),
        "repeated_score_seconds": elapsed.tolist(), "median_score_seconds": float(np.median(elapsed)),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

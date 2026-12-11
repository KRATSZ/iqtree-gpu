#!/usr/bin/env python3
"""Evaluate fixed IQ-TREE GTR/WAG + discrete-gamma inputs with BEAGLE FP64."""

import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
from scipy.special import gammainc, gammaincinv


DNA = "ACGT"
AA = "ARNDCQEGHILKMFPSTWYV"
DNA_AMBIGUITY = dict(zip("MRWSYKVHDB", ("AC", "AG", "AT", "CG", "CT", "GT",
                                       "ACG", "ACT", "AGT", "CGT")))
AA_AMBIGUITY = {"B": "ND", "Z": "QE", "J": "IL"}
NONE = -1
FP64 = 1 << 1
SCALING_MANUAL = 1 << 6
SCALERS_LOG = 1 << 10
EIGEN_REAL = 1 << 4
INVERSE_STANDARD = 1 << 20
VECTOR_SSE = 1 << 11
THREADING_CPP = 1 << 30
PROCESSOR_CPU = 1 << 15
PROCESSOR_GPU = 1 << 16
FRAMEWORK_CUDA = 1 << 22
FRAMEWORK_CPU = 1 << 27


class Operation(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in (
        "destination", "write_scale", "read_scale", "left", "left_matrix",
        "right", "right_matrix",
    )]


class Details(ct.Structure):
    _fields_ = [
        ("index", ct.c_int), ("resource", ct.c_char_p), ("implementation", ct.c_char_p),
        ("description", ct.c_char_p), ("flags", ct.c_longlong),
    ]


def load_library(path):
    library = ct.CDLL(str(path.resolve()))
    integer, real = ct.c_int, ct.c_double
    ints, reals = ct.POINTER(integer), ct.POINTER(real)
    signatures = {
        "CreateInstance": [integer] * 9 + [ints, integer, ct.c_longlong, ct.c_longlong,
                                            ct.POINTER(Details)],
        "FinalizeInstance": [integer],
        "SetCPUThreadCount": [integer, integer],
        "SetTipPartials": [integer, integer, reals],
        "SetTipStates": [integer, integer, ints],
        "SetEigenDecomposition": [integer, integer, reals, reals, reals],
        "SetCategoryRates": [integer, reals],
        "UpdateTransitionMatrices": [integer, integer, ints, ints, ints, reals, integer],
        "SetTransitionMatrix": [integer, integer, reals, real],
        "SetCategoryWeights": [integer, integer, reals],
        "SetStateFrequencies": [integer, integer, reals],
        "SetPatternWeights": [integer, reals],
        "UpdatePartials": [integer, ct.POINTER(Operation), integer, integer],
        "ResetScaleFactors": [integer, integer],
        "AccumulateScaleFactors": [integer, ints, integer, integer],
        "CalculateRootLogLikelihoods": [integer, ints, ints, ints, ints, integer, reals],
        "GetSiteLogLikelihoods": [integer, reals],
    }
    for name, arguments in signatures.items():
        function = getattr(library, "beagle" + name)
        function.argtypes = arguments
        function.restype = integer
    library.beagleGetVersion.argtypes = []
    library.beagleGetVersion.restype = ct.c_char_p
    return library


def pointer(array):
    return array.ctypes.data_as(ct.POINTER(ct.c_double))


def require_success(result, operation):
    if result != 0:
        raise RuntimeError(f"BEAGLE {operation} failed with status {result}")


def gamma_rates(shape, categories):
    """Equal-probability bin means for a unit-mean Gamma, as in IQ-TREE +G."""
    if categories < 1 or not math.isfinite(shape) or shape <= 0:
        raise ValueError("Gamma requires a positive finite shape and at least one category")
    boundaries = gammaincinv(shape, np.arange(categories + 1) / categories)
    rates = categories * np.diff(gammainc(shape + 1, boundaries))
    if np.any(rates <= 0):
        raise ValueError("Gamma shape produces unrepresentable rate categories")
    return rates


def model(args):
    if args.model == "GTR":
        alphabet = DNA
        upper = np.triu_indices(len(alphabet), 1)
        exchange = np.zeros((4, 4))
        exchange[upper] = args.gtr_rates
        frequencies = np.asarray(args.gtr_frequencies)
    else:
        alphabet = AA
        if args.iqtree_source is None:
            raise ValueError("WAG requires --iqtree-source to load IQ-TREE's WAG matrix")
        source = (args.iqtree_source / "model/modelprotein.cpp").read_text()
        block = re.search(r"\bmodel\s+WAG\s*=([^;]+);", source)
        if block is None:
            raise ValueError("Could not find the WAG definition in the IQ-TREE source")
        coefficients = np.fromstring(block[1], sep=" ")
        if coefficients.size != 210:
            raise ValueError(f"Expected 210 WAG coefficients, got {coefficients.size}")
        exchange = np.zeros((20, 20))
        exchange[np.tril_indices(20, -1)] = coefficients[:190]
        frequencies = coefficients[190:]
    if not (np.all(np.isfinite(exchange)) and np.all(np.isfinite(frequencies))):
        raise ValueError("Nonfinite model coefficients")
    if np.any(frequencies <= 0) or not np.isclose(frequencies.sum(), 1.0, atol=1e-6):
        raise ValueError("Frequencies must be positive and sum to one")
    if np.any(exchange < 0) or not exchange.any():
        raise ValueError("Exchangeabilities must be nonnegative and include a positive rate")
    frequencies = frequencies / frequencies.sum()
    exchange += exchange.T
    generator = exchange * frequencies[None, :]
    np.fill_diagonal(generator, -generator.sum(axis=1))
    generator /= -np.dot(frequencies, np.diag(generator))
    sqrt_freq = np.sqrt(frequencies)
    symmetric = sqrt_freq[:, None] * generator / sqrt_freq[None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    tolerance = 64 * np.finfo(eigenvalues.dtype).eps * max(1.0, np.linalg.norm(symmetric, ord=np.inf))
    stationary = np.argmin(np.abs(eigenvalues))
    if abs(eigenvalues[stationary]) > tolerance or np.any(eigenvalues > tolerance):
        raise ValueError("Invalid reversible rate matrix eigenspectrum")
    eigenvalues[stationary] = 0.0
    np.minimum(eigenvalues, 0.0, out=eigenvalues)
    return alphabet, frequencies, sqrt_freq, eigenvalues, eigenvectors


def alignment_patterns(path, file_format, alphabet):
    from Bio import AlignIO

    alignment = AlignIO.read(path, file_format)
    names = [record.id for record in alignment]
    if len(names) != len(set(names)) or len(names) < 3:
        raise ValueError("Alignment must have at least three uniquely named taxa")
    aliases = (bytes.maketrans(b"U?-N.O~", b"TXXXXXX") if alphabet == DNA
               else bytes.maketrans(b"?-.~UO*", b"XXXXXXX"))
    rows = np.stack([
        np.frombuffer(str(record.seq).upper().encode("ascii").translate(aliases), dtype=np.uint8)
        for record in alignment
    ])
    if rows.shape[1] == 0:
        raise ValueError("Alignment is empty")
    columns = np.ascontiguousarray(rows.T)
    keys = columns.view(np.dtype((np.void, len(names)))).ravel()
    _, indices, counts = np.unique(keys, return_index=True, return_counts=True)
    return names, columns[indices].T.copy(), counts.astype(np.float64)


def tip_lookup(alphabet):
    table = np.full((256, len(alphabet)), np.nan)
    for index, symbol in enumerate(alphabet):
        table[ord(symbol)] = np.eye(len(alphabet))[index]
    ambiguity = DNA_AMBIGUITY | {"U": "T"} if alphabet == DNA else AA_AMBIGUITY
    for symbol, possibilities in ambiguity.items():
        table[ord(symbol)] = [float(state in possibilities) for state in alphabet]
    for unknown in ("-?NX." if alphabet == DNA else "-?XUO*."):
        table[ord(unknown)] = 1.0
    return table


def read_tree(path):
    from Bio import Phylo

    return Phylo.read(path, "newick")


def operations_for(tree, names):
    leaf_names = [tip.name for tip in tree.get_terminals()]
    if len(leaf_names) != len(names) or set(leaf_names) != set(names):
        raise ValueError("Newick leaf names and alignment IDs must agree exactly")
    name_index = {name: index for index, name in enumerate(names)}
    identifiers, lengths, operations = {}, {}, []

    def combine(left, right):
        dest = len(names) + len(operations)
        operations.append(Operation(dest, len(operations), NONE, left, left, right, right))
        lengths[dest] = 0.0
        return dest

    for clade in tree.find_clades(order="postorder"):
        if clade.is_terminal():
            node = name_index[clade.name]
        else:
            children = [identifiers[child] for child in clade.clades]
            if len(children) < 2:
                raise ValueError("Unary nodes are unsupported")
            node = children[0]
            for child in children[1:]:
                node = combine(node, child)
        identifiers[clade] = node
        length = clade.branch_length
        if clade is not tree.root and (length is None or not math.isfinite(length) or length < 0):
            raise ValueError("Every non-root branch must have a finite nonnegative length")
        lengths[node] = length
    root = identifiers[tree.root]
    return (Operation * len(operations))(*operations), [lengths[i] for i in range(root)], root


def transition_matrices(lengths, rates, sqrt_freq, eigenvalues, eigenvectors):
    matrices = []
    for length in lengths:
        if length == 0.0:
            matrices.append(np.repeat(np.eye(len(sqrt_freq))[None, :, :], len(rates), axis=0))
            continue
        if not math.isfinite(length) or length < 0:
            raise ValueError("Branch length must be finite and nonnegative")
        # Multiply by the eigenvalues first so stationary modes stay at exp(0).
        exponent = np.exp(length * (rates[:, None] * eigenvalues[None, :]))
        matrix = ((eigenvectors[None, :, :] * exponent[:, None, :]) @ eigenvectors.T)
        matrix *= sqrt_freq[None, None, :] / sqrt_freq[None, :, None]
        tolerance = 1e-12
        if not np.isfinite(matrix).all() or np.any(matrix < -tolerance):
            raise ValueError("Transition matrix contains nonfinite or negative entries")
        np.maximum(matrix, 0.0, out=matrix)
        if not np.allclose(matrix.sum(axis=-1), 1.0, rtol=0, atol=tolerance):
            raise ValueError("Transition matrix rows must sum to one")
        matrices.append(np.ascontiguousarray(matrix))
    return matrices


def evaluate_batch(lib, args, data, weights, lookup, frequencies, categories, matrices,
                   operations, root, rate_model=None):
    started = time.perf_counter()
    details = Details()
    requirement = FP64 | SCALING_MANUAL | SCALERS_LOG
    if args.backend == "cuda":
        requirement |= PROCESSOR_GPU | FRAMEWORK_CUDA
        preference = 0
    else:
        requirement |= PROCESSOR_CPU | FRAMEWORK_CPU
        if args.threads > 1:
            requirement |= THREADING_CPP
        preference = VECTOR_SSE
    if rate_model is not None:
        requirement |= EIGEN_REAL | INVERSE_STANDARD
    compact_tips = 0
    if getattr(args, "compact_tips", False):
        counts = lookup.sum(axis=1)
        if np.all(np.isin(counts[np.unique(data)], [1, len(frequencies)])):
            compact_tips = data.shape[0]
            state_indices = np.where(counts == 1, np.nan_to_num(lookup).argmax(axis=1),
                                     len(frequencies)).astype(np.intc)
    instance = lib.beagleCreateInstance(
        data.shape[0], root + 1 - compact_tips, compact_tips,
        len(frequencies), len(weights), 1, len(matrices),
        categories, len(operations) + 1, None, 0, preference, requirement, ct.byref(details))
    if instance < 0:
        raise RuntimeError(f"BEAGLE failed to allocate a {args.backend} FP64 instance: {instance}")

    def call(operation, *arguments):
        require_success(getattr(lib, "beagle" + operation)(instance, *arguments), operation)

    try:
        if details.flags & requirement != requirement:
            raise RuntimeError(f"BEAGLE selected flags {details.flags:#x}, required {requirement:#x}")
        if args.backend == "cpu" and args.threads > 1:
            call("SetCPUThreadCount", args.threads)
        for index, tip in enumerate(data):
            if compact_tips:
                states = state_indices[tip]
                call("SetTipStates", index, states.ctypes.data_as(ct.POINTER(ct.c_int)))
            else:
                partial = lookup[tip]
                call("SetTipPartials", index, pointer(partial))
        if rate_model is None:
            for index, matrix in enumerate(matrices):
                call("SetTransitionMatrix", index, pointer(matrix), 1.0)
        else:
            eigenvalues, vectors, inverse, rates, lengths = rate_model
            matrix_ids = (ct.c_int * len(matrices))(*range(len(matrices)))
            call("SetCategoryRates", pointer(rates))
            call("SetEigenDecomposition", 0, pointer(vectors), pointer(inverse), pointer(eigenvalues))
        call("SetPatternWeights", pointer(weights))
        call("SetStateFrequencies", 0, pointer(frequencies))
        category_weights = np.full(categories, 1.0 / categories)
        call("SetCategoryWeights", 0, pointer(category_weights))
        scales = (ct.c_int * len(operations))(*range(len(operations)))
        root_index, buffer_zero, total_scale = ct.c_int(root), ct.c_int(0), ct.c_int(len(operations))
        likelihood = ct.c_double()
        setup = time.perf_counter() - started

        def score():
            if rate_model is not None:
                call("UpdateTransitionMatrices", 0, matrix_ids, None, None, pointer(lengths), len(matrices))
            call("UpdatePartials", operations, len(operations), NONE)
            call("ResetScaleFactors", total_scale.value)
            call("AccumulateScaleFactors", scales, len(scales), total_scale.value)
            call("CalculateRootLogLikelihoods", ct.byref(root_index), ct.byref(buffer_zero),
                 ct.byref(buffer_zero), ct.byref(total_scale), 1, ct.byref(likelihood))
            if not math.isfinite(likelihood.value):
                raise RuntimeError("BEAGLE returned a nonfinite root log likelihood")

        score()
        timings = []
        wall_start = time.time()
        for _ in range(args.repeats):
            start = time.perf_counter()
            score()
            timings.append(time.perf_counter() - start)
        info = {"resource": details.resource.decode(), "implementation": details.implementation.decode(),
                "flags": details.flags, "compact_tips": compact_tips,
                "timed_window_unix": [wall_start, time.time()]}
        return likelihood.value, setup, timings, info
    finally:
        pending = sys.exc_info()[0] is not None
        status = lib.beagleFinalizeInstance(instance)
        if not pending:
            require_success(status, "FinalizeInstance")


def argument_parser(description=__doc__, *, library_help="Path to libhmsbeagle.so"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--format", choices=("fasta", "phylip", "phylip-relaxed"))
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True, help=library_help)
    parser.add_argument("--backend", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--model", required=True, choices=("GTR", "WAG"))
    parser.add_argument("--iqtree-source", type=Path)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--categories", type=int, default=4)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--chunk-patterns", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--recompute-matrices", action="store_true",
                        help="Include BEAGLE's eigen transition update in each timed evaluation")
    parser.add_argument("--compact-tips", action="store_true",
                        help="Use compact tip states for batches without partial ambiguity")
    parser.add_argument("--gtr-rates", type=float, nargs=6, default=[1.2, 3.0, 0.8, 0.9, 2.5, 1.0])
    parser.add_argument("--gtr-frequencies", type=float, nargs=4, default=[0.27, 0.23, 0.22, 0.28])
    return parser


def parse_args(parser=None):
    parser = parser or argument_parser()
    result = parser.parse_args()
    if min(result.threads, result.chunk_patterns, result.repeats) < 1:
        parser.error("threads, chunk-patterns and repeats must be positive")
    return result


def main():
    args = parse_args()
    begin = time.perf_counter()
    file_format = args.format or ("phylip" if args.alignment.suffix == ".phy" else "fasta")
    alphabet, frequencies, sqrt_freq, eigenvalues, eigenvectors = model(args)
    names, data, weights = alignment_patterns(args.alignment, file_format, alphabet)
    lookup = tip_lookup(alphabet)
    symbols = np.unique(data)
    if np.any(np.isnan(lookup[symbols])):
        unknown = [chr(item) for item in symbols if np.isnan(lookup[item]).any()]
        raise ValueError(f"Unsupported alignment symbols: {unknown}")
    operations, lengths, root = operations_for(read_tree(args.tree), names)
    rates = gamma_rates(args.alpha, args.categories)
    matrices = transition_matrices(lengths, rates, sqrt_freq, eigenvalues, eigenvectors)
    preparation_seconds = time.perf_counter() - begin
    library = load_library(args.library)
    rate_model = None
    if args.recompute_matrices:
        rate_model = (
            eigenvalues, np.ascontiguousarray(eigenvectors / sqrt_freq[:, None]),
            np.ascontiguousarray(eigenvectors.T * sqrt_freq[None, :]), rates, np.asarray(lengths),
        )
    scores, setup_times, runtimes, windows, resources = [], [], [], [], []
    for begin_pattern in range(0, len(weights), args.chunk_patterns):
        chunk = slice(begin_pattern, begin_pattern + args.chunk_patterns)
        score, setup, timings, info = evaluate_batch(
            library, args, data[:, chunk], weights[chunk], lookup, frequencies, args.categories,
            matrices, operations, root, rate_model)
        windows.append(info.pop("timed_window_unix"))
        resources.append(info)
        scores.append(score)
        setup_times.append(setup)
        runtimes.append(timings)
    elapsed = np.sum(runtimes, axis=0)
    print(json.dumps({
        "library_version": library.beagleGetVersion().decode(),
        "backend": args.backend, "taxa": len(names), "sites": int(weights.sum()),
        "patterns": len(weights), "batches": len(scores), "model": args.model,
        "requested_cpu_threads": args.threads if args.backend == "cpu" else None,
        "chunk_patterns": args.chunk_patterns, "recomputed_matrices": args.recompute_matrices,
        "timed_windows_unix": windows,
        "alpha": args.alpha, "category_rates": rates.tolist(),
        "log_likelihood": math.fsum(scores), "resource": resources[0], "batch_resources": resources,
        "preparation_seconds": preparation_seconds, "setup_seconds": math.fsum(setup_times),
        "repeated_score_seconds": elapsed.tolist(), "median_score_seconds": float(np.median(elapsed)),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

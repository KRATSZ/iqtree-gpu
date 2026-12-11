"""Run the 66 FP64 boundary cases against a built CUDA likelihood library."""

import ctypes as C
from collections import Counter
from decimal import Decimal, localcontext
import math
from pathlib import Path
import sys


Int = C.c_int
Double = C.c_double
DoublePtr = C.POINTER(Double)
Handle = C.c_void_p
Mask = C.c_uint64
PATTERNS = 65
WEIGHTS = [1 + i % 3 for i in range(PATTERNS)]
MIN_SUBNORMAL = math.ulp(0.0)


class Operation(C.Structure):
    _fields_ = [(name, Int) for name in ("dst", "left", "left_matrix", "right", "right_matrix")]


class Result(C.Structure):
    _fields_ = [(name, Double) for name in ("logl", "first", "second")]


def doubles(values):
    return (Double * len(values))(*values)


def open_library(path):
    lib = C.CDLL(str(path.resolve()))
    lib.iqgpu_create.argtypes = [Int] * 6 + [C.POINTER(Operation), Int, C.POINTER(Mask)] + [DoublePtr] * 3
    lib.iqgpu_create.restype = Handle
    lib.iqgpu_error.restype = C.c_char_p
    lib.iqgpu_set_matrices.argtypes = [Handle, DoublePtr]
    lib.iqgpu_set_matrix.argtypes = [Handle, Int, DoublePtr]
    lib.iqgpu_score.argtypes = [Handle, DoublePtr, DoublePtr, C.POINTER(Result), DoublePtr]
    lib.iqgpu_destroy.argtypes = [Handle]
    lib.iqgpu_destroy.restype = None
    return lib


def reference(states, left, right, first, second, tips):
    # Evaluate the three-tip tree using the exact binary64 coefficients.
    with localcontext() as context:
        context.prec = 100
        left = [Decimal.from_float(x) for x in left]
        pi = Decimal.from_float(1.0 / states)
        a, b, c = tips
        partial = [left[j * states + a] * left[j * states + b] for j in range(states)]
        outer = [pi * sum(left[k * states + j] * partial[j] for j in range(states))
                 for k in range(states)]

        def root(matrix):
            return sum(value * Decimal.from_float(matrix[k * states + c])
                       for k, value in enumerate(outer))

        likelihood = root(right)
        d1 = root(first) / likelihood
        d2 = root(second) / likelihood - d1 * d1
        return tuple(map(float, (likelihood.ln(), d1, d2)))


def measure(lib, ctx, label, left, right, states, tips, full_upload_rc, stochastic=False):
    expected_rejection = "subnormal" if any(0 < abs(x) < sys.float_info.min for x in left + right) else ""
    rc = full_upload_rc if full_upload_rc else lib.iqgpu_set_matrix(ctx, 1, doubles(right))
    # The data have the same tip states for every pattern, so weighted totals
    # divided by total weight also give the per-site derivative values.
    first = [x * 2 for x in right]
    second = [x * 5 for x in right]
    expected = reference(states, left, right, first, second, tips)
    max_site_error = math.inf
    delta = (math.inf,) * 3
    if not rc:
        for with_derivatives in ((False, True) if stochastic else (True,)):
            result = Result()
            sites = (Double * PATTERNS)()
            rc = lib.iqgpu_score(ctx, doubles(first) if with_derivatives else None,
                                 doubles(second) if with_derivatives else None, C.byref(result), sites)
            if rc:
                break
            observed = tuple(value / sum(WEIGHTS) for value in (result.logl, result.first, result.second))
            max_site_error = max((abs(site - expected[0]) if math.isfinite(site) else math.inf)
                                 for site in sites)
            delta = tuple(abs(gpu - cpu) if math.isfinite(gpu) else math.inf
                          for gpu, cpu in zip(observed, expected))
            if max_site_error > 1e-9 or delta[0] > 1e-9:
                break
    diagnostic = lib.iqgpu_error().decode() if rc else ""
    if rc:
        verdict = "rejected" if expected_rejection and expected_rejection in diagnostic.lower() else "unexpected_error"
    elif max_site_error <= 1e-9 and delta[0] <= 1e-9 and all(
        error <= 1e-9 * abs(cpu) for error, cpu in zip(delta[1:], expected[1:])
    ):
        verdict = "pass"
    else:
        verdict = "silent_error"
    print(f"{label} rc={rc} {verdict} cpu={expected} abs_errors={delta} "
          f"max_site_error={max_site_error:.17g} diagnostic={diagnostic}")
    return verdict


def run(lib):
    assert lib.iqgpu_available() == 1, lib.iqgpu_error()
    plan = (Operation * 2)(Operation(0, -1, 0, -2, 0), Operation(-1, 0, 0, -3, 1))
    counts = Counter()
    total = 0
    historically_passing = 0
    uniform = (0.21, 1e-150, 1e-250, 1e-300, 1e-307, 1e-310, 1e-320,
               32 * MIN_SUBNORMAL, MIN_SUBNORMAL, 1e150)
    stochastic = (1e-250, 1e-300, 1e-310, 1e-320, 32 * MIN_SUBNORMAL, MIN_SUBNORMAL)
    for states, rare_transitions, cases in ((4, False, uniform), (20, False, uniform),
                                            (61, False, uniform), (4, True, stochastic)):
        tips = (0, 1, 2) if rare_transitions else (0, 0, 0)
        masks = (Mask * (3 * PATTERNS))(*[1 << tip for tip in tips for _ in range(PATTERNS)])
        for x in cases:
            if rare_transitions:
                left = [1 - 3 * x if i == j else x for i in range(states) for j in range(states)]
                assert all(sum(left[k:k + states]) == 1.0 for k in range(0, len(left), states))
                focal = [left]
            else:
                left = [x] * (states * states)
                focal = [left, [2 * x] * len(left)]
            ctx = lib.iqgpu_create(states, 1, PATTERNS, 3, 1, 2, plan, len(plan), masks,
                                   doubles(WEIGHTS), doubles([1.0 / states] * states), doubles([1.0]))
            assert ctx, lib.iqgpu_error()
            try:
                rc = lib.iqgpu_set_matrices(ctx, doubles(left * 2))
                for call, right in enumerate(focal, 1):
                    label = f"{'stochastic' if rare_transitions else 'uniform'} n={states} x={x:.17g} call={call}"
                    verdict = measure(lib, ctx, label, left, right, states, tips, rc, rare_transitions)
                    counts[verdict] += 1
                    total += 1
                    if x not in (1e-320, MIN_SUBNORMAL):
                        historically_passing += verdict == "pass"
            finally:
                lib.iqgpu_destroy(ctx)

    print(f"SUMMARY total={total} pass={counts['pass']} rejected={counts['rejected']} "
          f"silent_error={counts['silent_error']} unexpected_error={counts['unexpected_error']} "
          f"historically_passing={historically_passing}/52")
    assert total == 66 and historically_passing == 52
    assert counts["pass"] + counts["rejected"] == total


if __name__ == "__main__":
    run(open_library(Path(sys.argv[1])))

#!/usr/bin/env python3
"""FP64 native GPU score, gradient and scaling checks."""

from contextlib import redirect_stderr, redirect_stdout
import ctypes as ct
from io import StringIO
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import score
from score import Likelihood, Operation as NativeOperation, load_library, make_plan, marginal_derivatives
from beagle_score import Operation, gamma_rates, model, pointer, transition_matrices


def get_test_library(*, require_cuda=False):
    if "IQGPU_LIBRARY" in os.environ:
        library = load_library(Path(os.environ["IQGPU_LIBRARY"]))
    else:
        here = Path(__file__).resolve().parent
        path = here / "build/libiqgpu_likelihood.so"
        if not path.is_file():
            raise unittest.SkipTest("Set IQGPU_LIBRARY to a built libiqgpu_likelihood.so")
        library = load_library(path)
    if require_cuda and (os.environ.get("IQGPU_HOST_MOCK") == "1" or not library.iqgpu_available()):
        raise unittest.SkipTest("CUDA kernel execution is unavailable")
    return library


def three_tip_plan():
    return make_plan([Operation(3, 0, -1, 0, 0, 1, 1),
                      Operation(4, 1, -1, 3, 3, 2, 2)], 3)


class NativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = get_test_library(require_cuda=True)

    def test_ambiguous_tree_likelihood_and_edge_derivatives(self):
        args = SimpleNamespace(model="GTR", gtr_rates=[1.2, 3.0, 0.8, 0.9, 2.5, 1.0],
                               gtr_frequencies=[0.27, 0.23, 0.22, 0.28])
        _, pi, sqrt_pi, eigenvalues, eigenvectors = model(args)
        rates = gamma_rates(0.7, 4)
        lengths = [0.2, 0.7, 1.2, 0.0]
        plan, slots = three_tip_plan()
        root_index = plan[-1].right_matrix
        pattern_weights = np.array([7.0, 3.0])
        masks = np.array([[1, 8], [5, 15], [10, 8]], dtype=np.uint64)
        mix = np.full(4, 0.25)

        def matrices_at(branch_length):
            updated = lengths.copy()
            updated[root_index] = branch_length
            return np.asarray(transition_matrices(updated, rates, sqrt_pi, eigenvalues, eigenvectors))

        def direct(branch_length):
            matrices = matrices_at(branch_length)
            marginal = np.ones((4, 4, 2))
            for i in range(3):
                tip = ((masks[i] >> np.arange(4, dtype=np.uint64)[:, None]) & 1)
                marginal *= matrices[i] @ tip
            return np.log((mix @ (marginal.transpose(0, 2, 1) @ pi)))

        length = lengths[root_index]
        site_likelihoods = np.empty(2)
        with Likelihood(self.lib, masks, pattern_weights, pi, mix, matrices_at(length),
                        plan, slots) as context:
            derivative = marginal_derivatives(length, rates, sqrt_pi, eigenvalues, eigenvectors)
            result = context.score(*derivative, site_log_likelihoods=site_likelihoods)
            updated_length = length + 0.2
            context.update_matrix(root_index, matrices_at(updated_length)[root_index])
            updated = context.score(*marginal_derivatives(
                updated_length, rates, sqrt_pi, eigenvalues, eigenvectors))
            self.assertAlmostEqual(updated.log_likelihood,
                                   float(direct(updated_length) @ pattern_weights), places=12)
        baseline = direct(length)
        h = 1e-4
        lower, upper = direct(length - h), direct(length + h)
        np.testing.assert_allclose(site_likelihoods, baseline, atol=1e-12, rtol=0)
        self.assertAlmostEqual(result.log_likelihood, float(baseline @ pattern_weights), places=12)
        self.assertAlmostEqual(result.first, float((upper - lower) @ pattern_weights) / (2 * h), places=7)
        self.assertAlmostEqual(result.second,
                               float((upper - 2 * baseline + lower) @ pattern_weights) / h**2,
                               places=5)

    def test_scaled_likelihood_on_an_underflowing_tree(self):
        taxa = 800
        operations = [Operation(taxa, 0, -1, 0, 0, 1, 1)]
        for tip in range(2, taxa):
            parent = taxa + tip - 1
            operations.append(Operation(parent, tip - 1, -1, parent - 1, parent - 1, tip, tip))
        plan, slots = make_plan(operations, taxa)
        nmatrices = operations[-1].destination
        pi = np.full(4, 0.25)
        matrices = np.full((nmatrices, 1, 4, 4), 0.25)
        with Likelihood(self.lib, np.ones((taxa, 1), dtype=np.uint64), np.ones(1), pi, np.ones(1),
                        matrices, plan, slots) as context:
            actual = context.score().log_likelihood
        expected = taxa * math.log(0.25)
        self.assertLess(expected, math.log(np.finfo(float).tiny))
        self.assertAlmostEqual(actual, expected, places=9)

        # Linear changes on the focal edge give different scaled category contributions.
        probabilities = np.array([0.25, 0.35])
        slopes = np.array([0.02, 0.04])
        mixed_matrices = np.empty((nmatrices, 2, 4, 4))
        for category, probability in enumerate(probabilities):
            mixed_matrices[:, category, :, :] = (1 - probability) / 3
            mixed_matrices[:, category, :, 0] = probability
        d1 = np.zeros((2, 4, 4))
        d1[:, :, 0] = slopes[:, None]
        d1[:, :, 1] = -slopes[:, None]
        with Likelihood(self.lib, np.ones((taxa, 1), dtype=np.uint64), np.ones(1), pi,
                        np.full(2, 0.5), mixed_matrices, plan, slots) as context:
            mixed = context.score(d1, np.zeros_like(d1))
        log_terms = taxa * np.log(probabilities) - math.log(2)
        log_total = np.logaddexp(*log_terms)
        expected_derivative = float(np.exp(log_terms - log_total) @ (slopes / probabilities))
        self.assertAlmostEqual(mixed.log_likelihood, log_total, places=9)
        self.assertAlmostEqual(mixed.first, expected_derivative, places=12)
        self.assertAlmostEqual(mixed.second, -expected_derivative ** 2, places=12)

    def test_underflowing_dominant_category_and_cached_derivatives(self):
        plan, slots = three_tip_plan()
        matrices = np.zeros((4, 2, 4, 4))
        matrices[3] = np.eye(4)
        matrices[0, :, :, 0] = np.array([1e-180, 1e-150])[:, None]
        matrices[1] = matrices[0]
        matrices[2, :, :, 0] = np.array([1., 1e-100])[:, None]
        d1 = matrices[2] * np.array([2., 3.])[:, None, None]
        d2 = matrices[2] * np.array([3., 4.])[:, None, None]
        expected = np.logaddexp(-360 * np.log(10), -400 * np.log(10)) - np.log(2)
        with Likelihood(self.lib, np.ones((3, 1), dtype=np.uint64), np.ones(1), np.full(4, 0.25),
                        np.full(2, 0.5), matrices, plan, slots) as context:
            self.assertLess(abs(context.score().log_likelihood - expected), 1e-12)
            initial = context.score(d1, d2)
            cached = context.score(d1, d2)
            self.assertEqual(bytes(initial), bytes(cached))
            self.assertLess(abs(cached.log_likelihood - expected), 1e-12)
            self.assertLess(abs(cached.first - 2.0), 1e-12)
            self.assertLess(abs(cached.second + 1.0), 1e-12)

    def test_scaled_dna_tip_pair_refreshes_after_matrix_update(self):
        operations = [Operation(3, 0, -1, 0, 0, 1, 1), Operation(4, 1, -1, 3, 3, 2, 2)]
        plan, slots = make_plan(operations, 3)
        masks = np.ones((3, 1), dtype=np.uint64)
        weights = np.ones(1)
        frequencies = np.full(4, 0.25)
        mixture = np.full(2, 0.5)
        matrices = np.full((4, 2, 4, 4), 0.25)
        matrices[:2, :, :, 0] = 1e-80
        site = np.empty(1)
        with Likelihood(self.lib, masks, weights, frequencies, mixture, matrices, plan, slots) as context:
            initial = context.score(site_log_likelihoods=site)
            expected = 2 * math.log(1e-80) + math.log(0.25)
            self.assertAlmostEqual(initial.log_likelihood, expected, places=10)
            self.assertAlmostEqual(site[0], expected, places=10)
            revised = matrices[0].copy()
            revised[:, :, 0] = 1e-70
            context.update_matrix(0, revised)
            updated = context.score(site_log_likelihoods=site)
            expected = math.log(1e-70) + math.log(1e-80) + math.log(0.25)
            self.assertAlmostEqual(updated.log_likelihood, expected, places=10)
            self.assertAlmostEqual(site[0], expected, places=10)

    def test_cached_internal_right_child_and_derivatives(self):
        args = SimpleNamespace(model="GTR", gtr_rates=[1.2, 3.0, 0.8, 0.9, 2.5, 1.0],
                               gtr_frequencies=[0.27, 0.23, 0.22, 0.28])
        _, pi, sqrt_pi, eigenvalues, eigenvectors = model(args)
        lengths = [0.2, 0.7, 0.3, 0.6, 1.2, 0.0]
        plan, slots = make_plan([Operation(4, 0, -1, 2, 2, 3, 3),
                                 Operation(5, 1, -1, 0, 0, 1, 1),
                                 Operation(6, 2, -1, 5, 5, 4, 4)], 4)
        self.assertGreaterEqual(plan[-1].right, 0)
        focal = plan[-1].right_matrix
        rates = gamma_rates(0.7, 4)
        mix = np.full(4, 0.25)
        site = np.array([[1], [2], [4], [8]], dtype=np.uint64)

        def matrices_at(value):
            trial = lengths.copy()
            trial[focal] = value
            return np.asarray(transition_matrices(trial, rates, sqrt_pi, eigenvalues, eigenvectors))

        def direct(value):
            matrices = matrices_at(value)
            left = matrices[0][:, :, 0] * matrices[1][:, :, 1]
            right_inside = matrices[2][:, :, 2] * matrices[3][:, :, 3]
            right = (matrices[focal] @ right_inside[:, :, None])[:, :, 0]
            return math.log(float(np.dot(mix, ((left * right) @ pi))))

        with Likelihood(self.lib, site, np.ones(1), pi, mix, matrices_at(1.2), plan, slots) as context:
            context.score(*marginal_derivatives(1.2, rates, sqrt_pi, eigenvalues, eigenvectors))
            center, epsilon = 1.1, 1e-4
            context.update_matrix(focal, matrices_at(center)[focal])
            result = context.score(*marginal_derivatives(center, rates, sqrt_pi, eigenvalues, eigenvectors))
        lower, middle, upper = direct(center - epsilon), direct(center), direct(center + epsilon)
        self.assertAlmostEqual(result.log_likelihood, middle, places=12)
        self.assertAlmostEqual(result.first, (upper - lower) / (2 * epsilon), places=7)
        self.assertAlmostEqual(result.second, (upper + lower - 2 * middle) / (epsilon ** 2), places=6)

    def test_uniform_codon_root_has_expected_marginal(self):
        states = 61
        operations = [Operation(3, 0, -1, 0, 0, 1, 1), Operation(4, 1, -1, 3, 3, 2, 2)]
        plan, slots = make_plan(operations, 3)
        masks = np.array([[1], [1 << 60], [1 | (1 << 60)]], dtype=np.uint64)
        pi = np.full(states, 1 / states)
        mats = np.full((4, 1, states, states), 1 / states)
        mats[3, 0] = np.eye(states)
        with Likelihood(self.lib, masks, np.ones(1), pi, np.ones(1), mats, plan, slots) as context:
            result = context.score()
        self.assertAlmostEqual(result.log_likelihood, math.log(2 / states ** 3), places=12)


class ArrayBoundaryTest(unittest.TestCase):
    class Library:
        def iqgpu_create(self, states, categories, patterns, tips, slots, count, ops, op_count,
                         masks, weights, pi, mix):
            self.weights = np.ctypeslib.as_array(weights, shape=(patterns,)).copy()
            return 1

        def iqgpu_set_matrices(self, handle, values):
            return 0

        def iqgpu_set_matrix(self, handle, index, values):
            return 0

        def iqgpu_score(self, handle, first, second, score, site):
            if site is not None:
                np.ctypeslib.as_array(site, shape=(4,))[:] = np.arange(4)
            return 0

        def iqgpu_destroy(self, handle):
            pass

    def inputs(self, weights):
        return (np.ones((3, 4), dtype=np.uint64), weights, np.full(4, 0.25), np.array([1.0]),
                np.zeros((4, 1, 4, 4)), *three_tip_plan())

    def test_strided_inputs_copy_the_selected_elements(self):
        lib = self.Library()
        with Likelihood(lib, *self.inputs(np.arange(8., dtype=np.float64)[::2])):
            np.testing.assert_array_equal(lib.weights, [0, 2, 4, 6])

    def test_dtype_and_shape_are_checked_before_ctypes(self):
        lib = self.Library()
        with self.assertRaisesRegex(TypeError, "pattern_weights"):
            Likelihood(lib, *self.inputs(np.ones(4, dtype=np.float32)))
        with self.assertRaisesRegex(ValueError, "tip_masks"):
            Likelihood(lib, *self.inputs(np.ones(3)))
        with Likelihood(lib, *self.inputs(np.ones(4))) as context:
            with self.assertRaisesRegex(TypeError, "matrix"):
                context.update_matrix(0, np.zeros((1, 4, 4), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "first"):
                context.score(np.zeros(16), np.zeros((1, 4, 4)))

    def test_site_output_requires_float64_writable_contiguous_exact_shape(self):
        with Likelihood(self.Library(), *self.inputs(np.ones(4))) as context:
            readonly = np.zeros(4)
            readonly.flags.writeable = False
            for buffer in (readonly, np.zeros(8)[::2], np.zeros((4, 1)), np.zeros(4, dtype=np.float32)):
                with self.subTest(dtype=buffer.dtype, shape=buffer.shape, flags=buffer.flags):
                    with self.assertRaisesRegex((ValueError, TypeError), "site_log_likelihoods"):
                        context.score(site_log_likelihoods=buffer)
            output = np.empty(4)
            context.score(site_log_likelihoods=output)
            np.testing.assert_array_equal(output, np.arange(4))

    def test_explicit_library_path_must_exist(self):
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            load_library(Path(__file__) / "missing.so")


class NativeCliTest(unittest.TestCase):
    argv = ["score", "--alignment", "unused.fa", "--tree", "unused.nwk", "--library", "unused.so",
            "--backend", "cuda", "--model", "GTR"]

    def test_compact_tips_is_rejected_before_opening_inputs(self):
        stderr = StringIO()
        with patch("sys.argv", [*self.argv, "--compact-tips"]), redirect_stderr(stderr):
            with self.assertRaisesRegex(SystemExit, "2"):
                score.main()
        self.assertIn("--compact-tips is a BEAGLE option", stderr.getvalue())

    def test_recompute_matrices_runs_in_every_timed_repeat(self):
        names = list("abc")
        data = np.array([[ord(base) for base in "AC"] for _ in names], dtype=np.uint8)
        ops = [Operation(3, 0, -1, 0, 0, 1, 1), Operation(4, 1, -1, 3, 3, 2, 2)]
        argv = [*self.argv, "--recompute-matrices", "--chunk-patterns", "1", "--repeats", "2"]
        output = StringIO()
        with patch("sys.argv", argv), patch.object(score, "read_tree"), patch.object(
                score, "alignment_patterns", return_value=(names, data, np.ones(2))), patch.object(
                score, "operations_for", return_value=(ops, [0.2, 0.7, 1.2, 0.], 4)), patch.object(
                score, "load_library"), patch.object(score, "Likelihood") as likelihood, patch.object(
                score, "transition_matrices", wraps=transition_matrices) as recompute, redirect_stdout(output):
            context = likelihood.return_value.__enter__.return_value
            context.score.return_value = score.Result(-1, 0, 0)
            score.main()
        self.assertEqual(recompute.call_count, 1 + 2 * 2)
        self.assertEqual(context.matrices.call_count, 2 * 2)
        self.assertTrue(json.loads(output.getvalue())["recomputed_matrices"])


class CApiBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = get_test_library()

    def test_bad_weights_and_frequencies_are_rejected_before_cuda(self):
        if self.lib.iqgpu_runtime_failed():
            self.skipTest("CUDA runtime had already been disabled")
        masks = np.ones((2, 1), dtype=np.uint64)
        ops = (NativeOperation * 1)(NativeOperation(-1, -1, 0, -2, 1))
        for index, name in enumerate(("pattern weights", "state frequencies", "category weights")):
            invalid = (-1, np.nan, np.inf, 0) if index else (-1, np.nan, np.inf)
            for value in invalid:
                with self.subTest(input=name, value=value):
                    arrays = [np.ones(1), np.full(4, 0.25), np.ones(1)]
                    arrays[index][:] = value
                    handle = self.lib.iqgpu_create(4, 1, 1, 2, 0, 2, ops, len(ops),
                        masks.ctypes.data_as(ct.POINTER(ct.c_uint64)), *(pointer(a) for a in arrays))
                    self.assertFalse(handle)
                    self.assertIn(name, self.lib.iqgpu_error().decode())


if __name__ == "__main__":
    unittest.main()

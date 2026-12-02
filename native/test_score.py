#!/usr/bin/env python3
"""FP64 native GPU score, gradient and scaling checks."""

from io import StringIO
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from score import Likelihood, load_library, make_plan, marginal_derivatives
from beagle_score import Operation, Phylo, gamma_rates, model, operations_for, transition_matrices


@unittest.skipUnless(os.environ.get("IQGPU_LIBRARY"), "IQGPU_LIBRARY was not set")
class NativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_library(Path(os.environ["IQGPU_LIBRARY"]))

    def test_ambiguous_tree_likelihood_and_edge_derivatives(self):
        args = SimpleNamespace(model="GTR", gtr_rates=[1.2, 3.0, 0.8, 0.9, 2.5, 1.0],
                               gtr_frequencies=[0.27, 0.23, 0.22, 0.28])
        _, pi, sqrt_pi, eigenvalues, eigenvectors = model(args)
        rates = gamma_rates(0.7, 4)
        ops, lengths, _ = operations_for(Phylo.read(StringIO("(a:0.2,b:0.7,c:1.2);"), "newick"),
                                         ["a", "b", "c"])
        plan, slots = make_plan(ops, 3)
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
        tree = Phylo.read(StringIO("(a:0.2,b:0.7,(c:0.3,d:0.6):1.2);"), "newick")
        ops, lengths, _ = operations_for(tree, list("abcd"))
        plan, slots = make_plan(ops, 4)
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


if __name__ == "__main__":
    unittest.main()

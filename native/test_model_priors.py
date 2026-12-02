#!/usr/bin/env python3
"""Check model prior updates in an existing GPU likelihood context."""

import ctypes as ct
from io import StringIO
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from score import Likelihood, load_library, make_plan, marginal_derivatives, pointer
from beagle_score import Phylo, gamma_rates, model, operations_for, transition_matrices


class ModelPriorsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_library(Path(os.environ["IQGPU_LIBRARY"]))

    def test_model_priors_update_a_resident_alignment(self):
        setter = self.lib.iqgpu_set_model_priors
        setter.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)]
        setter.restype = ct.c_int
        model_args = SimpleNamespace(model="GTR", gtr_rates=[1.2, 3.0, 0.8, 0.9, 2.5, 1.0],
                                     gtr_frequencies=[0.27, 0.23, 0.22, 0.28])
        _, frequencies, sqrt_pi, eigenvalues, eigenvectors = model(model_args)
        rates = gamma_rates(0.7, 4)
        tree = Phylo.read(StringIO("(a:0.2,b:0.7,c:1.2);"), "newick")
        operations, lengths, _ = operations_for(tree, ["a", "b", "c"])
        plan, slots = make_plan(operations, 3)
        matrices = np.asarray(transition_matrices(lengths, rates, sqrt_pi, eigenvalues, eigenvectors))
        root_length = lengths[plan[-1].right_matrix]
        derivatives = marginal_derivatives(root_length, rates, sqrt_pi, eigenvalues, eigenvectors)
        masks = np.array([[1, 8], [5, 15], [10, 8]], dtype=np.uint64)
        weights = np.array([7.0, 3.0])
        mixture = np.full(4, 0.25)
        revised_pi = np.array([0.13, 0.42, 0.15, 0.30])
        revised_mix = np.array([0.10, 0.20, 0.30, 0.40])
        with Likelihood(self.lib, masks, weights, frequencies, mixture, matrices, plan, slots) as resident:
            initial = resident.score(*derivatives)
            resident.check(setter(resident.handle, pointer(revised_pi), pointer(revised_mix)))
            revised = resident.score(*derivatives)
            self.assertNotEqual(initial.log_likelihood, revised.log_likelihood)
            with Likelihood(self.lib, masks, weights, revised_pi, revised_mix, matrices, plan, slots) as fresh:
                expected = fresh.score(*derivatives)
            self.assertEqual(bytes(revised), bytes(expected))
            resident.check(setter(resident.handle, pointer(frequencies), pointer(mixture)))
            self.assertEqual(bytes(resident.score(*derivatives)), bytes(initial))


if __name__ == "__main__":
    unittest.main()

"""Fitting in compute_dimension, including the finite-size corrected fit."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fracstack  # noqa: E402

SIZES = np.array([4, 6, 9, 13, 19, 28, 41, 60], dtype=float)


class FiniteSizeFitTests(unittest.TestCase):
    def test_recovers_d_when_there_is_a_boundary_term(self):
        exact = 1e6 * SIZES ** -1.5 * 10 ** (SIZES / 600)  # the fitted model: log N = a - D log r + c r
        _, _, d, fit, _, lo, hi = fracstack.compute_dimension(SIZES, exact, mode="D0", use_bootstrap_ci=False,
                                                             finite_size_correction=True)
        self.assertAlmostEqual(d, 1.5, places=9)
        self.assertEqual(len(fit), 3)
        self.assertLessEqual(lo, d)
        self.assertGreaterEqual(hi, d)
        multiplicative = 1e6 * SIZES ** -1.5 * (1 + SIZES / 300)  # boundary term as it arises
        plain = fracstack.compute_dimension(SIZES, multiplicative, mode="D0", use_bootstrap_ci=False)[2]
        corrected = fracstack.compute_dimension(SIZES, multiplicative, mode="D0", use_bootstrap_ci=False,
                                                finite_size_correction=True)[2]
        self.assertGreater(abs(plain - 1.5), 0.05)
        self.assertLess(abs(corrected - 1.5), 0.005)

    def test_d2_of_a_solid_square(self):
        sizes, sums, _ = fracstack.correlation_sums(np.ones((400, 400)), sizes=[3, 5, 8, 13, 21, 34, 55, 89])
        plain = fracstack.compute_dimension(sizes, sums, mode="D2", use_bootstrap_ci=False)[2]
        corrected = fracstack.compute_dimension(sizes, sums, mode="D2", use_bootstrap_ci=False,
                                                finite_size_correction=True)[2]
        self.assertLess(plain, 1.98)
        self.assertAlmostEqual(corrected, 2.0, delta=0.005)

    def test_bootstrap_ci_brackets_the_estimate(self):
        rng = np.random.default_rng(0)
        counts = 1e6 * SIZES ** -1.3 * (1 + SIZES / 200) * np.exp(rng.normal(0, 0.01, SIZES.size))
        _, _, d, _, _, lo, hi = fracstack.compute_dimension(SIZES, counts, mode="D0", use_bootstrap_ci=True,
                                                            n_bootstrap=200, random_seed=1,
                                                            finite_size_correction=True)
        self.assertLess(lo, d)
        self.assertGreater(hi, d)

    def test_requires_an_unweighted_fit(self):
        with self.assertRaises(ValueError):
            fracstack.compute_dimension(SIZES, SIZES ** -1.5, use_weighted_fit=True, finite_size_correction=True)

    def test_off_by_default(self):
        pattern = (np.random.default_rng(1).random((300, 300)) < 0.2).astype(np.uint8)
        a = fracstack.measure_dimension(pattern, seed=0, min_size=4, max_size=60)
        b = fracstack.measure_dimension(pattern, seed=0, min_size=4, max_size=60, finite_size_correction=False)
        self.assertEqual(a["D"], b["D"])
        self.assertEqual(len(a["fit"]), 2)


class DispatchTests(unittest.TestCase):
    def test_sparse_and_dense_d0_kernels_agree(self):
        from fracstack.grids import grid_offsets
        from fracstack.kernels import numba_d0_optimized, numba_d0_sparse
        pattern = (np.random.default_rng(2).random((400, 400)) < 0.02).astype(np.float32)
        sizes = np.array([4, 8, 16, 32])
        offsets, counts = grid_offsets(sizes, 20, pattern.shape, seed=0)
        for use_min in (True, False):
            np.testing.assert_array_equal(numba_d0_sparse(pattern, sizes, offsets, counts, 1.0, use_min),
                                          numba_d0_optimized(pattern, sizes, offsets, counts, use_min))

    def test_dynamic_boxcount_modes(self):
        pattern = np.zeros((600, 600), dtype=np.uint8)
        pattern[100:500, 100:500] = np.random.default_rng(3).random((400, 400)) < 0.3
        for mode, kwargs in (("D2", {}), ("D1", {"use_occupancy_filter": True})):
            with self.subTest(mode):
                result = fracstack.dynamic_boxcount(pattern, mode=mode, global_min_size=2, global_max_size=100,
                                                    num_sizes=30, num_offsets=10, show_progress=False, **kwargs)
                self.assertTrue(1.5 < result["D_value"] < 2.1, result["D_value"])


if __name__ == "__main__":
    unittest.main()

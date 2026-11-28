"""Correlation sums (D2) from correlation_sums and boxcount."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fracstack  # noqa: E402

SIZES = [4, 8, 16, 32]


def reference_box_correlation_sum(a, size, k=10):
    """Plain NumPy mean over evenly spread grids of Σ p_i², p_i = box mass / mass of the grid's boxes."""
    a = np.pad(np.asarray(a, dtype=np.float64), size)
    axis = np.unique(np.floor(np.arange(k) * size / k).astype(int))
    sums = []
    for oy in axis:
        for ox in axis:
            h = (a.shape[0] - oy) // size * size
            w = (a.shape[1] - ox) // size * size
            masses = a[oy:oy + h, ox:ox + w].reshape(h // size, size, w // size, size).sum(axis=(1, 3))
            if masses.sum() > 0:
                sums.append(((masses / masses.sum()) ** 2).sum())
    return float(np.mean(sums))


class CorrelationSumsTests(unittest.TestCase):
    def test_box_method_matches_reference_and_is_deterministic(self):
        pattern = np.random.default_rng(1).random((200, 300)) ** 4
        sizes, first, _ = fracstack.correlation_sums(pattern, sizes=SIZES, mass="intensity", method="box", offset_sampling="even")
        _, second, _ = fracstack.correlation_sums(pattern, sizes=SIZES, mass="intensity", method="box", offset_sampling="even")
        np.testing.assert_array_equal(first, second)
        expected = [reference_box_correlation_sum(pattern, s) for s in sizes]
        np.testing.assert_allclose(first, expected, rtol=1e-12)

    def test_edge_mass_is_kept(self):
        # A pattern touching the image edges gives the same sums as with an empty border (a multiple of every size).
        pattern = np.random.default_rng(3).random((150, 150)) ** 4
        _, plain, _ = fracstack.correlation_sums(pattern, sizes=SIZES, mass="intensity", method="box", offset_sampling="even")
        _, bordered, _ = fracstack.correlation_sums(np.pad(pattern, 64), sizes=SIZES, mass="intensity", method="box", offset_sampling="even")
        np.testing.assert_allclose(plain, bordered, rtol=1e-12)

    def test_gliding_is_the_mean_over_every_grid(self):
        pattern = np.random.default_rng(2).random((90, 120)) ** 4
        sizes, corr, _ = fracstack.correlation_sums(pattern, sizes=SIZES, mass="intensity", method="gliding")
        expected = [reference_box_correlation_sum(pattern, s, k=s) for s in sizes]
        np.testing.assert_allclose(corr, expected, rtol=1e-10)

    def test_gliding_does_not_depend_on_padding(self):
        pattern = np.random.default_rng(4).random((100, 100)) ** 4
        _, plain, _ = fracstack.correlation_sums(pattern, sizes=SIZES, mass="intensity", method="gliding")
        _, padded, _ = fracstack.correlation_sums(np.pad(pattern, 37), sizes=SIZES, mass="intensity", method="gliding")
        np.testing.assert_allclose(plain, padded, rtol=1e-10)

    def test_boxcount_d2_is_the_box_correlation_sum(self):
        pattern = np.random.default_rng(6).random((150, 150)) ** 4
        sizes, sums = fracstack.boxcount(pattern, mode="D2", sizes=SIZES, num_offsets=20, seed=3, mass="intensity")
        _, expected, _ = fracstack.correlation_sums(pattern, sizes=SIZES, mass="intensity", method="box", num_offsets=20, seed=3)
        self.assertEqual(sizes, SIZES)
        np.testing.assert_allclose(sums, expected, rtol=1e-6)

    def test_default_max_size_is_a_fifth_of_the_shorter_side(self):
        sizes, _, _ = fracstack.correlation_sums(np.ones((100, 300)))
        self.assertEqual(int(sizes.max()), 20)

    def test_bad_input_is_rejected(self):
        with self.assertRaises(ValueError):
            fracstack.correlation_sums(-np.ones((32, 32)), mass="intensity")


if __name__ == "__main__":
    unittest.main()

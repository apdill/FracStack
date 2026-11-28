"""Lacunarity checks against exact values and between the two methods.

Run with ``python -m pytest tests`` or ``python -m unittest discover tests``.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fracstack  # noqa: E402

TEST_IMAGE = Path(__file__).resolve().parents[1] / "examples" / "test_images" / "coastline_fractal_1.503_a8c1dda012a5db29.tif"


def reference_box_lacunarity(a, size, k=10):
    """Plain NumPy fixed-grid lacunarity: mean over evenly spread grids of 1 + Var/Mean²."""
    a = np.asarray(a, dtype=np.float64)
    axis = np.unique(np.floor(np.arange(k) * size / k).astype(int))
    estimates = []
    for oy in axis:
        for ox in axis:
            h = (a.shape[0] - oy) // size * size
            w = (a.shape[1] - ox) // size * size
            masses = a[oy:oy + h, ox:ox + w].reshape(h // size, size, w // size, size).sum(axis=(1, 3)).ravel()
            if masses.size and masses.mean() > 0:
                estimates.append(1.0 + masses.var() / masses.mean() ** 2)
    return float(np.mean(estimates))


class LacunarityTests(unittest.TestCase):
    sizes = np.array([4, 8, 16, 32])

    def test_random_pattern_matches_theory(self):
        # Independent pixels with density p: Λ(r) = 1 + (1 - p) / (p r²) for the gliding box.
        p = 0.1
        pattern = (np.random.default_rng(0).random((1024, 1024)) < p).astype(np.uint8)
        theory = 1 + (1 - p) / (p * self.sizes.astype(float) ** 2)
        for method in ("gliding", "box"):
            _, lac, *_ = fracstack.lacunarity_boxcount(pattern, sizes=self.sizes, method=method)
            np.testing.assert_allclose(lac, theory, rtol=2e-3, err_msg=method)

    def test_uniform_image_has_lacunarity_one(self):
        for method in ("gliding", "box"):
            _, lac, *_ = fracstack.lacunarity_boxcount(np.ones((128, 128)), sizes=self.sizes, method=method)
            np.testing.assert_allclose(lac, 1.0, err_msg=method)

    def test_box_method_matches_reference_and_is_deterministic(self):
        pattern = np.random.default_rng(1).random((200, 300)) ** 4  # grayscale mass, non-square
        _, first, *_ = fracstack.lacunarity_boxcount(pattern, sizes=self.sizes, method="box", mass="intensity", offset_sampling="even")
        _, second, *_ = fracstack.lacunarity_boxcount(pattern, sizes=self.sizes, method="box", mass="intensity", offset_sampling="even")
        np.testing.assert_array_equal(first, second)
        expected = [reference_box_lacunarity(pattern, s) for s in self.sizes]
        np.testing.assert_allclose(first, expected, rtol=1e-12)

    def test_methods_agree_on_a_fractal(self):
        from PIL import Image
        pattern = (np.asarray(Image.open(TEST_IMAGE)) > 0).astype(np.uint8)
        _, glide, *_ = fracstack.lacunarity_boxcount(pattern, sizes=self.sizes, method="gliding")
        _, box, *_ = fracstack.lacunarity_boxcount(pattern, sizes=self.sizes, method="box", offset_sampling="even")
        np.testing.assert_allclose(box, glide, rtol=0.01)

    def test_random_offsets_give_a_close_value(self):
        pattern = np.random.default_rng(4).random((300, 300)) ** 4
        _, even, *_ = fracstack.lacunarity_boxcount(pattern, sizes=self.sizes, method="box", mass="intensity", offset_sampling="even")
        _, rand, *_ = fracstack.lacunarity_boxcount(pattern, sizes=self.sizes, method="box", mass="intensity", seed=0)
        np.testing.assert_allclose(rand, even, rtol=0.01)

    def test_default_max_size_is_half_the_shorter_side(self):
        sizes, *_ = fracstack.lacunarity_boxcount(np.ones((100, 300)))
        self.assertEqual(int(sizes.max()), 50)

    def test_measure_lacunarity_summaries(self):
        result = fracstack.measure_lacunarity(np.ones((128, 128)), sizes=self.sizes)
        self.assertAlmostEqual(result["mean"], 1.0)
        self.assertAlmostEqual(result["median"], 1.0)
        self.assertAlmostEqual(result["slope"], 0.0)
        self.assertAlmostEqual(result["integral_linear"], 32 - 4)
        self.assertAlmostEqual(result["integral_log"], np.log(32 / 4))

    def test_measure_lacunarity_measures_the_image_as_given(self):
        pattern = (np.random.default_rng(2).random((256, 256)) < 0.2).astype(np.uint8)
        result = fracstack.measure_lacunarity(pattern, sizes=[8, 32], method="box", offset_sampling="even")
        expected = [reference_box_lacunarity(pattern, s) for s in (8, 32)]
        np.testing.assert_allclose(result["lacunarity"], expected, rtol=1e-12)

    def test_bad_input_is_rejected(self):
        with self.assertRaises(ValueError):
            fracstack.lacunarity_boxcount(-np.ones((32, 32)), mass="intensity")


if __name__ == "__main__":
    unittest.main()

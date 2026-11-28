"""mass='binary' vs 'intensity', and boxcount's zero border."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fracstack  # noqa: E402

SIZES = [4, 8, 16, 32]
GRAY = np.random.default_rng(0).random((200, 200)) ** 4
MASK = (np.random.default_rng(1).random((200, 200)) < 0.2).astype(np.uint8)


class MassTests(unittest.TestCase):
    def test_binary_rejects_grayscale(self):
        calls = (lambda: fracstack.boxcount(GRAY, sizes=SIZES),
                 lambda: fracstack.correlation_sums(GRAY, sizes=SIZES),
                 lambda: fracstack.lacunarity_boxcount(GRAY, sizes=SIZES),
                 lambda: fracstack.measure_dimension(GRAY, min_size=4, max_size=32),
                 lambda: fracstack.measure_lacunarity(GRAY, sizes=SIZES))
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_binary_ignores_the_foreground_value(self):
        for scaled in (MASK * 255, MASK.astype(bool)):
            _, a, _ = fracstack.correlation_sums(MASK, sizes=SIZES)
            _, b, _ = fracstack.correlation_sums(scaled, sizes=SIZES)
            np.testing.assert_allclose(a, b, rtol=1e-12)

    def test_intensity_weights_by_pixel_value(self):
        _, binary, _ = fracstack.correlation_sums(GRAY > 0, sizes=SIZES)
        _, weighted, _ = fracstack.correlation_sums(GRAY, sizes=SIZES, mass="intensity")
        self.assertFalse(np.allclose(binary, weighted))
        np.testing.assert_allclose(fracstack.correlation_sums(MASK, sizes=SIZES, mass="intensity")[1],
                                   fracstack.correlation_sums(MASK, sizes=SIZES)[1], rtol=1e-12)

    def test_padding_keeps_intensities(self):
        padded = fracstack.pad_image_for_boxcounting(GRAY, 32, pad_factor=1.5)
        self.assertEqual(padded.dtype, GRAY.dtype)
        self.assertAlmostEqual(padded.sum(), GRAY.sum())
        binary = fracstack.measure_dimension(GRAY > 0, mode="D2", min_size=4, max_size=32)["D"]
        weighted = fracstack.measure_dimension(GRAY, mode="D2", min_size=4, max_size=32, mass="intensity")["D"]
        self.assertGreater(abs(binary - weighted), 0.01)

    def test_one_default_max_size_for_dimensions(self):
        shape = (240, 400)
        self.assertEqual(fracstack.default_max_size(shape), 48)
        self.assertEqual(max(fracstack.boxcount(np.ones(shape))[0]), 48)
        self.assertEqual(int(fracstack.correlation_sums(np.ones(shape))[0].max()), 48)
        self.assertEqual(int(fracstack.lacunarity_boxcount(np.ones(shape))[0].max()), 120)

    def test_bad_mass_option(self):
        with self.assertRaises(ValueError):
            fracstack.boxcount(MASK, sizes=SIZES, mass="grayscale")


class ZeroBorderTests(unittest.TestCase):
    def test_d0_d1_do_not_depend_on_padding(self):
        # 64 is a multiple of every size and 16 offsets is a full 4 x 4 lattice, so the grids line up.
        for mode in ("D0", "D1"):
            with self.subTest(mode):
                kwargs = dict(mode=mode, sizes=SIZES, num_offsets=16, offset_sampling="even", use_min_count=False)
                _, plain = fracstack.boxcount(MASK, **kwargs)
                _, padded = fracstack.boxcount(np.pad(MASK, 64), **kwargs)
                np.testing.assert_allclose(plain, padded, rtol=1e-12)

    def test_solid_square_counts_every_edge_box(self):
        # Over all s² grids, an L-pixel side meets (L - 1)/s + 1 boxes on average.
        L, sizes = 400, np.array([4, 8, 16, 32])
        _, counts = fracstack.boxcount(np.ones((L, L)), sizes=sizes, num_offsets=32 * 32, offset_sampling="even",
                                       use_min_count=False)
        np.testing.assert_allclose(counts, ((L - 1) / sizes + 1) ** 2, rtol=1e-12)
        d = fracstack.compute_dimension(sizes, counts, use_bootstrap_ci=False, finite_size_correction=True)[2]
        self.assertAlmostEqual(d, 2.0, delta=0.01)

if __name__ == "__main__":
    unittest.main()

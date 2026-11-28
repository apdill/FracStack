"""Grid placement shared by D0, D1, D2 and fixed-grid lacunarity."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fracstack  # noqa: E402
from fracstack import grid_offsets  # noqa: E402


def as_set(offsets, count):
    return {tuple(o) for o in offsets[:count].tolist()}


class GridOffsetTests(unittest.TestCase):
    def test_even_lattice(self):
        offsets, counts = grid_offsets([4, 20], 100, (64, 64), sampling="even")
        self.assertEqual(counts.tolist(), [16, 100])  # every offset for small boxes, 10 x 10 otherwise
        self.assertEqual(len(as_set(offsets[0], 16)), 16)
        self.assertEqual(sorted({r for r, _ in offsets[1, :100].tolist()}), list(range(0, 20, 2)))
        np.testing.assert_array_equal(offsets, grid_offsets([4, 20], 100, (64, 64), sampling="even")[0])

    def test_even_fills_a_spare_slot_with_the_centred_grid(self):
        offsets, counts = grid_offsets([20], 50, (105, 113), sampling="even")  # 7 x 7 lattice + 1
        self.assertEqual(counts.tolist(), [50])
        self.assertEqual(tuple(offsets[0, 49]), (2, 6))  # ((105 % 20) // 2, (113 % 20) // 2)
        self.assertEqual(len(as_set(offsets[0], 50)), 50)
        _, counts = grid_offsets([20], 50, (100, 100), sampling="even")  # centred grid is (0, 0), already in the lattice
        self.assertEqual(counts.tolist(), [49])

    def test_random_offsets_are_distinct_in_range_seeded_and_include_the_centred_grid(self):
        shape = (105, 113)
        offsets, counts = grid_offsets([5, 40], 50, shape, seed=7)
        self.assertEqual(counts.tolist(), [25, 50])  # capped at the 25 distinct offsets of a 5 px box
        for i, s in enumerate((5, 40)):
            used = offsets[i, :counts[i]]
            self.assertEqual(len(as_set(used, counts[i])), counts[i])
            self.assertTrue(((used >= 0) & (used < s)).all())
            self.assertEqual(tuple(used[0]), ((shape[0] % s) // 2, (shape[1] % s) // 2))
        np.testing.assert_array_equal(offsets, grid_offsets([5, 40], 50, shape, seed=7)[0])
        self.assertFalse(np.array_equal(offsets, grid_offsets([5, 40], 50, shape, seed=8)[0]))

    def test_random_sampling_leaves_global_numpy_state_alone(self):
        np.random.seed(123)
        expected = np.random.random()
        np.random.seed(123)
        grid_offsets([16], 20, (64, 64), seed=1)
        self.assertEqual(np.random.random(), expected)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            grid_offsets([8], 0, (64, 64))
        with self.assertRaises(ValueError):
            grid_offsets([8], 4, (64, 64), sampling="sobol")

    def test_d0_d1_d2_accept_both_samplings(self):
        pattern = (np.random.default_rng(5).random((256, 256)) < 0.05).astype(np.uint8)
        for mode in ("D0", "D1", "D2"):
            for sampling in ("even", "random"):
                sizes, counts = fracstack.boxcount(pattern, mode=mode, num_sizes=5, min_size=4, max_size=32,
                                                   num_offsets=16, offset_sampling=sampling, seed=0)
                self.assertTrue(np.all(np.isfinite(counts)), (mode, sampling))


if __name__ == "__main__":
    unittest.main()

"""Point-cloud box counting: exact counts on sets built to order, the raster identity, the range rule."""
import sys
import unittest
import warnings
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fracstack  # noqa: E402
from fracstack import (  # noqa: E402
    boxcount_points, measure_dimension_points, normalize_points, point_grid_offsets,
    points_to_grid, r2floor_magspan_range,
)

LADDER = np.array([3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 63, 80, 100, 126, 159, 200, 252, 317, 400])


def carpet_cells(depth):
    """Integer (ix, iy) of the 8**depth cells of the Sierpinski carpet, side 3**-depth."""
    keep = [(a, b) for a in range(3) for b in range(3) if (a, b) != (1, 1)]
    cells = np.zeros((1, 2), dtype=np.int64)
    for _ in range(depth):
        cells = (3 * cells[:, None, :] + np.array(keep)[None, :, :]).reshape(-1, 2)
    return cells


def menger_cells(depth):
    """Integer (ix, iy, iz) of the 20**depth cells of the Menger sponge."""
    keep = [c for c in product(range(3), repeat=3) if sum(v == 1 for v in c) < 2]
    cells = np.zeros((1, 3), dtype=np.int64)
    for _ in range(depth):
        cells = (3 * cells[:, None, :] + np.array(keep)[None, :, :]).reshape(-1, 3)
    return cells


def cloud_of_cells(cells, per_axis):
    """Cell centres plus the two opposite corners of the unit cube.

    The corners belong to cells that are already occupied, so they change no
    count; they make the cloud's bounding cube the unit cube, which puts the
    box boundaries on the cell boundaries.
    """
    ndim = cells.shape[1]
    return np.vstack([(cells + 0.5) / per_axis, np.zeros((1, ndim)), np.ones((1, ndim))])


def brute_force_count(unit, d, offset):
    """Occupied boxes as a set of index tuples: floor(x*d + offset), top face in the box below."""
    boxes = set()
    for row in unit:
        idx = []
        for x, o in zip(row, offset):
            top = int(np.ceil(d + o)) - 1
            idx.append(min(int(np.floor(x * d + o)), top))
        boxes.add(tuple(idx))
    return len(boxes)


class ExactCountTests(unittest.TestCase):
    def test_sierpinski_carpet_counts_are_powers_of_eight(self):
        pts = cloud_of_cells(carpet_cells(4), 81)
        _, counts = boxcount_points(pts, [1, 3, 9, 27, 81, 243])
        # below the cell size every centre has its own box, and so do the two corner points
        np.testing.assert_array_equal(counts, [1, 8, 64, 512, 4096, 4096 + 2])

    def test_menger_sponge_counts_are_powers_of_twenty(self):
        pts = cloud_of_cells(menger_cells(3), 27)
        _, counts = boxcount_points(pts, [1, 3, 9, 27])
        np.testing.assert_array_equal(counts, [1, 20, 400, 8000])

    def test_matches_brute_force_in_two_three_and_four_dimensions(self):
        rng = np.random.default_rng(11)
        for ndim in (2, 3, 4):
            pts = np.vstack([rng.random((400, ndim)), np.zeros((1, ndim)), np.ones((1, ndim)),
                             np.full((1, ndim), 0.5)])       # on the faces and on a grid line
            unit, _, _ = normalize_points(pts)
            offsets = np.vstack([np.zeros(ndim), np.full(ndim, 0.5), rng.random((3, ndim)), np.ones(ndim)])
            divisions = [1, 2, 3, 7, 16]
            _, _, used, placement = boxcount_points(pts, divisions, offsets=offsets, return_placements=True)
            np.testing.assert_array_equal(used, offsets)
            for i, d in enumerate(divisions):
                for j, offset in enumerate(offsets):
                    with self.subTest(ndim=ndim, d=d, offset=j):
                        self.assertEqual(placement[i, j], brute_force_count(unit, d, offset))

    def test_cube_corners_share_one_box_at_one_division(self):
        corners = np.array(list(product([0.0, 1.0], repeat=3)))
        _, counts = boxcount_points(corners, [1, 2])
        np.testing.assert_array_equal(counts, [1, 8])

    def test_cluster_on_a_grid_line(self):
        # a tight cluster around the centre of the cube, plus two corners that pin the container
        ndim = 3
        signs = np.array(list(product([-1.0, 1.0], repeat=ndim)))
        pts = np.vstack([0.5 + 1e-3 * signs, np.zeros((1, ndim)), np.ones((1, ndim))])
        # aligned grid, 2 divisions: the cluster straddles all 2**3 boxes
        np.testing.assert_array_equal(boxcount_points(pts, [2])[1], [8])
        # two placements (aligned, and half a box along every axis): the shifted grid holds the
        # cluster in one box and each corner in its own
        offsets = [[0, 0, 0], [0.5, 0.5, 0.5]]
        _, least, _, placement = boxcount_points(pts, [2], offsets=offsets, return_placements=True)
        np.testing.assert_array_equal(placement, [[8, 3]])
        np.testing.assert_array_equal(least, [3])
        _, mean = boxcount_points(pts, [2], offsets=offsets, use_min_count=False)
        np.testing.assert_allclose(mean, [5.5])
        _, gmean = boxcount_points(pts, [2], offsets=offsets, use_min_count=False, mean='geometric')
        np.testing.assert_allclose(gmean, [np.sqrt(24.0)])
        # a third placement, shifted along the first axis only: the cluster straddles the other
        # two axes (4 boxes) and each corner has its own box
        offsets = [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0]]
        _, _, _, placement = boxcount_points(pts, [2], offsets=offsets, return_placements=True)
        np.testing.assert_array_equal(placement, [[8, 3, 6]])
        _, mean = boxcount_points(pts, [2], offsets=offsets, use_min_count=False)
        np.testing.assert_allclose(mean, [17.0 / 3.0])
        _, gmean = boxcount_points(pts, [2], offsets=offsets, use_min_count=False, mean='geometric')
        np.testing.assert_allclose(gmean, [144.0 ** (1.0 / 3.0)])

    def test_minimum_over_placements_never_exceeds_the_aligned_grid(self):
        pts = np.random.default_rng(2).random((3000, 2)) ** 2
        divisions = [3, 5, 9, 17, 40]
        _, aligned = boxcount_points(pts, divisions)
        _, least = boxcount_points(pts, divisions, num_offsets=16)
        self.assertTrue((least <= aligned).all())
        self.assertTrue((least < aligned).any())


class OffsetTests(unittest.TestCase):
    def test_even_lattice_sizes_and_spacing(self):
        self.assertEqual(point_grid_offsets(125, 3).shape, (125, 3))     # integer cube root, not 4.999
        self.assertEqual(point_grid_offsets(100, 3).shape, (64, 3))
        self.assertEqual(point_grid_offsets(1, 3).tolist(), [[0.0, 0.0, 0.0]])
        np.testing.assert_allclose(np.unique(point_grid_offsets(16, 2)), [0, 0.25, 0.5, 0.75])
        np.testing.assert_allclose(np.unique(point_grid_offsets(25, 2, endpoint=True)),
                                   [0, 0.25, 0.5, 0.75, 1.0])

    def test_random_offsets_are_seeded_and_leave_global_state_alone(self):
        np.random.seed(123)
        expected_next = np.random.RandomState(123).random()
        a = point_grid_offsets(6, 3, sampling='random', seed=7)
        b = point_grid_offsets(6, 3, sampling='random', seed=7)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a[0].tolist(), [0.0, 0.0, 0.0])
        self.assertTrue(((a >= 0) & (a < 1)).all())
        self.assertEqual(np.random.random(), expected_next)

    def test_bad_arguments_are_refused(self):
        pts = np.random.default_rng(0).random((10, 2))
        with self.assertRaises(ValueError):
            boxcount_points(pts, [2, 4], offsets=[[0.0, 1.5]])
        with self.assertRaises(ValueError):
            boxcount_points(pts, [2.5, 4])
        with self.assertRaises(ValueError):
            boxcount_points(pts, [2, 4], mean='median')
        for bad in (np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, 'NaN or infinite'):
                boxcount_points(np.array([[0.0, 0.0], [1.0, bad], [0.5, 0.5]]), [2])
        with self.assertRaises(ValueError):
            boxcount_points(np.ones((5, 3)), [2])                       # all points coincide
        with self.assertRaises(ValueError):
            normalize_points(pts, container='bounding_sphere')

    def test_box_labels_must_fit_in_64_bits(self):
        pts = np.random.default_rng(0).random((4, 3))
        boxcount_points(pts, [2097150])                                 # (d + 1)**3 < 2**63
        with self.assertRaises(ValueError):
            boxcount_points(pts, [2097151])


class NormalizeTests(unittest.TestCase):
    def test_bounding_cube_is_centred_and_isotropic(self):
        rng = np.random.default_rng(4)
        pts = rng.random((500, 3)) * [4.0, 2.0, 1.0] + [10.0, 20.0, 30.0]
        pts = np.vstack([pts, [10, 20, 30], [14, 22, 31]])
        unit, origin, extent = normalize_points(pts)
        self.assertAlmostEqual(extent, 4.0)
        np.testing.assert_allclose(origin, [10.0, 19.0, 28.5])
        np.testing.assert_allclose(unit.min(axis=0), [0.0, 0.25, 0.375])
        np.testing.assert_allclose(unit.max(axis=0), [1.0, 0.75, 0.625])

    def test_counts_ignore_scale_and_position(self):
        pts = np.random.default_rng(5).random((5000, 3)) ** 1.5
        divisions = [3, 7, 20, 61]
        _, a = boxcount_points(pts, divisions)
        _, b = boxcount_points(pts * 8.0 + [5.0, -3.0, 1.0], divisions)
        np.testing.assert_array_equal(a, b)

    def test_sizes_are_in_data_units(self):
        pts = np.array([[0.0, 0.0], [6.0, 3.0]])
        sizes, _ = boxcount_points(pts, [1, 2, 3])
        np.testing.assert_allclose(sizes, [6.0, 3.0, 2.0])


class RasterTests(unittest.TestCase):
    def test_axis_order_and_direction(self):
        grid = points_to_grid([[0.0, 0.0], [1.0, 1.0], [0.9, 0.3]], 4)
        self.assertEqual(np.argwhere(grid).tolist(), [[0, 0], [3, 1], [3, 3]])
        grid = points_to_grid([[0, 0, 0], [1, 1, 1], [0.1, 0.4, 0.9]], 4)
        self.assertEqual(np.argwhere(grid).tolist(), [[0, 0, 0], [0, 1, 3], [3, 3, 3]])

    def test_round_trip_of_a_voxel_array(self):
        rng = np.random.default_rng(6)
        for shape in ((16, 16), (9, 9, 9)):
            voxels = (rng.random(shape) < 0.2).astype(np.uint8)
            voxels[(0,) * len(shape)] = voxels[(-1,) * len(shape)] = 1
            m = shape[0]
            pts = np.vstack([(np.argwhere(voxels) + 0.5) / m, np.zeros((1, len(shape))), np.ones((1, len(shape)))])
            np.testing.assert_array_equal(points_to_grid(pts, m), voxels)

    def test_raster_and_point_counts_agree_in_2d(self):
        # box sizes that divide the resolution: the image counter and the point counter
        # must count the same boxes, dense and sparse kernels alike
        m = 64
        pts = cloud_of_cells(carpet_cells(3), 27)
        pts = np.vstack([pts, np.random.default_rng(8).random((2000, 2)) ** 3])
        grid = points_to_grid(pts, m)
        sizes = [1, 2, 4, 8, 16, 32]
        _, from_points = boxcount_points(pts, [m // s for s in sizes])
        for threshold in (0.0, 1.0):
            with self.subTest(sparse_threshold=threshold):
                _, from_grid = fracstack.boxcount(grid, mode='D0', sizes=sizes, num_offsets=1,
                                                  sparse_threshold=threshold)
                np.testing.assert_array_equal(np.asarray(from_grid, dtype=float), from_points)
        self.assertEqual(from_points[0], grid.sum())

    def test_raster_and_point_counts_agree_in_3d(self):
        m = 27
        pts = cloud_of_cells(menger_cells(3), m)
        grid = points_to_grid(pts, m)
        self.assertEqual(int(grid.sum()), 8000)
        sizes, from_grid = fracstack.boxcount_3d(grid, mode='D0', num_sizes=4, min_size=1, max_size=m,
                                                 num_offsets=1)
        self.assertEqual([int(s) for s in sizes], [1, 3, 9, 27])
        _, from_points = boxcount_points(pts, [m // int(s) for s in sizes])
        np.testing.assert_array_equal(np.asarray(from_grid, dtype=float), from_points)
        np.testing.assert_array_equal(from_points, [8000, 400, 20, 1])


class ScalingRangeTests(unittest.TestCase):
    def test_exact_power_law(self):
        chosen = r2floor_magspan_range(LADDER, 7.0 * LADDER ** 1.5)
        self.assertAlmostEqual(chosen['D'], 1.5, places=9)
        self.assertEqual((chosen['mag_start_division'], chosen['mag_end_division']), (3, 400))
        self.assertTrue(chosen['threshold_met'])

    def test_stops_where_the_counts_saturate(self):
        counts = np.minimum(LADDER.astype(float) ** 2, 100.0 ** 2)      # every later scale: one count
        with warnings.catch_warnings():
            warnings.simplefilter('error')                              # a constant run must not warn
            chosen = r2floor_magspan_range(LADDER, counts)
        self.assertAlmostEqual(chosen['D'], 2.0, places=9)
        self.assertEqual((chosen['min_division'], chosen['max_division']), (3, 100))
        self.assertEqual(chosen['mag_end_division'], 100)

    def test_longest_straight_stretch_wins(self):
        # two exact power laws of slope 2 separated by a jump: the fit must sit in the longer one
        for jump_at, expected in ((8, (20, 400)), (14, (3, 63))):
            counts = LADDER.astype(float) ** 2
            counts[jump_at:] *= 3.0
            chosen = r2floor_magspan_range(LADDER, counts, min_decade_span=0.5)
            with self.subTest(jump_at=jump_at):
                self.assertAlmostEqual(chosen['D'], 2.0, places=9)
                self.assertEqual((chosen['mag_start_division'], chosen['mag_end_division']), expected)
                self.assertGreaterEqual(chosen['min_division'], expected[0])
                self.assertLessEqual(chosen['max_division'], expected[1])

    def test_tolerance_is_in_natural_log_units(self):
        # divisions 50 and up sit exp(0.08) above the power law of divisions 3-40: outside a 0.05
        # tolerance in natural logs, inside it if the residual were taken in base 10 (0.035)
        counts = LADDER.astype(float) ** 1.5
        counts[12:] *= np.exp(0.08)
        chosen = r2floor_magspan_range(LADDER, counts, min_R2=0.99999, min_decade_span=0.5)
        self.assertAlmostEqual(chosen['D'], 1.5, places=9)
        self.assertEqual((chosen['mag_start_division'], chosen['mag_end_division']), (3, 40))
        chosen = r2floor_magspan_range(LADDER, counts, min_R2=0.99999, min_decade_span=0.5, residual_tol=0.1)
        self.assertEqual((chosen['mag_start_division'], chosen['mag_end_division']), (3, 400))

    def test_range_extends_towards_coarse_and_fine_scales(self):
        # the eight coarsest scales (divisions 3-16) sit exp(0.08) above the power law of 20-400
        counts = LADDER.astype(float) ** 1.5
        counts[:8] *= np.exp(0.08)
        chosen = r2floor_magspan_range(LADDER, counts, min_R2=0.99999, min_decade_span=0.5)
        self.assertEqual((chosen['mag_start_division'], chosen['mag_end_division']), (20, 400))
        chosen = r2floor_magspan_range(LADDER, counts, min_R2=0.99999, min_decade_span=0.5, residual_tol=0.1)
        self.assertAlmostEqual(chosen['D'], 1.5, places=9)
        self.assertEqual((chosen['mag_start_division'], chosen['mag_end_division']), (3, 400))
        self.assertGreaterEqual(chosen['min_division'], 20)             # the fit itself stays on its line

    def test_ranked_by_described_range_not_by_fitted_width(self):
        # divisions 3-25 lie on a line of slope 1.5; divisions 40-400 lie on a line of slope 1.54
        # that crosses the first at division 126 and is never more than 0.047 from it there. The
        # first line therefore describes every scale within the 0.05 tolerance (3-400), while the
        # second, extended back, is 0.065 off at division 25 and describes 32-400 only. The second
        # is the WIDER fit (one decade against 0.92), so ranking by fitted width would return 1.54.
        x = np.log(LADDER.astype(float))
        counts = np.exp(1.5 * x)
        counts[11:] = np.exp(1.5 * x[11:] + 0.04 * (x[11:] - np.log(126.0)))
        counts[10] *= np.exp(0.03)                                      # division 32: on neither line
        chosen = r2floor_magspan_range(LADDER, counts, min_R2=1 - 1e-9, min_decade_span=0.5)
        self.assertAlmostEqual(chosen['D'], 1.5, places=9)
        self.assertLessEqual(chosen['max_division'], 25)
        self.assertEqual((chosen['mag_start_division'], chosen['mag_end_division']), (3, 400))

    def test_shortest_allowed_window(self):
        chosen = r2floor_magspan_range([3, 10, 30, 100, 300], np.array([3, 10, 30, 100, 300.0]) ** 1.7)
        self.assertEqual(chosen['n_candidates'], 1)
        self.assertAlmostEqual(chosen['D'], 1.7, places=9)
        self.assertEqual(r2floor_magspan_range([3, 10, 30, 100], [9, 100, 900, 1e4])['n_candidates'], 0)

    def test_magnification_range_stops_at_the_first_scale_off_the_line(self):
        # one scale (division 32) sits exp(0.5) off an exact power law; the range that the fit
        # describes must end there and not resume on the far side
        counts = LADDER.astype(float) ** 1.5
        counts[10] *= np.exp(0.5)
        chosen = r2floor_magspan_range(LADDER, counts, min_R2=0.99999, min_decade_span=0.5)
        self.assertAlmostEqual(chosen['D'], 1.5, places=9)
        self.assertEqual((chosen['mag_start_division'], chosen['mag_end_division']), (40, 400))

    def test_slope_window_and_no_candidates(self):
        chosen = r2floor_magspan_range(LADDER, 7.0 * LADDER, d_min=1.1)
        self.assertEqual(chosen['n_candidates'], 0)
        self.assertTrue(np.isnan(chosen['D']))
        self.assertAlmostEqual(r2floor_magspan_range(LADDER, 7.0 * LADDER)['D'], 1.0, places=9)

    def test_floor_relaxes_with_a_warning(self):
        noise = np.exp(np.random.default_rng(3).normal(0, 0.15, len(LADDER)))
        with self.assertWarns(RuntimeWarning):
            chosen = r2floor_magspan_range(LADDER, LADDER ** 1.5 * noise)
        self.assertFalse(chosen['threshold_met'])
        self.assertLess(chosen['R2'], 0.999)

    def test_reference_values(self):
        # a wavy curve that saturates; values from the implementation this rule was ported from
        counts = [6, 9, 13, 17, 28, 41, 62, 87, 122, 171, 250, 355, 511, 754, 1127, 1630, 2358, 3376,
                  4000, 4000, 4000, 4000]
        chosen = r2floor_magspan_range(LADDER, counts)
        self.assertEqual(chosen['D'], 1.5893703472497915)
        self.assertEqual(chosen['R2'], 0.9994983619664538)
        self.assertEqual((chosen['min_division'], chosen['max_division']), (3, 200))
        self.assertEqual(chosen['n_candidates'], 75)

    def test_bad_curves_are_refused(self):
        with self.assertRaises(ValueError):
            r2floor_magspan_range([3, 2, 5, 9, 12], [1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            r2floor_magspan_range([2, 3, 5, 9, 12], [1, 2, 0, 4, 5])


class MeasureDimensionTests(unittest.TestCase):
    def test_carpet_dimension(self):
        pts = cloud_of_cells(carpet_cells(6), 729)
        result = measure_dimension_points(pts, divisions=[1, 3, 9, 27, 81, 243, 729], scaling_range='all')
        self.assertAlmostEqual(result['D'], np.log(8) / np.log(3), places=9)
        self.assertAlmostEqual(result['R2'], 1.0, places=9)

    def test_menger_dimension(self):
        pts = cloud_of_cells(menger_cells(4), 81)
        result = measure_dimension_points(pts, divisions=[1, 3, 9, 27, 81], scaling_range='all')
        self.assertAlmostEqual(result['D'], np.log(20) / np.log(3), places=9)

    def test_range_rule_drops_the_saturated_scales(self):
        pts = np.random.default_rng(9).random((20_000, 2))
        fitted = measure_dimension_points(pts, max_divisions=2000, num_divisions=60)
        everything = measure_dimension_points(pts, max_divisions=2000, num_divisions=60, scaling_range='all')
        self.assertLess(fitted['range']['max_division'], 300)           # 20,000 points fill ~141 x 141 boxes
        self.assertGreater(fitted['D'], 1.85)
        self.assertLess(everything['D'], 1.7)                           # the plateau drags a global fit down
        self.assertAlmostEqual(fitted['D'], fitted['range']['D'], places=9)
        self.assertEqual(len(fitted['valid_sizes']), fitted['range']['stop'] - fitted['range']['start'] + 1)
        self.assertEqual(len(fitted['counts']), len(fitted['divisions']))

    def test_options_reach_the_counter(self):
        pts = np.random.default_rng(10).normal(size=(4000, 3))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)               # a sphere's surface
        divisions = [3, 4, 6, 9, 13, 19, 28, 41, 60]
        for options in ({'num_offsets': 27},
                        {'num_offsets': 8, 'use_min_count': False},
                        {'num_offsets': 8, 'use_min_count': False, 'mean': 'geometric'},
                        {'num_offsets': 6, 'offset_sampling': 'random', 'seed': 5}):
            with self.subTest(**options):
                _, expected = boxcount_points(pts, divisions, **options)
                result = measure_dimension_points(pts, divisions=divisions, scaling_range='all', **options)
                np.testing.assert_array_equal(result['counts'], expected)
        _, aligned = boxcount_points(pts, divisions)
        _, shifted = boxcount_points(pts, divisions, num_offsets=27)
        self.assertTrue((shifted < aligned).any())                      # the options do change the counts

    def test_a_ladder_needs_a_finest_scale(self):
        with self.assertRaises(ValueError):
            measure_dimension_points(np.random.default_rng(0).random((100, 2)))
        with self.assertRaises(ValueError):
            measure_dimension_points(np.random.default_rng(0).random((100, 2)), max_divisions=50,
                                     scaling_range='widest')


if __name__ == "__main__":
    unittest.main()

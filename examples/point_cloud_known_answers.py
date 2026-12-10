#!/usr/bin/env python3
"""
Point-cloud box counting on sets whose dimension is known.

Each object is sampled as a point cloud, counted three ways (one aligned grid;
the minimum over shifted grids; the geometric mean over shifted grids), and
fitted with the default scaling-range rule. The table printed at the end is the
estimated D minus the exact D, as the median over the seeds.

    python examples/point_cloud_known_answers.py                # the table in docs/point_cloud_box_counting.md
    python examples/point_cloud_known_answers.py --points 50000 --seeds 1    # a quick look

Nothing is written to disk unless --csv is given.
"""
import argparse
import sys
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fracstack import boxcount_points, r2floor_magspan_range  # noqa: E402
from fracstack.grids import get_sizes  # noqa: E402

KOCH_DEPTH = 8
CARPET_DEPTH = 7
MENGER_DEPTH = 5


# ---------------------------------------------------------------------------------------------
# objects: each returns an (N, D) cloud of points drawn uniformly on the set
# ---------------------------------------------------------------------------------------------
def _ifs_cells(keep, depth, n, rng):
    """n random points on a depth-`depth` generation of a 3x3(x3) removal fractal."""
    keep = np.asarray(keep)
    pos = np.zeros((n, keep.shape[1]))
    for _ in range(depth):
        pos = (pos + keep[rng.integers(0, len(keep), n)]) / 3.0        # prepend one base-3 digit
    return pos + rng.random(pos.shape) / 3.0 ** depth                  # uniform inside the last cell


def carpet(n, rng):
    keep = [c for c in product(range(3), repeat=2) if c != (1, 1)]
    return _ifs_cells(keep, CARPET_DEPTH, n, rng)


def menger(n, rng):
    keep = [c for c in product(range(3), repeat=3) if sum(v == 1 for v in c) < 2]
    return _ifs_cells(keep, MENGER_DEPTH, n, rng)


def koch(n, rng):
    pts = np.array([[0.0, 0.0], [1.0, 0.0]])
    for _ in range(KOCH_DEPTH):
        a, b = pts[:-1], pts[1:]
        d = (b - a) / 3.0
        peak = a + d + d @ np.array([[0.5, np.sqrt(3) / 2], [-np.sqrt(3) / 2, 0.5]])
        pts = np.vstack([np.stack([a, a + d, peak, a + 2 * d], axis=1).reshape(-1, 2), b[-1:]])
    seg = rng.integers(0, len(pts) - 1, n)                              # all segments have one length
    t = rng.random((n, 1))
    return pts[seg] + t * (pts[seg + 1] - pts[seg])


def segment(ndim):
    def make(n, rng):
        return rng.random((n, 1)) * np.ones((1, ndim))
    return make


def filled(ndim):
    def make(n, rng):
        return rng.random((n, ndim))
    return make


def plane(n, rng):
    return np.column_stack([rng.random((n, 2)), np.zeros(n)])


def rotated(make):
    """The same object turned by a generic rotation, so no face lies along the grid."""
    def wrapped(n, rng):
        pts = make(n, rng)
        q, r = np.linalg.qr(np.random.default_rng(12345).normal(size=(pts.shape[1],) * 2))
        return pts @ (q * np.sign(np.diag(r))).T
    return wrapped


LOG = np.log
OBJECTS = [
    # name, exact D, generator
    ('2-D  segment, oblique', 1.0, rotated(segment(2))),
    ('2-D  Koch curve, aligned', LOG(4) / LOG(3), koch),
    ('2-D  Koch curve, rotated', LOG(4) / LOG(3), rotated(koch)),
    ('2-D  Sierpinski carpet, aligned', LOG(8) / LOG(3), carpet),
    ('2-D  Sierpinski carpet, rotated', LOG(8) / LOG(3), rotated(carpet)),
    ('2-D  filled square, aligned', 2.0, filled(2)),
    ('2-D  filled square, rotated', 2.0, rotated(filled(2))),
    ('3-D  segment, oblique', 1.0, rotated(segment(3))),
    ('3-D  flat sheet, aligned', 2.0, plane),
    ('3-D  flat sheet, rotated', 2.0, rotated(plane)),
    ('3-D  Menger sponge, aligned', LOG(20) / LOG(3), menger),
    ('3-D  Menger sponge, rotated', LOG(20) / LOG(3), rotated(menger)),
    ('3-D  filled cube, aligned', 3.0, filled(3)),
    ('3-D  filled cube, rotated', 3.0, rotated(filled(3))),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--points', type=int, default=200_000, help='points per cloud')
    parser.add_argument('--seeds', type=int, default=3, help='clouds per object')
    parser.add_argument('--shifts-per-axis', type=int, default=3, help='grid placements per axis')
    parser.add_argument('--max-divisions-2d', type=int, default=2000)
    parser.add_argument('--max-divisions-3d', type=int, default=400)
    parser.add_argument('--num-divisions', type=int, default=60)
    parser.add_argument('--csv', type=str, default=None, help='write every fit to this file')
    args = parser.parse_args()

    rows = []
    started = time.time()
    for name, exact, make in OBJECTS:
        for seed in range(args.seeds):
            pts = make(args.points, np.random.default_rng(seed))
            ndim = pts.shape[1]
            top = args.max_divisions_2d if ndim == 2 else args.max_divisions_3d
            divisions = np.unique(get_sizes(args.num_divisions, 3, top))
            _, _, _, placements = boxcount_points(pts, divisions, num_offsets=args.shifts_per_axis ** ndim,
                                                  return_placements=True)
            curves = {'aligned': placements[:, 0].astype(float),
                      'shifted, minimum': placements.min(axis=1).astype(float),
                      'shifted, geometric mean': np.exp(np.log(placements).mean(axis=1))}
            for grid, counts in curves.items():
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)     # a relaxed floor is recorded below
                    fit = r2floor_magspan_range(divisions, counts)
                rows.append({'object': name, 'exact_D': exact, 'seed': seed, 'grid': grid, 'D': fit['D'],
                             'R2': fit['R2'], 'min_division': fit['min_division'],
                             'max_division': fit['max_division'], 'threshold_met': fit['threshold_met']})
        print(f'  {name}: done ({time.time() - started:.0f} s)', file=sys.stderr)

    grids = ['aligned', 'shifted, minimum', 'shifted, geometric mean']
    print(f'\nD - exact D, median of {args.seeds} clouds of {args.points:,} points; '
          f'{args.shifts_per_axis} grid placements per axis; * = the R^2 floor was relaxed\n')
    print('| object | exact D | ' + ' | '.join(grids) + ' | fitted divisions (aligned) |')
    print('|---|---|' + '---|' * (len(grids) + 1))
    for name, exact, _ in OBJECTS:
        cells = []
        for grid in grids:
            sel = [r for r in rows if r['object'] == name and r['grid'] == grid]
            values = np.array([r['D'] for r in sel])
            if np.isnan(values).any():
                cells.append('no fit')
                continue
            star = '' if all(r['threshold_met'] for r in sel) else ' *'
            cells.append(f'{np.median(values) - exact:+.3f}{star}')
        first = next(r for r in rows if r['object'] == name and r['grid'] == 'aligned')
        cells.append(f"{first['min_division']}–{first['max_division']}")
        print(f'| {name} | {exact:.4f} | ' + ' | '.join(cells) + ' |')

    if args.csv:
        import csv
        with open(args.csv, 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'\nwrote {args.csv}', file=sys.stderr)


if __name__ == '__main__':
    main()

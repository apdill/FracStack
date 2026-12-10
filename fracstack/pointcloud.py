"""Box counting on point clouds: coordinates in, no pixel or voxel grid in between.

The rest of the package counts boxes on an image array, where the pixel is the
smallest scale. Here the input is an (N, D) array of point coordinates (D = 2 or
3, or more), the boxes are laid over the cloud's own bounding cube, and the scale
is the number of ``divisions`` of that cube along each axis. A point cloud has no
pixel, so its finest usable scale is set by how many points there are, not by a
grid; picking the fitted range of scales is therefore part of the estimate, and
`r2floor_magspan_range` is the rule supplied for it.

`points_to_grid` turns a cloud into a pixel or voxel array for the image-based
functions, and at box sizes that divide the grid resolution the two routes count
the same boxes (see its Notes).
"""
import math
import warnings

import numpy as np

from .fitting import compute_dimension
from .grids import get_sizes

_INT64_MAX = 2 ** 63 - 1
_CONTAINERS = ('bounding_cube',)
_MEANS = ('arithmetic', 'geometric')
_SAMPLINGS = ('even', 'random')
_SCALING_RANGES = ('r2floor_magspan', 'all')


def _as_points(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 1 or points.shape[1] < 1:
        raise ValueError(f"points must be an (N, D) array with N, D >= 1; got shape {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("points contains NaN or infinite coordinates")
    return points


def _as_divisions(divisions):
    arr = np.asarray(divisions)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError("divisions must be a 1-D sequence of positive integers")
    as_int = arr.astype(np.int64)
    if not np.array_equal(as_int, arr) or (as_int < 1).any():
        raise ValueError("divisions must be positive integers")
    return as_int


def normalize_points(points, container='bounding_cube'):
    """
    Scale a point cloud isotropically into the unit cube [0, 1]^D.

    Parameters
    ----------
    points : array-like, shape (N, D)
        Point coordinates, one row per point.
    container : {'bounding_cube'}, default 'bounding_cube'
        The cube the boxes subdivide. 'bounding_cube' is centred on the
        midpoint of the cloud's bounding box and its edge is the WIDEST axis
        span, so the widest axis fills [0, 1] exactly and the others are
        centred inside it. The same factor is applied to every axis: shapes
        are not distorted.

    Returns
    -------
    unit : np.ndarray, shape (N, D)
        Coordinates in [0, 1].
    origin : np.ndarray, shape (D,)
        Lower corner of the cube, in the units of `points`.
    extent : float
        Edge length of the cube, in the units of `points`. A box at
        ``divisions = d`` has edge ``extent / d``.

    Notes
    -----
    The dimension does not depend on the cube in the limit of small boxes, but
    over a finite range of scales it does, mostly through where the box
    boundaries fall on the cloud. Report the container with the result.
    """
    points = _as_points(points)
    if container not in _CONTAINERS:
        raise ValueError(f"container must be one of {_CONTAINERS}, got {container!r}")
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = 0.5 * (lo + hi)
    radius = float(np.max(hi - lo) / 2.0)
    if not radius > 0:
        raise ValueError("all points coincide: the bounding cube has zero extent")
    unit = np.clip(0.5 * (((points - center) / radius) + 1.0), 0.0, 1.0)
    return unit, center - radius, 2.0 * radius


def point_grid_offsets(num_offsets, ndim, sampling='even', seed=None, endpoint=False):
    """
    Grid placements for point-cloud box counting, as fractions of one box.

    A placement moves the grid's origin by ``-offset / divisions`` of the cube
    edge along each axis, so the same placements serve every box size. The
    unshifted grid (all zeros) is always the first placement.

    Parameters
    ----------
    num_offsets : int
        Number of placements wanted.
    ndim : int
        Dimension of the points.
    sampling : {'even', 'random'}, default 'even'
        'even': a lattice with k placements per axis, k the largest integer
        with ``k ** ndim <= num_offsets``, so ``k ** ndim`` placements are
        returned (125 for num_offsets=125 in 3-D, 64 for num_offsets=100).
        'random': the unshifted grid plus ``num_offsets - 1`` placements drawn
        uniformly from [0, 1)^ndim with a generator seeded by `seed` (global
        NumPy state is not touched).
    seed : int, optional
        Seed for sampling='random'.
    endpoint : bool, default False
        Only for sampling='even'. False spaces the lattice as ``i / k``
        (i = 0..k-1), every placement distinct. True uses
        ``linspace(0, 1, k)``, which includes offset 1.0: that is the unshifted
        grid again, so it counts the aligned grid more than once (8 of 125
        placements instead of 1 of 64 for k = 5 in 3-D). It does not change a
        minimum; it does weight a mean.

    Returns
    -------
    np.ndarray, shape (P, ndim)
        Offsets in [0, 1] (1.0 only with endpoint=True).
    """
    if isinstance(num_offsets, bool) or int(num_offsets) != num_offsets or num_offsets < 1:
        raise ValueError("num_offsets must be an integer of at least 1")
    if isinstance(ndim, bool) or int(ndim) != ndim or ndim < 1:
        raise ValueError("ndim must be an integer of at least 1")
    if sampling not in _SAMPLINGS:
        raise ValueError("sampling must be 'even' or 'random'")
    num_offsets, ndim = int(num_offsets), int(ndim)
    if sampling == 'random':
        if endpoint:
            raise ValueError("endpoint applies to sampling='even' only")
        rng = np.random.default_rng(seed)
        return np.vstack([np.zeros((1, ndim)), rng.random((num_offsets - 1, ndim))])
    k = 1
    while (k + 1) ** ndim <= num_offsets:
        k += 1
    axis = np.linspace(0.0, 1.0, k) if (endpoint and k > 1) else np.arange(k) / k
    mesh = np.meshgrid(*([axis] * ndim), indexing='ij')
    return np.column_stack([m.ravel() for m in mesh])


def _count_fixed(unit, d):
    """Occupied boxes of the unshifted grid with d divisions per axis.

    Each point's box index along an axis is floor(x * d); a point exactly on the
    top face (x == 1) belongs to the last box. The indices are packed into one
    int64 key per point (base-d digits, one axis at a time, so no (N, D) temporary
    is built) and the occupied boxes are the distinct keys.
    """
    keys = None
    for axis in range(unit.shape[1]):
        binned = np.minimum((unit[:, axis] * d).astype(np.int64), d - 1)
        if keys is None:
            keys = binned
        else:
            keys *= d
            keys += binned
    return len(np.unique(keys))


def _count_shifted(unit, d, offset):
    """Occupied boxes with the grid origin moved by -offset / d along each axis.

    A point x then lies in box floor(x * d + offset), so an axis has d + 1 boxes
    for 0 < offset < 1. The clamp keeps a point on the top face in the box below
    it for every offset, which makes offset 0 identical to `_count_fixed`.
    """
    keys = None
    for axis in range(unit.shape[1]):
        top = int(math.ceil(d + offset[axis])) - 1
        binned = np.minimum(np.floor(unit[:, axis] * d + offset[axis]).astype(np.int64), top)
        if keys is None:
            keys = binned
        else:
            keys *= (d + 1)
            keys += binned
    return len(np.unique(keys))


def boxcount_points(points, divisions, num_offsets=1, use_min_count=True, mean='arithmetic',
                    offset_sampling='even', seed=None, offsets=None, container='bounding_cube',
                    return_placements=False):
    """
    Count the boxes a point cloud occupies, at each of a list of scales.

    Parameters
    ----------
    points : array-like, shape (N, D)
        Point coordinates, one row per point.
    divisions : array-like of int
        Number of boxes along each edge of the container at each scale. The
        box edge is ``extent / divisions``.
    num_offsets : int, default 1
        Grid placements per scale (see `point_grid_offsets`). 1 is the single
        grid aligned with the container.
    use_min_count : bool, default True
        With several placements: True keeps the smallest count at each scale
        (the closest to a minimal cover). False takes a mean, chosen by `mean`.
    mean : {'arithmetic', 'geometric'}, default 'arithmetic'
        The mean used when use_min_count is False. 'geometric' averages
        log(count), which is the average of what the fit sees.
    offset_sampling : {'even', 'random'}, default 'even'
        How the placements are chosen. Both are reproducible ('random' through
        `seed`).
    seed : int, optional
        Seed for offset_sampling='random'.
    offsets : array-like, shape (P, D), optional
        Explicit placements as fractions of a box, each in [0, 1]. Overrides
        num_offsets, offset_sampling and seed.
    container : {'bounding_cube'}, default 'bounding_cube'
        See `normalize_points`.
    return_placements : bool, default False
        Also return the offsets used and the count at every placement.

    Returns
    -------
    sizes : np.ndarray, shape (len(divisions),)
        Box edge at each scale, in the units of `points`.
    counts : np.ndarray, shape (len(divisions),), float
        Occupied boxes at each scale (whole numbers unless a mean was taken).
    offsets : np.ndarray, shape (P, D)
        Only with return_placements=True.
    placement_counts : np.ndarray, shape (len(divisions), P), int64
        Only with return_placements=True.

    Notes
    -----
    Cost is one sort of N keys per scale and placement. Moving the grid adds
    one box per axis, so the minimum over placements is never above the count
    of the aligned grid, as long as the unshifted grid is one of the
    placements (it always is unless `offsets` leaves it out).

    Examples
    --------
    >>> pts = np.random.default_rng(0).random((100_000, 2))      # a filled square
    >>> sizes, counts = boxcount_points(pts, [2, 4, 8, 16])
    >>> counts
    array([  4.,  16.,  64., 256.])
    """
    points = _as_points(points)
    divisions = _as_divisions(divisions)
    if mean not in _MEANS:
        raise ValueError(f"mean must be one of {_MEANS}, got {mean!r}")
    ndim = points.shape[1]
    if offsets is None:
        offsets = point_grid_offsets(num_offsets, ndim, sampling=offset_sampling, seed=seed)
    else:
        offsets = np.asarray(offsets, dtype=float)
        if offsets.ndim != 2 or offsets.shape[1] != ndim or len(offsets) < 1:
            raise ValueError(f"offsets must have shape (P, {ndim}); got {offsets.shape}")
        if not np.isfinite(offsets).all() or (offsets < 0).any() or (offsets > 1).any():
            raise ValueError("offsets must lie in [0, 1] (fractions of one box)")
    d_max = int(divisions.max())
    if (d_max + 1) ** ndim > _INT64_MAX:
        raise ValueError(f"divisions up to {d_max} in {ndim} dimensions need more box labels than "
                         f"a 64-bit integer holds; lower the largest division")
    unit, _, extent = normalize_points(points, container=container)

    placement_counts = np.empty((len(divisions), len(offsets)), dtype=np.int64)
    for i, d in enumerate(divisions):
        d = int(d)
        for j, offset in enumerate(offsets):
            if not offset.any():
                placement_counts[i, j] = _count_fixed(unit, d)
            else:
                placement_counts[i, j] = _count_shifted(unit, d, offset)

    if use_min_count:
        counts = placement_counts.min(axis=1).astype(float)
    elif mean == 'arithmetic':
        counts = placement_counts.mean(axis=1)
    else:
        counts = np.exp(np.log(placement_counts).mean(axis=1))
    sizes = extent / divisions
    if return_placements:
        return sizes, counts, offsets, placement_counts
    return sizes, counts


def _regress(x, y):
    """Slope, intercept and r of y on x; scipy.stats.linregress's own arithmetic.

    Mean and `np.cov(bias=1)` in scipy's order of operations, so the R^2 used to
    break ties between windows is the number scipy would give. Returns None when
    y is constant: the correlation is then undefined, and a run of scales with
    one count (every point alone in its box) is not a scaling range.
    """
    xmean = np.mean(x, None)
    ymean = np.mean(y, None)
    ssxm, ssxym, _, ssym = np.cov(x, y, bias=1).flat
    if ssym == 0:
        return None
    slope = ssxym / ssxm
    intercept = ymean - slope * xmean
    r = ssxym / np.sqrt(ssxm * ssym)
    if r > 1.0:
        r = 1.0
    elif r < -1.0:
        r = -1.0
    return slope, intercept, r


def r2floor_magspan_range(divisions, counts, min_points=5, min_R2=0.999, min_decade_span=1.0,
                          residual_tol=0.05, d_min=None, d_max=None, return_all=False):
    """
    Pick the fitted range of a box-counting curve: straight first, then long.

    Every run of at least `min_points` consecutive scales spanning at least
    `min_decade_span` decades is fitted by least squares (log count against
    log divisions; the slope is the dimension). Runs whose R^2 reaches
    `min_R2` are kept, and among them the winner is the one whose line stays
    close to the curve over the longest stretch of scales, inside the run and
    beyond both of its ends (its "magnification range").

    Parameters
    ----------
    divisions : array-like of int
        Divisions per axis at each scale, ascending.
    counts : array-like
        Occupied boxes at each scale (from `boxcount_points`).
    min_points : int, default 5
        Fewest scales in a fitted run.
    min_R2 : float, default 0.999
        The straightness floor. If no run reaches it, the floor drops to the
        best R^2 available, a warning is issued and the result carries
        ``threshold_met = False``.
    min_decade_span : float, default 1.0
        Smallest ``log10(max division / min division)`` of a fitted run.
    residual_tol : float, default 0.05
        How far (in natural-log units of the count, about 5 %) the curve may
        sit from a run's fitted line while still counting towards that run's
        magnification range. The range is extended outward from the run one
        scale at a time and stops at the first scale beyond the tolerance.
    d_min, d_max : float, optional
        Keep only runs whose slope lies in [d_min, d_max]. Off by default.
        Use it to exclude the trivial regimes, e.g. the slope-1 tail of a
        sampled curve.
    return_all : bool, default False
        Also return every candidate run, best first, under the key 'ranked'.

    Returns
    -------
    dict
        'D' (slope of the winning run, NaN if no run qualifies), 'R2',
        'intercept' (natural log), 'start', 'stop' (indices into `divisions`,
        stop inclusive), 'min_division', 'max_division',
        'mag_start_division', 'mag_end_division', 'mag_span_decades',
        'span_decades', 'threshold_met', 'n_candidates'.

    Notes
    -----
    Ranking, in order: reaches the floor; magnification range in decades; R^2;
    fitted span in decades. Ties keep the order of enumeration (shorter runs
    first, then lower starting scale).

    The rule trades bias for reproducibility. The magnification range rewards
    a line that still fits where the curve has begun to bend, so on a set
    whose scaling stops inside the scanned range (too few points to fill the
    smallest boxes, or a sampled curve's own spacing) the slope comes out
    below the dimension, by about 0.1 for a filled plane sampled with a
    million points. Check the returned range against the scales the data can
    resolve.
    """
    divisions = _as_divisions(divisions)
    counts = np.asarray(counts, dtype=float)
    if counts.shape != divisions.shape:
        raise ValueError("divisions and counts must have the same length")
    if (np.diff(divisions) <= 0).any():
        raise ValueError("divisions must be strictly ascending")
    if not (counts > 0).all():
        raise ValueError("counts must be positive")
    if isinstance(min_points, bool) or int(min_points) != min_points or min_points < 2:
        raise ValueError("min_points must be an integer of at least 2")
    min_points = int(min_points)
    log_d, log_n = np.log(divisions), np.log(counts)
    n = len(divisions)

    candidates = []
    for width in range(min_points, n + 1):
        for start in range(n - width + 1):
            stop = start + width
            fitted = _regress(log_d[start:stop], log_n[start:stop])
            if fitted is None:
                continue
            slope, intercept, r = fitted
            residuals = log_n - (slope * log_d + intercept)
            mag_start = start
            for i in range(start - 1, -1, -1):
                if abs(residuals[i]) <= residual_tol:
                    mag_start = i
                else:
                    break
            mag_end = stop - 1
            for i in range(stop, n):
                if abs(residuals[i]) <= residual_tol:
                    mag_end = i
                else:
                    break
            if d_min is not None and slope < d_min:
                continue
            if d_max is not None and slope > d_max:
                continue
            span = np.log10(divisions[stop - 1] / divisions[start])
            if span < min_decade_span:
                continue
            candidates.append({
                'D': float(slope), 'R2': float(r ** 2), 'intercept': float(intercept),
                'start': start, 'stop': stop - 1,
                'min_division': int(divisions[start]), 'max_division': int(divisions[stop - 1]),
                'mag_start_division': int(divisions[mag_start]),
                'mag_end_division': int(divisions[mag_end]),
                'mag_span_decades': float(np.log10(float(divisions[mag_end]) / float(divisions[mag_start]))),
                'span_decades': float(span),
            })

    if not candidates:
        out = {'D': np.nan, 'R2': np.nan, 'intercept': np.nan, 'start': None, 'stop': None,
               'min_division': None, 'max_division': None, 'mag_start_division': None,
               'mag_end_division': None, 'mag_span_decades': np.nan, 'span_decades': np.nan,
               'threshold_met': False, 'n_candidates': 0}
        if return_all:
            out['ranked'] = []
        return out

    best_r2 = max(c['R2'] for c in candidates)
    floor = float(min_R2)
    threshold_met = best_r2 >= floor
    if not threshold_met:
        warnings.warn(f"no fitted range reached R^2 >= {min_R2}; using the best available "
                      f"(R^2 = {best_r2:.5f})", RuntimeWarning, stacklevel=2)
        floor = best_r2
    for c in candidates:
        c['_passes'] = bool(c['R2'] >= floor - 1e-12)
    candidates.sort(key=lambda c: (c['_passes'], c['mag_span_decades'], c['R2'], c['span_decades']),
                    reverse=True)
    for c in candidates:
        del c['_passes']
    out = dict(candidates[0])
    out['threshold_met'] = bool(threshold_met)
    out['n_candidates'] = len(candidates)
    if return_all:
        out['ranked'] = candidates
    return out


def measure_dimension_points(points, divisions=None, num_divisions=100, min_divisions=3,
                             max_divisions=None, scaling_range='r2floor_magspan', num_offsets=1,
                             use_min_count=True, mean='arithmetic', offset_sampling='even',
                             seed=None, container='bounding_cube', min_points=5, min_R2=0.999,
                             min_decade_span=1.0, residual_tol=0.05, d_min=None, d_max=None,
                             use_weighted_fit=False, use_bootstrap_ci=False, n_bootstrap=1000,
                             bootstrap_seed=None):
    """
    Box-counting dimension (D0) of a point cloud.

    Counts occupied boxes with `boxcount_points`, chooses the fitted range of
    scales, and fits the dimension over it with `compute_dimension`.

    Parameters
    ----------
    points : array-like, shape (N, D)
        Point coordinates, one row per point.
    divisions : array-like of int, optional
        The scales, as boxes per container edge. If omitted, `num_divisions`
        scales are spread geometrically from `min_divisions` to
        `max_divisions` (`get_sizes`), and `max_divisions` must be given: a
        point cloud has no pixel to set the finest scale.
    num_divisions : int, default 100
    min_divisions : int, default 3
        The coarsest scale. Three boxes per edge is the first grid that can
        tell a shape from the cube that contains it.
    max_divisions : int, optional
        The finest scale. Required when `divisions` is omitted.
    scaling_range : {'r2floor_magspan', 'all'}, default 'r2floor_magspan'
        'r2floor_magspan' picks the fitted scales with
        `r2floor_magspan_range` (using min_points, min_R2, min_decade_span,
        residual_tol, d_min, d_max). 'all' fits every scale given, as
        `measure_dimension` does for images; the result is then only as good
        as the range of scales passed in.
    num_offsets, use_min_count, mean, offset_sampling, seed, container
        Passed to `boxcount_points`.
    use_weighted_fit, use_bootstrap_ci, n_bootstrap, bootstrap_seed
        Passed to `compute_dimension` for the final fit.

    Returns
    -------
    dict
        'D', 'valid_sizes', 'valid_counts', 'fit', 'R2', 'ci_low', 'ci_high'
        as `measure_dimension` returns them, for the fitted scales only, plus
        'divisions', 'sizes', 'counts' (every scale counted), 'origin',
        'extent', 'scaling_range' and, for 'r2floor_magspan', 'range' (the
        dict from `r2floor_magspan_range`).

    Notes
    -----
    'D' comes from `compute_dimension` on the selected scales. With the
    default unweighted fit it equals the slope `r2floor_magspan_range` reports
    to rounding (log10 against natural log).

    Examples
    --------
    >>> square = np.random.default_rng(0).random((200_000, 2))
    >>> result = measure_dimension_points(square, max_divisions=300)
    >>> round(result['D'], 1)
    2.0
    """
    if scaling_range not in _SCALING_RANGES:
        raise ValueError(f"scaling_range must be one of {_SCALING_RANGES}, got {scaling_range!r}")
    points = _as_points(points)
    if divisions is None:
        if max_divisions is None:
            raise ValueError("give divisions=, or max_divisions= for a geometric ladder: a point "
                             "cloud has no pixel size to set the finest scale")
        if min_divisions < 1 or max_divisions <= min_divisions:
            raise ValueError("need 1 <= min_divisions < max_divisions")
        divisions = np.unique(get_sizes(int(num_divisions), int(min_divisions), int(max_divisions)))
    divisions = _as_divisions(divisions)
    _, origin, extent = normalize_points(points, container=container)
    sizes, counts = boxcount_points(points, divisions, num_offsets=num_offsets,
                                    use_min_count=use_min_count, mean=mean,
                                    offset_sampling=offset_sampling, seed=seed, container=container)
    out = {'divisions': divisions, 'sizes': sizes, 'counts': counts, 'origin': origin,
           'extent': extent, 'scaling_range': scaling_range}
    keep = slice(None)
    if scaling_range == 'r2floor_magspan':
        chosen = r2floor_magspan_range(divisions, counts, min_points=min_points, min_R2=min_R2,
                                       min_decade_span=min_decade_span, residual_tol=residual_tol,
                                       d_min=d_min, d_max=d_max)
        out['range'] = chosen
        if chosen['n_candidates'] == 0:
            out.update({'D': np.nan, 'valid_sizes': np.array([]), 'valid_counts': np.array([]),
                        'fit': np.full(2, np.nan), 'R2': np.nan, 'ci_low': np.nan, 'ci_high': np.nan})
            return out
        keep = slice(chosen['start'], chosen['stop'] + 1)
    valid_sizes, valid_counts, d_value, fit, r2, ci_low, ci_high = compute_dimension(
        sizes[keep], counts[keep], mode='D0', use_weighted_fit=use_weighted_fit,
        use_bootstrap_ci=use_bootstrap_ci, n_bootstrap=n_bootstrap, random_seed=bootstrap_seed)
    out.update({'D': d_value, 'valid_sizes': valid_sizes, 'valid_counts': valid_counts,
                'fit': fit, 'R2': r2, 'ci_low': ci_low, 'ci_high': ci_high})
    return out


def points_to_grid(points, resolution, container='bounding_cube'):
    """
    Rasterise a point cloud into a binary pixel (2-D) or voxel (3-D) array.

    Parameters
    ----------
    points : array-like, shape (N, D)
        Point coordinates, one row per point.
    resolution : int
        Cells along each edge of the container. The array has shape
        ``(resolution,) * D``; a 3-D cloud at resolution 1000 is 1 GB.
    container : {'bounding_cube'}, default 'bounding_cube'
        See `normalize_points`.

    Returns
    -------
    np.ndarray, shape (resolution,) * D, uint8
        1 where at least one point falls in the cell, else 0. Array axis k is
        column k of `points`, increasing with the coordinate: ``grid[i, j]``
        is the cell at ``points[:, 0]`` index i and ``points[:, 1]`` index j.
        To draw a 2-D cloud with its first column to the right and its second
        column up, show ``grid.T`` with ``origin='lower'``.

    Notes
    -----
    The cell of a point is ``floor(u * resolution)`` of its `normalize_points`
    coordinate u, with the top face in the last cell: the rule
    `boxcount_points` uses. So for any box size s that divides `resolution`,
    counting occupied boxes of s cells on this array with the grid at the
    array's corner gives exactly the `boxcount_points` count at
    ``divisions = resolution / s``. At other sizes the image functions meet a
    partial box at the array's edge and the two counts differ.

    Rasterising first sets a floor on the scales that can be used (one cell)
    and merges points closer than a cell; counting the points directly has
    neither limit.

    Examples
    --------
    >>> grid = points_to_grid([[0.0, 0.0], [1.0, 1.0], [0.9, 0.3]], resolution=4)
    >>> np.argwhere(grid).tolist()
    [[0, 0], [3, 1], [3, 3]]
    """
    points = _as_points(points)
    if isinstance(resolution, bool) or int(resolution) != resolution or resolution < 1:
        raise ValueError("resolution must be an integer of at least 1")
    resolution = int(resolution)
    unit, _, _ = normalize_points(points, container=container)
    index = np.minimum((unit * resolution).astype(np.int64), resolution - 1)
    grid = np.zeros((resolution,) * points.shape[1], dtype=np.uint8)
    grid[tuple(index.T)] = 1
    return grid

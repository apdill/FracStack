"""Box sizes, grid offsets and pixel mass shared by every box-counting measure."""
import math
import numpy as np
from .image_processing import pad_image_for_boxcounting


def get_sizes(num_sizes, minsize, maxsize):
    """
    Generate a geometric sequence of box sizes for fractal analysis.
    
    Creates a sequence of box sizes distributed geometrically between minimum and
    maximum values, with adjustments to ensure all sizes are unique integers.
    This distribution is optimal for fractal analysis as it provides good coverage
    across different scales while maintaining approximately equal spacing in log space.
    
    Parameters
    ----------
    num_sizes : int
        Number of box sizes to generate
    minsize : int
        Minimum box size (inclusive)
    maxsize : int
        Maximum box size (inclusive)
        
    Returns
    -------
    list
        List of unique integer box sizes in ascending order. May contain fewer than
        num_sizes elements if the range is too small to accommodate all unique sizes.
        
    Notes
    -----
    The algorithm works by:
    1. Generating a geometric sequence using numpy.geomspace
    2. Rounding to nearest integers
    3. Ensuring all sizes are unique by incrementing duplicates
    4. Truncating if maximum size is reached
    
    The geometric distribution ensures that the ratio between consecutive sizes
    is approximately constant, which is important for fractal analysis where
    we're interested in power-law scaling relationships.
    
    Examples
    --------
    >>> get_sizes(5, 1, 100)
    [1, 3, 10, 32, 100]
    
    >>> get_sizes(10, 2, 5)  # Small range
    [2, 3, 4, 5]  # Returns fewer sizes due to range limitation
    
    See Also
    --------
    boxcount : Main function that uses this to generate size sequences
    """
    sizes = list(np.around(np.geomspace(minsize, maxsize, num_sizes)).astype(int))
    for index in range(1, len(sizes)):
        size = sizes[index]
        prev_size = sizes[index - 1]
        if size <= prev_size:
            sizes[index] = prev_size + 1
            if prev_size == maxsize:
                return sizes[:index]
    return sizes


def default_max_size(shape):
    """Default largest box for dimension fits (D0, D1, D2): a fifth of the shorter side."""
    return max(1, min(shape[:2]) // 5)


def grid_offsets(sizes, num_offsets, shape, sampling='random', seed=None):
    """
    Grid offsets (row, col) for box counting, one set per box size.

    Every box-counting measure (D0, D1, D2 and fixed-grid lacunarity) places its
    grids with these offsets; each offset lies in [0, size) on both axes. The
    grid centred on the array, offset ((H % s) // 2, (W % s) // 2), is always
    one of them when there is room for it.

    Parameters
    ----------
    sizes : array-like of int
        Box sizes.
    num_offsets : int
        Grids per size. A box of size s has s² distinct grids, so smaller boxes
        get at most s².
    shape : tuple of int
        (H, W) of the array the grids are laid over.
    sampling : {'random', 'even'}, default 'random'
        'random': the centred grid plus num_offsets - 1 other distinct offsets
        drawn uniformly without replacement, from a generator seeded with
        `seed` (global NumPy state is not touched).
        'even': a k x k lattice with k = floor(sqrt(num_offsets)), spread
        evenly across one box width (offsets floor(i * s / k), i = 0..k-1, per
        axis), plus the centred grid if num_offsets leaves a spare slot and the
        lattice does not already contain it. Deterministic.
    seed : int, optional
        Seed for sampling='random'.

    Returns
    -------
    offsets : np.ndarray, shape (len(sizes), max_count, 2), int64
        Rows past ``counts[i]`` are unused.
    counts : np.ndarray, shape (len(sizes),), int64
        Number of offsets for each size.
    """
    if num_offsets < 1:
        raise ValueError("num_offsets must be at least 1")
    if sampling not in ('even', 'random'):
        raise ValueError("sampling must be 'even' or 'random'")
    H, W = shape[:2]
    rng = np.random.default_rng(seed) if sampling == 'random' else None
    k = max(1, math.isqrt(int(num_offsets)))
    per_size = []
    for s in sizes:
        s = int(s)
        n = min(int(num_offsets), s * s)
        centred = ((H % s) // 2, (W % s) // 2)
        if sampling == 'even':
            axis = np.unique(np.floor(np.arange(k) * s / k).astype(np.int64))
            rows, cols = np.meshgrid(axis, axis, indexing="ij")
            o = np.column_stack([rows.ravel(), cols.ravel()])
            if len(o) < n and not ((o[:, 0] == centred[0]) & (o[:, 1] == centred[1])).any():
                o = np.vstack([o, centred])
        else:
            c = centred[0] * s + centred[1]
            others = rng.choice(s * s - 1, size=n - 1, replace=False)
            flat = np.concatenate([[c], others + (others >= c)])
            o = np.column_stack([flat // s, flat % s])
        per_size.append(o.astype(np.int64))
    counts = np.array([len(o) for o in per_size], dtype=np.int64)
    offsets = np.zeros((len(per_size), int(counts.max()) if len(per_size) else 0, 2), dtype=np.int64)
    for i, o in enumerate(per_size):
        offsets[i, :len(o)] = o
    return offsets, counts


def as_mass(array, mass='binary'):
    """
    Pixel masses for box counting.

    'binary': non-zero pixels get mass 1; raises ValueError unless the image
    holds zeros and at most one other value. 'intensity': pixel values as given.
    """
    array = np.asarray(array)
    if mass == 'intensity':
        return array
    if mass != 'binary':
        raise ValueError("mass must be 'binary' or 'intensity'")
    nonzero = array[array != 0]
    if nonzero.size and np.any(nonzero != nonzero.flat[0]):
        raise ValueError("mass='binary' needs a binary image (zeros and one other value); "
                         "threshold it first or use mass='intensity'")
    return (array != 0).astype(np.uint8)


def _mass_array_and_sizes(array, sizes, num_sizes, min_size, max_size, pad_factor, pad_kwargs, name, mass,
                          max_divisor):
    """Validated float64 mass array (optionally padded) and the box sizes to evaluate.

    Sizes default to `num_sizes` sizes between `min_size` (1) and the shorter
    side of the unpadded image divided by `max_divisor`; sizes larger than the
    (padded) array are dropped.
    """
    mass = as_mass(array, mass)
    if mass.ndim != 2:
        raise ValueError(f"{name} expects a 2D array")
    if sizes is not None:
        size_list = sorted({int(s) for s in sizes if s is not None})
    else:
        lo = max(1, 1 if min_size is None else int(min_size))
        hi = max(1, min(mass.shape) // max_divisor) if max_size is None else int(max_size)
        size_list = get_sizes(num_sizes, lo, hi) if hi >= lo else []
    if pad_factor is not None and size_list:
        mass = pad_image_for_boxcounting(mass, max(size_list), pad_factor=pad_factor, **(pad_kwargs or {}))
    mass = np.ascontiguousarray(mass, dtype=np.float64)
    if not np.all(np.isfinite(mass)) or (mass < 0).any():
        raise ValueError(f"{name} expects finite, non-negative pixel values (mass)")
    H, W = mass.shape
    return mass, np.array([s for s in size_list if 0 < s <= min(H, W)], dtype=np.int32)

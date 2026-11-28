"""Box-counting measures D0, D1 and D2 over a set of box sizes."""
import numpy as np
from .kernels import numba_d0_optimized, numba_d0_sparse, numba_d1_optimized
from .grids import as_mass, default_max_size, get_sizes, grid_offsets
from .correlation import correlation_sums


def boxcount(array, mode='D0', num_sizes=10, min_size=None, max_size=None, sizes=None, num_offsets=1,
             sparse_threshold=0.025, use_min_count=True, seed=None, offset_sampling='random', mass='binary'):
    """
    Box-counting measures over a set of box sizes.

    Parameters
    ----------
    array : np.ndarray
        2D array to analyze; see `mass` (D0 counts boxes with any mass).
        The array gets a zero border of the largest box size, so the pattern
        is treated as a bounded object on an empty background and boxes at
        the edges are not lost.
    mode : {'D0', 'D1', 'D2'}, default 'D0'
        - 'D0': box counts
        - 'D1': entropy of box masses (bits)
        - 'D2': correlation sum Σ p_i² (see `correlation_sums`, method='box')
    num_sizes : int, default 10
        Number of box sizes, geometrically spaced between min_size and max_size.
    min_size, max_size : int, optional
        Defaults to 1 and a fifth of the shorter side (`default_max_size`).
    sizes : array-like of int, optional
        Explicit box sizes; overrides num_sizes, min_size and max_size.
    num_offsets : int, default 1
        Grids per box size (see `grid_offsets`).
    sparse_threshold : float, default 0.025
        D0 uses the sparse-coordinate kernel when at most this fraction of
        pixels is non-zero (same result, faster on sparse images).
    use_min_count : bool, default True
        D0 only: minimum count over grids (True) or the mean (False).
    seed : int, optional
        Seed for offset_sampling='random'.
    offset_sampling : {'random', 'even'}, default 'random'
        How grid offsets are placed (see `grid_offsets`).
    mass : {'binary', 'intensity'}, default 'binary'
        'binary': every non-zero pixel has unit mass; the image must be
        binary (zeros and one other value), otherwise a ValueError asks to
        threshold it or choose 'intensity'. 'intensity': pixel values are the
        mass (finite, non-negative, zero background).

    Returns
    -------
    (sizes, measures) : (list of int, list of float)
        Pass to `compute_dimension`.
    """
    array = np.ascontiguousarray(as_mass(array, mass).astype(np.float32))
    if sizes is None:
        min_size = 1 if min_size is None else min_size
        max_size = default_max_size(array.shape) if max_size is None else max_size
        sizes = get_sizes(num_sizes, min_size, max_size)
    sizes_arr = np.asarray(sizes, dtype=np.int64)
    if mode not in ('D0', 'D1', 'D2'):
        raise ValueError("Invalid mode, use 'D0', 'D1', or 'D2'")
    if sizes_arr.size == 0:
        return [], []

    if mode == 'D2':
        sizes_arr, corr, _ = correlation_sums(array, sizes=sizes_arr, method='box', num_offsets=num_offsets,
                                              offset_sampling=offset_sampling, seed=seed, mass='intensity')
        return sizes_arr.tolist(), corr.tolist()

    array = np.pad(array, int(sizes_arr.max()))

    offsets, offset_counts = grid_offsets(sizes_arr, num_offsets, array.shape, sampling=offset_sampling, seed=seed)
    if mode == 'D1':
        counts = numba_d1_optimized(array, sizes_arr, offsets, offset_counts)
    elif np.count_nonzero(array) / array.size <= sparse_threshold:
        counts = numba_d0_sparse(array, sizes_arr, offsets, offset_counts, sparse_threshold, use_min_count)
    else:
        counts = numba_d0_optimized(array, sizes_arr, offsets, offset_counts, use_min_count)
    return sizes_arr.tolist(), counts.tolist()

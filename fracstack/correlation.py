"""Correlation sums for the correlation dimension D2."""
import numpy as np
from .kernels import numba_d2_gliding, numba_d2_grid
from .grids import _mass_array_and_sizes, grid_offsets


def correlation_sums(array,
                          num_sizes=10,
                          min_size=None,
                          max_size=None,
                          sizes=None,
                          pad_factor=None,
                          pad_kwargs=None,
                          method='gliding',
                          num_offsets=100,
                          offset_sampling='random',
                          seed=None,
                          mass='binary'):
    """
    Correlation sums Σ p_i² per box size, for the correlation dimension D2
    (the slope of log Σ p_i² against log size; see `compute_dimension`,
    mode='D2'). Computed with box-count or gliding windows.

    Parameters
    ----------
    array : np.ndarray
        2D array; see `mass`.
    num_sizes : int, default 10
        Number of box sizes to generate when explicit `sizes` not provided.
    min_size, max_size : int, optional
        Minimum and maximum box sizes. Default to 1 and a fifth of the
        shorter side of the image (`default_max_size`), as for D0 and D1.
    sizes : array-like, optional
        Explicit box sizes.
    pad_factor : float, optional
        Optional padding factor applied via pad_image_for_boxcounting.
    pad_kwargs : dict, optional
        Additional padding kwargs.
    method : {'gliding', 'box'}, default 'gliding'
        Both give the mean over grids of Σ p_i², p_i = box mass / total mass,
        so D2 is the slope of log Σ p_i² vs log size. 'gliding' uses all
        size² grids (every box position) and is deterministic; 'box' uses
        `num_offsets` grids. The array gets a zero border of the largest box
        size, so the pattern is treated as a bounded object on an empty
        background and no mass is lost at the edges.
    num_offsets, offset_sampling, seed :
        For method='box': grids per size and how they are placed (see
        `grid_offsets`).
    mass : {'binary', 'intensity'}, default 'binary'
        'binary': every non-zero pixel has unit mass; the image must be
        binary (zeros and one other value), otherwise a ValueError asks to
        threshold it or choose 'intensity'. 'intensity': pixel values are the
        mass (finite, non-negative, zero background).

    Returns
    -------
    tuple
        (sizes, correlation_sums, window_counts); window_counts is the number
        of box positions per size (per grid for method='box').
    """
    padded_array, sizes_arr = _mass_array_and_sizes(
        array, sizes, num_sizes, min_size, max_size, pad_factor, pad_kwargs, "correlation_sums", mass, 5)
    if sizes_arr.size == 0:
        return sizes_arr, np.array([], dtype=np.float64), np.array([], dtype=np.int64)

    # A zero border of the largest box size keeps all mass inside complete boxes at every position.
    bordered = np.pad(padded_array, int(sizes_arr.max()))
    if method == 'gliding':
        corr, window_counts = numba_d2_gliding(bordered, sizes_arr)
    elif method == 'box':
        offsets, offset_counts = grid_offsets(sizes_arr, num_offsets, bordered.shape, sampling=offset_sampling, seed=seed)
        corr, window_counts = numba_d2_grid(bordered, sizes_arr, offsets, offset_counts)
    else:
        raise ValueError("method must be 'box' or 'gliding'")

    return sizes_arr, corr, window_counts

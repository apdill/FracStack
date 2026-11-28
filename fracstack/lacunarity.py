"""Lacunarity by gliding or fixed-grid boxes."""
import numpy as np
from .kernels import numba_lacunarity_boxcount, numba_lacunarity_gliding
from .grids import _mass_array_and_sizes, grid_offsets


def lacunarity_boxcount(array,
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
                        conditional=False,
                        mass='binary'):
    """
    Compute lacunarity using either gliding-box or non-gliding (box-count) methods.

    Lacunarity at box size r is Λ(r) = E[M²] / E[M]² = 1 + Var(M) / E[M]²,
    where M is the mass (sum of pixel values) inside an r x r box.

    Parameters
    ----------
    array : np.ndarray
        2D array to analyse; see `mass`. With mass='intensity' the background
        must be 0: a non-zero background adds mass to every box and pulls Λ
        towards 1.
    num_sizes : int, default 10
        Number of box sizes to generate when explicit `sizes` are not provided.
    min_size : int, optional
        Minimum box size. Defaults to 1.
    max_size : int, optional
        Maximum box size. Defaults to half the shorter image side, the most
        common choice in the lacunarity literature. Larger boxes give few
        independent samples (a fixed grid of boxes of half the image holds
        only 4 boxes), and Λ tends to 1 as r approaches the image size.
    sizes : array-like, optional
        Explicit iterable of box sizes to evaluate. When provided, `num_sizes`,
        `min_size`, and `max_size` are ignored.
    pad_factor : float, optional
        Optional padding factor applied via pad_image_for_boxcounting before
        the calculation. Off by default, and best left off: added empty
        border is measured as part of the pattern and raises Λ, so values
        are then only comparable between images padded identically.
    pad_kwargs : dict, optional
        Additional keyword arguments forwarded to pad_image_for_boxcounting.
    method : {'gliding', 'box'}, default 'gliding'
        Choose between gliding-box lacunarity (Allain & Cloitre, 1991) and
        non-gliding box-count lacunarity (Plotnick et al., 1996).
    num_offsets, offset_sampling, seed :
        For `method='box'`: grids per size and how they are placed (see
        `grid_offsets`). The reported value is the mean over grids. Ignored
        when `method='gliding'`.
    conditional : bool, default False
        When `method='box'`, compute conditional lacunarity (occupied boxes
        only). The default includes empty boxes (unconditional variant).
    mass : {'binary', 'intensity'}, default 'binary'
        'binary': every non-zero pixel has unit mass; the image must be
        binary (zeros and one other value), otherwise a ValueError asks to
        threshold it or choose 'intensity'. 'intensity': pixel values are the
        mass (finite, non-negative, zero background).

    Returns
    -------
    tuple
        (sizes, lacunarity, mean_mass, variance, window_counts) where all arrays
        are aligned with the evaluated box sizes. Variance is the population
        variance of the box mass. Lacunarity entries may be NaN when a scale
        has no occupied windows.
    """
    padded_array, sizes_arr = _mass_array_and_sizes(
        array, sizes, num_sizes, min_size, max_size, pad_factor, pad_kwargs, "lacunarity_boxcount", mass, 2)
    if sizes_arr.size == 0:
        empty = np.array([], dtype=np.float64)
        return sizes_arr, empty, empty, empty, np.array([], dtype=np.int64)

    if method == 'gliding':
        lac, mean_mass, var, window_counts = numba_lacunarity_gliding(padded_array, sizes_arr)
    elif method == 'box':
        offsets, offset_counts = grid_offsets(sizes_arr, num_offsets, padded_array.shape, sampling=offset_sampling, seed=seed)
        lac, mean_mass, var, window_counts = numba_lacunarity_boxcount(
            padded_array,
            sizes_arr,
            offsets,
            offset_counts,
            conditional=conditional,
        )
    else:
        raise ValueError("method must be 'gliding' or 'box'")

    return sizes_arr, lac, mean_mass, var, window_counts

"""Numba box-counting kernels (D0, D1, D2, lacunarity) and their helpers."""
import numpy as np
from numba import njit, prange


@njit(nogil=True, cache=True)
def get_bounding_box(array):
    """
    Compute the tight bounding box of all non-zero pixels in a 2D array.
    
    This function finds the smallest rectangle that contains all non-zero pixels,
    which is used by the optimized box counting algorithms to skip empty regions
    and improve performance.
    
    Parameters
    ----------
    array : np.ndarray
        2D array to analyze (typically binary, but works with any numeric array)
        
    Returns
    -------
    tuple
        (min_row, min_col, max_row, max_col) defining the bounding box where:
        - min_row, min_col: Top-left corner (inclusive)
        - max_row, max_col: Bottom-right corner (exclusive, suitable for slicing)
        
        Returns (0, 0, 0, 0) if the array contains no non-zero pixels.
        
    Notes
    -----
    The algorithm works by:
    1. Scanning all pixels to identify which rows and columns contain non-zero values
    2. Finding the first and last non-zero row and column
    3. Returning coordinates in a format suitable for array slicing
    
    The returned coordinates follow Python slicing conventions where max_row and
    max_col are exclusive bounds, so array[min_row:max_row, min_col:max_col] 
    gives the bounding box contents.
    
    This function is numba-compiled for performance as it's called frequently
    by the optimized box counting algorithms.
    """
    H, W = array.shape
    
    # Find rows and columns that contain non-zero pixels
    row_has_data = np.zeros(H, dtype=np.bool_)
    col_has_data = np.zeros(W, dtype=np.bool_)
    
    for i in range(H):
        for j in range(W):
            if array[i, j] > 0:
                row_has_data[i] = True
                col_has_data[j] = True
    
    # Find the bounds of non-zero regions
    min_row, max_row = H, -1
    min_col, max_col = W, -1
    
    for i in range(H):
        if row_has_data[i]:
            if min_row == H:
                min_row = i
            max_row = i
    
    for j in range(W):
        if col_has_data[j]:
            if min_col == W:
                min_col = j
            max_col = j
    
    if min_row == H:  # No non-zero pixels found
        return 0, 0, 0, 0
    
    return min_row, min_col, max_row + 1, max_col + 1


@njit(nogil=True, cache=True)
def box_intersects_bounds(row, col, size, min_row, min_col, max_row, max_col):
    """
    Check if a box intersects with a given bounding box region.
    
    This function is used by the optimized box counting algorithms to determine
    whether a box at a given position could potentially contain non-zero pixels,
    allowing the algorithm to skip empty regions for better performance.
    
    Parameters
    ----------
    row : int
        Top-left row coordinate of the box to test
    col : int
        Top-left column coordinate of the box to test
    size : int
        Size of the box (both width and height)
    min_row : int
        Minimum row of the bounding box (inclusive)
    min_col : int
        Minimum column of the bounding box (inclusive)
    max_row : int
        Maximum row of the bounding box (exclusive)
    max_col : int
        Maximum column of the bounding box (exclusive)
        
    Returns
    -------
    bool
        True if the box intersects with the bounding box, False otherwise
        
    Notes
    -----
    The function uses standard rectangle intersection logic:
    - Two rectangles don't intersect if one is completely to the left, right,
      above, or below the other
    - The function returns the negation of the non-intersection condition
    
    This is a performance-critical function that's called many times during
    box counting, so it's compiled with numba and kept simple.
    
    The box coordinates follow the same convention as the bounding box:
    - (row, col) is the top-left corner (inclusive)
    - The box extends to (row + size, col + size) (exclusive)
    """
    box_max_row = row + size
    box_max_col = col + size
    
    # Box doesn't intersect if it's completely outside the bounds
    return not (box_max_row <= min_row or row >= max_row or 
                box_max_col <= min_col or col >= max_col)


@njit(nogil=True, parallel=True, cache=True)
def numba_d0_optimized(array, sizes, offsets, offset_counts, use_min_count=False):
    """
    Compute capacity dimension (D0) box counts using bounding box optimization.
    
    Precomputes the bounding box of non-zero pixels and skips boxes outside it.
    
    Parameters
    ----------
    array : np.ndarray
        2D binary array to analyze, should be contiguous float32 for numba compatibility
    sizes : np.ndarray
        1D array of box sizes (in pixels) to test
    offsets, offset_counts : np.ndarray
        Grid offsets and the number used per size, from `grid_offsets`.
    use_min_count : bool, default False
        If True, return minimum count across all offsets for each size.
        If False, return average count across all offsets for each size.
        
    Returns
    -------
    np.ndarray
        1D array of box counts for each size. If use_min_count=True, contains
        minimum counts; if False, contains average counts (may be fractional).
        
    Notes
    -----
    The algorithm works by:
    1. Computing the tight bounding box of all non-zero pixels
    2. For each box size and offset, only processing boxes that intersect the bounding box
    3. Counting boxes that contain at least one non-zero pixel
    4. Combining results across offsets (minimum or average based on use_min_count)
    
    See Also
    --------
    numba_d0_sparse : Specialized version for very sparse arrays
    get_bounding_box : Function that computes the bounding box
    box_intersects_bounds : Function that checks box-bounding box intersection
    """
    results = np.empty(len(sizes), dtype=np.float64)
    
    # Precompute bounding box once for all sizes
    min_row, min_col, max_row, max_col = get_bounding_box(array)
    
    # Early exit for completely empty arrays
    if min_row == max_row and min_col == max_col:
        results.fill(0)
        return results
    
    for idx in prange(len(sizes)):
        size = sizes[idx]
        H, W = array.shape
        
        total_offsets = offset_counts[idx]
        
        if use_min_count:
            # Find minimum count across offsets
            min_count = np.inf
            for offset_idx in range(total_offsets):
                x_off = offsets[idx, offset_idx, 0]
                y_off = offsets[idx, offset_idx, 1]
                
                # Box counting logic with bounding box optimization
                count = 0
                max_x = x_off + ((H - x_off) // size) * size
                max_y = y_off + ((W - y_off) // size) * size
                
                for x in range(x_off, max_x, size):
                    for y in range(y_off, max_y, size):
                        # Skip boxes that don't intersect with bounding box
                        if box_intersects_bounds(x, y, size, min_row, min_col, max_row, max_col):
                            count += array[x:x+size, y:y+size].any()
                
                if count < min_count:
                    min_count = count
            
            results[idx] = min_count if min_count != np.inf else 0
        else:
            # Average count across offsets
            count_sum = 0
            for offset_idx in range(total_offsets):
                x_off = offsets[idx, offset_idx, 0]
                y_off = offsets[idx, offset_idx, 1]
                
                # Box counting logic with bounding box optimization
                count = 0
                max_x = x_off + ((H - x_off) // size) * size
                max_y = y_off + ((W - y_off) // size) * size
                
                for x in range(x_off, max_x, size):
                    for y in range(y_off, max_y, size):
                        # Skip boxes that don't intersect with bounding box
                        if box_intersects_bounds(x, y, size, min_row, min_col, max_row, max_col):
                            count += array[x:x+size, y:y+size].any()
                
                count_sum += count
            
            results[idx] = count_sum / total_offsets if total_offsets > 0 else 0
    
    return results


@njit(nogil=True, parallel=True, cache=True)
def numba_d1_optimized(array, sizes, offsets, offset_counts):
    """
    Compute information dimension (D1) entropy values using bounding box optimization.
    
    Precomputes the bounding box of non-zero pixels and skips boxes outside it.
    
    Parameters
    ----------
    array : np.ndarray
        2D binary array to analyze, should be contiguous float32 for numba compatibility
    sizes : np.ndarray
        1D array of box sizes (in pixels) to test
    offsets, offset_counts : np.ndarray
        Grid offsets and the number used per size, from `grid_offsets`.
        
    Returns
    -------
    np.ndarray
        1D array of entropy values H(ε) for each box size, averaged across all offsets.
        Values are in bits (using log2).
        
    Notes
    -----
    The algorithm works by:
    1. Computing the total mass M = sum of all pixel values in the array
    2. Computing the tight bounding box of all non-zero pixels
    3. For each box size and offset, only processing boxes that intersect the bounding box
    4. Calculating Shannon entropy: H = -Σ p_i * log2(p_i) where p_i = (box_sum_i / M)
    5. Averaging entropy values across all offsets for each size
    
    The information dimension D1 is computed as the negative slope of H(ε) vs log2(ε).
    
    See Also
    --------
    get_bounding_box : Function that computes the bounding box
    box_intersects_bounds : Function that checks box-bounding box intersection
    compute_dimension : Function to compute D1 from entropy values
    """
    results = np.empty(len(sizes), dtype=np.float64)
    M = array.sum()
    H, W = array.shape
    
    # Precompute bounding box once for all sizes
    min_row, min_col, max_row, max_col = get_bounding_box(array)
    
    # Early exit for completely empty arrays
    if M == 0 or (min_row == max_row and min_col == max_col):
        results.fill(0.0)
        return results
    
    for idx in prange(len(sizes)):
        size = sizes[idx]
        if size == 0:
            results[idx] = 0.0
            continue
            
        total_offsets = offset_counts[idx]
        entropy_sum = 0.0
        
        for offset_idx in range(total_offsets):
            # Get offset coordinates
            x_off = offsets[idx, offset_idx, 0]
            y_off = offsets[idx, offset_idx, 1]
            
            # Box processing with bounding box optimization
            max_x = x_off + ((H - x_off) // size) * size
            max_y = y_off + ((W - y_off) // size) * size
            entropy = 0.0
            
            for x in range(x_off, max_x, size):
                for y in range(y_off, max_y, size):
                    # Skip boxes that don't intersect with bounding box
                    if box_intersects_bounds(x, y, size, min_row, min_col, max_row, max_col):
                        box = array[x:x+size, y:y+size]
                        box_sum = box.sum()
                        if box_sum > 0:
                            p = box_sum / M
                            entropy += -p * np.log2(p)
            
            entropy_sum += entropy
        
        # Average across offsets
        results[idx] = entropy_sum / total_offsets if total_offsets > 0 else 0.0
    
    return results


@njit(nogil=True, parallel=True, cache=True)
def numba_d0_sparse(array, sizes, offsets, offset_counts, sparsity_threshold=0.025, use_min_count=False):
    """
    Compute capacity dimension (D0) box counts using sparse coordinate optimization.
    
    This function provides an additional optimization level for very sparse arrays
    by working with a coordinate-based representation of non-zero pixels rather
    than scanning the entire array. It automatically falls back to the bounding
    box optimization if the array is not sparse enough to benefit from this approach.
    
    Parameters
    ----------
    array : np.ndarray
        2D binary array to analyze, should be contiguous float32 for numba compatibility
    sizes : np.ndarray
        1D array of box sizes (in pixels) to test
    offsets, offset_counts : np.ndarray
        Grid offsets and the number used per size, from `grid_offsets`.
    sparsity_threshold : float, default 0.025
        Sparsity threshold below which to use coordinate-based processing.
        Arrays with sparsity (non_zero_pixels / total_pixels) above this threshold
        will fall back to numba_d0_optimized
    use_min_count : bool, default False
        If True, return minimum count across all offsets for each size.
        If False, return average count across all offsets for each size.
        
    Returns
    -------
    np.ndarray
        1D array of box counts for each size. If use_min_count=True, contains
        minimum counts; if False, contains average counts (may be fractional).
        Results are identical to other D0 functions but computed more efficiently
        for very sparse arrays.
        
    Notes
    -----
    This function implements a three-tier optimization strategy:
    1. Calculates array sparsity (fraction of non-zero pixels)
    2. If sparsity > threshold, falls back to numba_d0_optimized
    3. If sparsity ≤ threshold, uses coordinate-based processing
    
    The sparse algorithm works by:
    1. Extracting coordinates of all non-zero pixels once
    2. For each box size and offset, using count_sparse_boxes() to efficiently
       count boxes containing structure
    3. Combining results across offsets (minimum or average)
    
    Performance characteristics:
    - Most beneficial for arrays with sparsity < 1% (very sparse)
    - Provides diminishing returns as sparsity increases
    - May be slower than bounding box optimization for dense arrays
    - Memory usage scales with number of non-zero pixels
    
    The function handles edge cases including completely empty arrays and
    ensures identical results to other D0 implementations.
    
    See Also
    --------
    numba_d0_optimized : Bounding box optimization (fallback)
    get_sparse_coordinates : Extracts non-zero pixel coordinates
    count_sparse_boxes : Counts boxes using coordinate representation
    """
    results = np.empty(len(sizes), dtype=np.float64)
    H, W = array.shape
    total_pixels = H * W
    non_zero_count = 0
    
    # Count non-zero pixels to determine sparsity
    for i in range(H):
        for j in range(W):
            if array[i, j] > 0:
                non_zero_count += 1
    
    # Fall back to bounding box method if array is too dense
    sparsity = non_zero_count / total_pixels
    if sparsity > sparsity_threshold:
        return numba_d0_optimized(array, sizes, offsets, offset_counts, use_min_count)
    
    # Extract sparse coordinates once for all sizes
    coords = get_sparse_coordinates(array)
    
    if len(coords) == 0:
        results.fill(0)
        return results
    
    for idx in prange(len(sizes)):
        size = sizes[idx]
        
        total_offsets = offset_counts[idx]
        
        if use_min_count:
            # Find minimum count across offsets
            min_count = np.inf
            for offset_idx in range(total_offsets):
                x_off = offsets[idx, offset_idx, 0]
                y_off = offsets[idx, offset_idx, 1]
                
                count = count_sparse_boxes(coords, size, x_off, y_off, H, W)
                
                if count < min_count:
                    min_count = count
            
            results[idx] = min_count if min_count != np.inf else 0
        else:
            # Average count across offsets
            count_sum = 0
            for offset_idx in range(total_offsets):
                x_off = offsets[idx, offset_idx, 0]
                y_off = offsets[idx, offset_idx, 1]
                
                count = count_sparse_boxes(coords, size, x_off, y_off, H, W)
                count_sum += count
            
            results[idx] = count_sum / total_offsets if total_offsets > 0 else 0
    
    return results


@njit(nogil=True, cache=True)
def get_sparse_coordinates(array):
    """
    Extract coordinates of all non-zero pixels from a 2D array.
    
    This function is used by the sparse optimization algorithm to preprocess
    very sparse arrays by collecting the coordinates of all non-zero pixels.
    This allows the sparse box counting algorithm to work with a compact
    representation rather than scanning the entire array.
    
    Parameters
    ----------
    array : np.ndarray
        2D array to analyze (typically binary, but works with any numeric array)
        
    Returns
    -------
    list
        List of (row, col) tuples representing the coordinates of all non-zero pixels.
        Empty list if no non-zero pixels are found.
        
    Notes
    -----
    This function is compiled with numba for performance. It performs a full
    scan of the array, so it's only beneficial when the resulting coordinate
    list is significantly smaller than the original array (i.e., for very
    sparse arrays).
    
    The coordinate list is used by count_sparse_boxes() to efficiently count
    boxes containing structure without having to check every box in the grid.
    
    See Also
    --------
    count_sparse_boxes : Function that uses these coordinates for box counting
    numba_d0_sparse : Main sparse optimization function
    """
    H, W = array.shape
    coords = []
    
    for i in range(H):
        for j in range(W):
            if array[i, j] > 0:
                coords.append((i, j))
    
    return coords


@njit(nogil=True, cache=True)
def count_sparse_boxes(coords, size, x_off, y_off, H, W):
    """
    Count boxes containing non-zero pixels using sparse coordinate representation.
    
    This function efficiently counts boxes that contain at least one non-zero pixel
    by working with a precomputed list of non-zero pixel coordinates rather than
    scanning the entire array. It's used by the sparse optimization algorithm for
    very sparse arrays.
    
    Parameters
    ----------
    coords : list
        List of (row, col) tuples representing coordinates of non-zero pixels
    size : int
        Size of the boxes (both width and height)
    x_off : int
        X-offset for the box grid starting position
    y_off : int
        Y-offset for the box grid starting position
    H : int
        Height of the original array
    W : int
        Width of the original array
        
    Returns
    -------
    int
        Number of boxes of the given size that contain at least one non-zero pixel
        
    Notes
    -----
    The algorithm works by:
    1. Creating a boolean grid to track which boxes contain structure
    2. For each non-zero pixel coordinate, determining which box it belongs to
    3. Marking that box as containing structure in the boolean grid
    4. Counting the number of marked boxes
    
    This approach is much more efficient than the standard algorithm when the
    array is very sparse, as it only processes pixels that actually contain
    structure rather than scanning every possible box.
    
    The function handles edge cases by only counting boxes that are fully within
    the array bounds and correctly accounts for the grid offset when mapping
    pixel coordinates to box grid coordinates.
    
    See Also
    --------
    get_sparse_coordinates : Function that generates the coordinate list
    numba_d0_sparse : Main sparse optimization function that uses this
    """
    if len(coords) == 0:
        return 0
    
    # Create boolean grid to track unique boxes containing structure
    max_boxes_x = (H // size) + 1
    max_boxes_y = (W // size) + 1
    box_grid = np.zeros((max_boxes_x, max_boxes_y), dtype=np.bool_)
    
    for coord in coords:
        x, y = coord
        # Calculate which box this coordinate belongs to
        box_x = ((x - x_off) // size) * size + x_off
        box_y = ((y - y_off) // size) * size + y_off
        
        # Only count if box is within bounds
        if (box_x >= 0 and box_y >= 0 and 
            box_x + size <= H and box_y + size <= W):
            # Account for offset in grid coordinate calculation
            grid_x = (box_x - x_off) // size
            grid_y = (box_y - y_off) // size
            if grid_x < max_boxes_x and grid_y < max_boxes_y:
                box_grid[grid_x, grid_y] = True
    
    return np.sum(box_grid)


@njit(nogil=True, cache=True)
def _compute_integral_image(array):
    """
    Compute summed-area table (integral image) for fast gliding box sums.

    The returned array has shape (H+1, W+1) where each entry contains the sum of
    all pixels above and to the left of the corresponding position in the input
    array. Using the extra row/column allows O(1) retrieval of any rectangular
    sum, which is critical for lacunarity calculations that require the mass of
    every gliding box position.
    """
    H, W = array.shape
    integral = np.zeros((H + 1, W + 1), dtype=np.float64)

    for i in range(1, H + 1):
        row_sum = 0.0
        for j in range(1, W + 1):
            row_sum += array[i - 1, j - 1]
            integral[i, j] = integral[i - 1, j] + row_sum

    return integral


@njit(nogil=True, cache=True)
def _sum_from_integral(integral, top, left, size):
    """
    Retrieve sum of a size x size block using the integral image.
    """
    bottom = top + size
    right = left + size
    return (
        integral[bottom, right]
        - integral[top, right]
        - integral[bottom, left]
        + integral[top, left]
    )


@njit(nogil=True, parallel=True, cache=True)
def numba_d2_grid(array, sizes, offsets, offset_counts):
    """
    Correlation sum Σ p_i² over non-overlapping grids, averaged over the grid
    offsets given (see `grid_offsets`). Only complete boxes are used, and
    p_i is a box's mass divided by the mass of that grid's complete boxes, so
    the p_i of each grid sum to 1.
    """
    H, W = array.shape
    n_sizes = len(sizes)
    results = np.zeros(n_sizes, dtype=np.float64)
    window_counts = np.zeros(n_sizes, dtype=np.int64)
    total_mass = array.sum()
    if total_mass <= 0.0:
        return results, window_counts
    integral = _compute_integral_image(array)
    min_row, min_col, max_row, max_col = get_bounding_box(array)

    for idx in prange(n_sizes):
        size = sizes[idx]
        n_off = offset_counts[idx]
        if size <= 0 or size > H or size > W or n_off <= 0:
            continue
        corr_sum = 0.0
        boxes = 0
        valid = 0
        for k in range(n_off):
            x_off = offsets[idx, k, 0]
            y_off = offsets[idx, k, 1]
            max_x = x_off + ((H - x_off) // size) * size
            max_y = y_off + ((W - y_off) // size) * size
            covered = 0.0
            sum_sq = 0.0
            for x in range(x_off, max_x, size):
                for y in range(y_off, max_y, size):
                    if box_intersects_bounds(x, y, size, min_row, min_col, max_row, max_col):
                        mass = _sum_from_integral(integral, x, y, size)
                        covered += mass
                        sum_sq += mass * mass
            if covered > 0.0:
                corr_sum += sum_sq / (covered * covered)
                boxes += ((max_x - x_off) // size) * ((max_y - y_off) // size)
                valid += 1
        if valid > 0:
            results[idx] = corr_sum / valid
            window_counts[idx] = int(np.round(boxes / valid))
    return results, window_counts


@njit(nogil=True, parallel=True, cache=True)
def numba_d2_gliding(array, sizes):
    """
    Correlation sum over every box position: Σ p_i² over all windows divided
    by size². With a zero border of the largest size around the mass (see
    `correlation_sums`) this is exactly the mean of the fixed-grid sum
    over all size² grids. p_i is a window's mass over the total mass; windows
    that miss the mass's bounding box are skipped.
    """
    H, W = array.shape
    n_sizes = len(sizes)
    results = np.zeros(n_sizes, dtype=np.float64)
    window_counts = np.zeros(n_sizes, dtype=np.int64)
    total_mass = array.sum()
    if total_mass <= 0.0:
        return results, window_counts
    integral = _compute_integral_image(array)
    min_row, min_col, max_row, max_col = get_bounding_box(array)

    for idx in prange(n_sizes):
        size = sizes[idx]
        if size <= 0 or size > H or size > W:
            continue
        window_counts[idx] = (H - size + 1) * (W - size + 1)
        corr_sum = 0.0
        for i in range(max(0, min_row - size + 1), min(H - size, max_row - 1) + 1):
            for j in range(max(0, min_col - size + 1), min(W - size, max_col - 1) + 1):
                p = _sum_from_integral(integral, i, j, size) / total_mass
                corr_sum += p * p
        results[idx] = corr_sum / (size * size)
    return results, window_counts


@njit(nogil=True, parallel=True, cache=True)
def numba_lacunarity_gliding(array, sizes):
    """
    Compute gliding-box lacunarity following Allain & Cloitre (1991).

    Parameters
    ----------
    array : np.ndarray
        2D binary (or positive-valued) array to analyse.
    sizes : np.ndarray
        1D array of integer box sizes to evaluate. Sizes greater than the image
        extent are ignored (returning NaN lacunarity).

    Returns
    -------
    tuple of np.ndarray
        (lacunarity, mean_mass, variance, window_counts) each of length len(sizes).
        Lacunarity values follow Λ(r) = E[M^2] / E[M]^2 where M is the mass
        within a gliding box. Variance is the population variance of the mass
        across gliding positions (dividing by the number of positions, as in
        the lacunarity formula itself, not by n - 1). Window counts record the number of gliding positions
        contributing at each scale.
    """
    H, W = array.shape
    integral = _compute_integral_image(array)
    n_sizes = len(sizes)
    lacunarity = np.empty(n_sizes, dtype=np.float64)
    mean_mass = np.empty(n_sizes, dtype=np.float64)
    variance = np.empty(n_sizes, dtype=np.float64)
    window_counts = np.zeros(n_sizes, dtype=np.int64)

    for idx in prange(n_sizes):
        size = sizes[idx]
        if size <= 0 or size > H or size > W:
            lacunarity[idx] = np.nan
            mean_mass[idx] = 0.0
            variance[idx] = 0.0
            window_counts[idx] = 0
            continue

        max_row = H - size + 1
        max_col = W - size + 1
        total_windows = max_row * max_col
        window_counts[idx] = total_windows

        sum_mass = 0.0
        sum_mass_sq = 0.0

        for i in range(max_row):
            top = i
            for j in range(max_col):
                left = j
                mass = _sum_from_integral(integral, top, left, size)
                sum_mass += mass
                sum_mass_sq += mass * mass

        if total_windows == 0 or sum_mass <= 0.0:
            lacunarity[idx] = np.nan
            mean_mass[idx] = 0.0
            variance[idx] = 0.0
            continue

        mean_val = sum_mass / total_windows
        second_moment = sum_mass_sq / total_windows
        var_val = second_moment - mean_val * mean_val
        if var_val < 0.0:
            var_val = 0.0

        mean_mass[idx] = mean_val
        variance[idx] = var_val
        lacunarity[idx] = second_moment / (mean_val * mean_val)

    return lacunarity, mean_mass, variance, window_counts


@njit(nogil=True, parallel=True, cache=True)
def numba_lacunarity_boxcount(array, sizes, offsets, offset_counts, conditional=False):
    """
    Compute box-count (non-gliding) lacunarity following Plotnick et al. (1996).

    For each box size, this routine evaluates non-overlapping grids defined by
    the provided offsets and computes lacunarity according to:

        Λ_box(r) = N(r) * Σ n_i^2 / (Σ n_i)^2

    where N(r) is the number of boxes in the partition and n_i the mass per
    box. Only complete boxes inside the image are used. When
    `conditional=True`, only occupied boxes (n_i > 0) contribute, producing
    the conditional version described by Plotnick et al. When
    `conditional=False`, all boxes are included (unconditional lacunarity),
    capturing both mass and void statistics. The value reported for each size
    is the mean of the per-grid estimates.

    Parameters
    ----------
    array : np.ndarray
        2D binary (or non-negative, e.g. grayscale) array to analyse.
    sizes : np.ndarray
        1D array of integer box sizes to evaluate.
    offsets : np.ndarray
        Grid offsets of shape (len(sizes), max_count, 2), from `grid_offsets`.
    offset_counts : np.ndarray
        Number of valid offsets for each size (rows of `offsets` beyond this
        are ignored).
    conditional : bool, default False
        If True, compute conditional lacunarity (occupied boxes only).
        Otherwise include empty boxes (unconditional lacunarity).

    Returns
    -------
    tuple of np.ndarray
        (lacunarity, mean_mass, variance, window_counts) where each array has
        length len(sizes). Mean and population variance (dividing by the
        number of boxes) correspond to the set of boxes used (occupied-only
        when conditional=True, otherwise all boxes), averaged over grids.
        window_counts reports the average number of boxes per grid.
    """
    H, W = array.shape
    integral = _compute_integral_image(array)
    min_row, min_col, max_row, max_col = get_bounding_box(array)
    n_sizes = len(sizes)

    lacunarity = np.empty(n_sizes, dtype=np.float64)
    mean_mass = np.empty(n_sizes, dtype=np.float64)
    variance = np.empty(n_sizes, dtype=np.float64)
    window_counts = np.zeros(n_sizes, dtype=np.int64)

    for idx in prange(n_sizes):
        size = sizes[idx]
        total_offsets = offset_counts[idx]
        if size <= 0 or size > H or size > W or total_offsets <= 0:
            lacunarity[idx] = np.nan
            mean_mass[idx] = 0.0
            variance[idx] = 0.0
            window_counts[idx] = 0
            continue

        sum_lac = 0.0
        sum_mean = 0.0
        sum_var = 0.0
        sum_windows = 0.0
        valid_offsets = 0

        for offset_idx in range(total_offsets):
            x_off = offsets[idx, offset_idx, 0]
            y_off = offsets[idx, offset_idx, 1]

            max_x = x_off + ((H - x_off) // size) * size
            max_y = y_off + ((W - y_off) // size) * size

            if max_x <= x_off or max_y <= y_off:
                continue

            occ = 0
            total_boxes = 0
            sum_mass = 0.0
            sum_mass_sq = 0.0

            for x in range(x_off, max_x, size):
                for y in range(y_off, max_y, size):
                    total_boxes += 1
                    mass = 0.0
                    if box_intersects_bounds(x, y, size, min_row, min_col, max_row, max_col):
                        mass = _sum_from_integral(integral, x, y, size)

                    if conditional:
                        if mass > 0.0:
                            occ += 1
                            sum_mass += mass
                            sum_mass_sq += mass * mass
                    else:
                        if mass > 0.0:
                            occ += 1
                        sum_mass += mass
                        sum_mass_sq += mass * mass

            boxes_used = occ if conditional else total_boxes

            if boxes_used == 0 or sum_mass <= 0.0:
                continue

            inv_boxes = 1.0 / boxes_used
            mean_val = sum_mass * inv_boxes
            second_moment = sum_mass_sq * inv_boxes
            var_val = second_moment - mean_val * mean_val
            if var_val < 0.0:
                var_val = 0.0
            lac_val = (boxes_used * sum_mass_sq) / (sum_mass * sum_mass)

            valid_offsets += 1
            sum_lac += lac_val
            sum_mean += mean_val
            sum_var += var_val
            sum_windows += boxes_used

        if valid_offsets == 0:
            lacunarity[idx] = np.nan
            mean_mass[idx] = 0.0
            variance[idx] = 0.0
            window_counts[idx] = 0
            continue

        inv = 1.0 / valid_offsets
        lacunarity[idx] = sum_lac * inv
        mean_mass[idx] = sum_mean * inv
        variance[idx] = sum_var * inv
        window_counts[idx] = int(np.round(sum_windows * inv))

    return lacunarity, mean_mass, variance, window_counts

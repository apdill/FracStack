"""Choosing the scaling range: local slopes, plateau detection, occupancy filter, dynamic_boxcount."""
import numpy as np
from tqdm.auto import tqdm
from .image_processing import pad_image_for_boxcounting
from .grids import default_max_size, get_sizes
from .fitting import compute_dimension
from .boxcount import boxcount


def get_pairwise_slopes(sizes, measures, return_second_order=False):
    """
    Calculate pairwise slopes between consecutive points in log-log scaling data.
    
    This function computes the local slopes between consecutive points in log-log
    scaling data, which is essential for analyzing the local scaling behavior
    of fractal systems. It can also compute second-order derivatives to detect
    changes in scaling behavior.
    
    Parameters
    ----------
    sizes : array-like
        Array of box sizes (scale parameters) in ascending order
    measures : array-like
        Array of corresponding measures (box counts, entropies, etc.)
    return_second_order : bool, default False
        Whether to also compute second-order slope derivatives
        
    Returns
    -------
    np.ndarray or tuple
        If return_second_order=False:
            slopes : np.ndarray - Pairwise slopes between consecutive log-transformed points
        If return_second_order=True:
            (slopes, second_order_slopes) : tuple - Both first and second-order slopes
            
    Notes
    -----
    Mathematical Details:
    
    The function computes slopes as:
    slopes[i] = (log(measures[i+1]) - log(measures[i])) / (log(sizes[i+1]) - log(sizes[i]))
    
    For second-order derivatives:
    second_order_slopes[i] = (slopes[i+1] - slopes[i]) / (log(sizes[i+2]) - log(sizes[i]))
    
    These calculations are fundamental for:
    - Detecting regions of consistent scaling behavior
    - Identifying transitions between different scaling regimes
    - Plateau detection algorithms
    - Quality assessment of fractal dimension estimates
    
    Array Dimensions:
    - Input arrays: length n
    - First-order slopes: length n-1
    - Second-order slopes: length n-2
    
    Applications:
    - Fractal dimension analysis
    - Scaling behavior characterization
    - Plateau detection
    - Quality control in box counting
    - Identification of scaling transitions
    
    Examples
    --------
    >>> import numpy as np
    >>> # Create synthetic scaling data
    >>> sizes = np.array([1, 2, 4, 8, 16, 32])
    >>> measures = sizes**(-1.5)  # Perfect scaling with D=1.5
    >>> 
    >>> # Calculate pairwise slopes
    >>> slopes = get_pairwise_slopes(sizes, measures)
    >>> print(f"Slopes: {slopes}")  # Should be approximately -1.5
    >>> 
    >>> # Include second-order analysis
    >>> slopes, second_order = get_pairwise_slopes(sizes, measures, return_second_order=True)
    >>> print(f"Second-order slopes: {second_order}")  # Should be near zero for perfect scaling
    >>> 
    >>> # Analyze real box counting data
    >>> from fracstack.boxcount import boxcount
    >>> binary_img = np.random.choice([0, 1], size=(256, 256), p=[0.8, 0.2])
    >>> sizes, counts = boxcount(binary_img, mode='D0')
    >>> slopes = get_pairwise_slopes(sizes, counts)
    >>> median_slope = np.median(slopes)
    >>> print(f"Median slope: {median_slope:.3f}, Implied D0: {-median_slope:.3f}")
    
    See Also
    --------
    detect_scaling_plateau : Uses pairwise slopes for plateau detection
    detect_plateau_pairwise : Uses slope differences for plateau detection
    plot_pairwise_slopes : Visualization of pairwise slopes 
    """
    log_eps = np.log(sizes)
    log_N   = np.log(measures)
    slopes = np.diff(log_N) / np.diff(log_eps)
    if return_second_order:
        second_order_slopes = np.diff(slopes) / np.diff(log_eps[1:])
        return slopes, second_order_slopes
    return slopes


def detect_scaling_plateau(sizes,
                           measures,
                           window: int = 4,
                           tol: float = 0.01,
                           min_pts: int = 8):
    """
    Detect scaling plateau by finding the longest region where slopes are stable around the median.
    
    This function identifies regions in log-log scaling data where the local slopes are
    consistent with the overall median slope, indicating good fractal scaling behavior.
    It uses relative tolerance to ensure fairness across different fractal dimensions.
    
    Parameters
    ----------
    sizes : array-like
        Array of box sizes (scale parameters) in ascending order
    measures : array-like
        Array of corresponding measures (box counts, entropies, etc.) 
    window : int, default 4
        Minimum window size for local slope calculation (currently unused)
    tol : float, default 0.01
        Relative tolerance for slope stability as fraction of median slope magnitude.
        For example, 0.01 means slopes must be within 1% of the median slope
    min_pts : int, default 8
        Minimum number of data points required for a valid plateau
        
    Returns
    -------
    tuple
        (start_index, stop_index) defining the plateau region in the input arrays,
        or (None, None) if no suitable plateau is found
        
    Notes
    -----
    The algorithm works by:
    1. Computing two-point slopes between consecutive log-transformed data points
    2. Finding the median slope as a reference
    3. Identifying slopes that are within the relative tolerance of the median
    4. Finding the longest contiguous run of stable slopes
    5. Converting slope indices back to data point indices
    
    The relative tolerance approach ensures that the same percentage deviation is
    allowed regardless of whether the fractal dimension is close to 1 or 2.
    """
    if len(sizes) < window + 2:
        return None, None

    slopes = get_pairwise_slopes(sizes, measures)

    # Apply stability criterion using relative tolerance
    med = np.median(slopes)
    if np.abs(med) < 1e-10:  # Handle near-zero median slope
        stable = np.abs(slopes - med) < tol
    else:
        # Use relative tolerance: |slope_i - median| < tol * |median|
        stable = np.abs(slopes - med) < tol * np.abs(med)

    # Find the longest contiguous run of stable slopes
    best_len = 0
    best_i = None
    cur_len = 0
    cur_start = 0
    
    for i, ok in enumerate(stable):
        if ok:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len and cur_len + 1 >= min_pts:
                best_len = cur_len
                best_i = cur_start
        else:
            cur_len = 0

    if best_i is None:
        return None, None

    # Convert slope indices to data point indices
    # Need +1 because slopes connect consecutive points
    return best_i, best_i + best_len + 1


def detect_plateau_pairwise(sizes,
                            measures,
                            window: int = 4,
                            d_tol: float = 0.01,
                            min_pts: int = 8):
    """
    Detect scaling plateau using pairwise slope differences to identify staircasing artifacts.
    
    This method examines the smoothness of the log-log curve by looking at differences
    between consecutive slopes. It's particularly effective at detecting staircasing
    artifacts where slopes change abruptly between relatively flat regions, which
    can indicate non-fractal or composite scaling behavior.
    
    Parameters
    ----------
    sizes : array-like
        Array of box sizes (scale parameters) in ascending order
    measures : array-like
        Array of corresponding measures (box counts, entropies, etc.)
    window : int, default 4
        Minimum window size for local slope calculation (currently unused)
    d_tol : float, default 0.01
        Relative tolerance for pairwise slope differences as fraction of median slope magnitude.
        For example, 0.01 means consecutive slopes must differ by less than 1% of the median slope
    min_pts : int, default 8
        Minimum number of data points required for a valid plateau
        
    Returns
    -------
    tuple
        (start_index, stop_index) defining the plateau region in the input arrays,
        or (None, None) if no suitable plateau is found
        
    Notes
    -----
    The algorithm works by:
    1. Computing two-point slopes between consecutive log-transformed data points
    2. Calculating absolute differences between consecutive slopes
    3. Using the median slope magnitude to set a relative tolerance threshold
    4. Finding the longest contiguous run where slope differences are below threshold
    5. Converting slope difference indices back to data point indices
    
    This approach is complementary to the median-based method and can catch different
    types of scaling problems, particularly those involving abrupt transitions between
    different scaling regimes.
    """
    if len(sizes) < window + 2:
        return None, None

    slopes = get_pairwise_slopes(sizes, measures)
    
    if len(slopes) < 2:
        return None, None
    
    # Calculate absolute differences between consecutive slopes
    slope_diffs = np.abs(np.diff(slopes))
    
    # Apply stability criterion using relative tolerance
    med_slope = np.median(slopes)
    if np.abs(med_slope) < 1e-10:  # Handle near-zero median slope
        stable = slope_diffs < d_tol
    else:
        # Use relative tolerance: |slope_diff| < d_tol * |median_slope|
        stable = slope_diffs < d_tol * np.abs(med_slope)
    
    # Find the longest contiguous run of stable slope differences
    best_len = 0
    best_i = None
    cur_len = 0
    cur_start = 0
    
    for i, ok in enumerate(stable):
        if ok:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            # Check if this run is long enough and better than previous best
            # cur_len + 2 because slope differences correspond to cur_len + 2 data points
            if cur_len > best_len and cur_len + 2 >= min_pts:
                best_len = cur_len
                best_i = cur_start
        else:
            cur_len = 0

    if best_i is None:
        return None, None

    # Convert from slope difference indices to data point indices
    start_idx = best_i
    stop_idx = best_i + best_len + 2  # +2 because slope differences span 2 more points
    
    return start_idx, stop_idx


def detect_plateau_hybrid(sizes,
                          measures,
                          window: int = 4,
                          median_tol: float = 0.01,
                          pairwise_tol: float = 0.01,
                          min_pts: int = 8,
                          method: str = 'pairwise_first'):
    """
    Combine median-based and pairwise plateau detection methods for robust scaling region identification.
    
    This function provides multiple strategies for combining the two plateau detection approaches,
    allowing for more robust identification of scaling regions by leveraging the strengths of
    both methods. The median-based method is good for overall stability, while the pairwise
    method is better at detecting staircasing artifacts.
    
    Parameters
    ----------
    sizes : array-like
        Array of box sizes (scale parameters) in ascending order
    measures : array-like
        Array of corresponding measures (box counts, entropies, etc.)
    window : int, default 4
        Minimum window size for local slope calculation
    median_tol : float, default 0.01
        Relative tolerance for median-based plateau detection as fraction of median slope magnitude
    pairwise_tol : float, default 0.01
        Relative tolerance for pairwise slope difference detection as fraction of median slope magnitude
    min_pts : int, default 8
        Minimum number of data points required for a valid plateau
    method : str, default 'pairwise_first'
        Strategy for combining the two methods:
        - 'pairwise_first': Try pairwise method first, fallback to median if it fails
        - 'median_first': Try median method first, fallback to pairwise if it fails
        - 'intersection': Use intersection of both methods (most conservative)
        - 'longest': Use whichever method gives the longer plateau
            
    Returns
    -------
    tuple
        (start_index, stop_index, method_used) where method_used indicates which
        detection method was ultimately used ('median', 'pairwise', or 'intersection'),
        or (None, None, None) if no plateau found
        
    Notes
    -----
    The different combination strategies serve different purposes:
    - 'pairwise_first' and 'median_first' provide fallback behavior
    - 'intersection' is most conservative, requiring both methods to agree
    - 'longest' maximizes the scaling range while maintaining quality
    
    Both methods use relative tolerance to ensure fairness across different fractal dimensions.
    """
    if len(sizes) < window + 2:
        return None, None, None

    # Try both plateau detection methods
    pairwise_result = detect_plateau_pairwise(sizes, measures, window, pairwise_tol, min_pts)
    median_result = detect_scaling_plateau(sizes, measures, window, median_tol, min_pts)
    
    if method == 'pairwise_first':
        if pairwise_result[0] is not None:
            return pairwise_result[0], pairwise_result[1], 'pairwise'
        elif median_result[0] is not None:
            return median_result[0], median_result[1], 'median'
        else:
            return None, None, None
            
    elif method == 'median_first':
        if median_result[0] is not None:
            return median_result[0], median_result[1], 'median'
        elif pairwise_result[0] is not None:
            return pairwise_result[0], pairwise_result[1], 'pairwise'
        else:
            return None, None, None
            
    elif method == 'longest':
        pairwise_len = 0 if pairwise_result[0] is None else pairwise_result[1] - pairwise_result[0]
        median_len = 0 if median_result[0] is None else median_result[1] - median_result[0]
        
        if pairwise_len >= median_len and pairwise_result[0] is not None:
            return pairwise_result[0], pairwise_result[1], 'pairwise'
        elif median_result[0] is not None:
            return median_result[0], median_result[1], 'median'
        else:
            return None, None, None
            
    elif method == 'intersection':
        # Use intersection of both methods if they both succeed
        if pairwise_result[0] is not None and median_result[0] is not None:
            # Find overlapping region
            start = max(pairwise_result[0], median_result[0])
            stop = min(pairwise_result[1], median_result[1])
            
            if stop - start >= min_pts:
                return start, stop, 'intersection'
            else:
                # If intersection is too small, use the longer of the two
                pairwise_len = pairwise_result[1] - pairwise_result[0]
                median_len = median_result[1] - median_result[0]
                
                if pairwise_len >= median_len:
                    return pairwise_result[0], pairwise_result[1], 'pairwise'
                else:
                    return median_result[0], median_result[1], 'median'
        elif pairwise_result[0] is not None:
            return pairwise_result[0], pairwise_result[1], 'pairwise'
        elif median_result[0] is not None:
            return median_result[0], median_result[1], 'median'
        else:
            return None, None, None
    
    else:
        raise ValueError(f"Unknown method: {method}. Use 'pairwise_first', 'median_first', 'intersection', or 'longest'")


def filter_by_occupancy(array, sizes, counts,
                        occ_low=0.05, occ_high=0.95):
    """
    Filter out box sizes with extreme occupancy rates that don't provide useful fractal information.
    
    Occupancy is defined as the fraction of boxes in the grid that contain at least one
    non-zero pixel. Very low occupancy (sparse sampling) can lead to noisy dimension estimates,
    while very high occupancy (over-sampling) indicates that the box size is too small to
    capture meaningful scaling behavior. This function removes both extremes to improve
    the quality of fractal dimension estimates.
    
    Parameters
    ----------
    array : np.ndarray
        2D binary image array used for box counting
    sizes : np.ndarray
        1D array of box sizes (in pixels) 
    counts : np.ndarray
        1D array of box counts N(ε) corresponding to each size
    occ_low : float, default 0.05
        Lower occupancy threshold. Scales with occupancy ≤ occ_low are removed
    occ_high : float, default 0.95
        Upper occupancy threshold. Scales with occupancy ≥ occ_high are removed
        
    Returns
    -------
    tuple
        (filtered_sizes, filtered_counts) - Arrays containing only the sizes and counts
        for scales with occupancy in the acceptable range (occ_low, occ_high)
        
    Notes
    -----
    Occupancy is calculated as:
        occupancy = N(ε) / (total_boxes_in_grid)
    where total_boxes_in_grid = floor(H/ε) * floor(W/ε)
    
    Typical filtering removes:
    - Under-sampled scales (occupancy < 5%): Too few boxes contain structure
    - Over-sampled scales (occupancy > 95%): Almost all boxes contain structure
    
    The floor division matches the behavior of the numba box counting kernels.
    """
    H, W = array.shape
    
    # Calculate total number of boxes in grid for each scale
    # Use integer division to match numba kernel behavior
    grid_boxes = (np.floor_divide(H, sizes) * np.floor_divide(W, sizes))
    
    # Calculate occupancy (fraction of boxes that contain fractal structure)
    occupancy = counts / grid_boxes
    
    # Keep only scales with occupancy in useful range
    mask = (occupancy > occ_low) & (occupancy < occ_high)
    
    return sizes[mask], counts[mask]


def dynamic_boxcount(array,
                     mode='D0',
                     global_min_size=2,
                     global_max_size=None,
                     min_decade_span=1.0,
                     min_points=10,
                     num_sizes=100,
                     num_offsets=50,
                     show_progress=False,
                     stretch=False,
                     min_R2=0.9985,
                     pad_factor=None,
                     use_plateau_detection=False,
                     plateau_window=4,
                     plateau_tol=0.01,
                     plateau_method='pairwise_first',
                     pairwise_tol=0.01,
                     use_occupancy_filter=False,
                     occ_low=0.05,
                     occ_high=0.95,
                     verbose=False,
                     use_min_count=True,
                     seed=None, offset_sampling='random',
                     use_bootstrap_ci=False,
                     bootstrap_method='residual',
                     n_bootstrap=1000,
                     bootstrap_seed=None,
                     alpha=0.05,
                     use_weighted_fit=False,
                     mass='binary'):
    """
    Advanced box counting analysis with automatic optimal scaling range detection.

    This function addresses a critical challenge in fractal analysis: determining the
    optimal range of box sizes for dimension calculation. Rather than using the entire
    available range, it intelligently searches for the size range that exhibits the
    strongest linear scaling relationship, providing more reliable and accurate fractal
    dimension estimates.

    The function offers multiple strategies for range selection, including automatic
    plateau detection, occupancy filtering, and optimization for either highest R² or
    largest scaling range meeting quality criteria.

    Parameters
    ----------
    array : np.ndarray
        2D binary array to analyze. Will be padded and converted to contiguous float32.
    mode : str, default 'D0'
        Type of dimension to compute:
        - 'D0': Capacity dimension (box counts)
        - 'D1': Information dimension (entropy values)
        - 'D2': Correlation dimension (correlation sums, see `correlation_sums`)
    global_min_size : int, default 2
        Absolute minimum box size to consider in the analysis
    global_max_size : int, optional
        Absolute maximum box size to consider. Defaults to a fifth of the
        shorter side of the unpadded array (`default_max_size`).
    min_decade_span : float, default 1.0
        Minimum span in orders of magnitude (log10 units) for a valid scaling range.
        1.0 means the range must span at least one decade (10x size ratio).
    min_points : int, default 10
        Minimum number of data points required for reliable dimension fitting
    num_sizes : int, default 100
        Number of box sizes to sample across the global range for dense sampling
    num_offsets : int, default 50
        Number of grid offset positions to test for each box size
    show_progress : bool, default False
        Show a progress bar for the range search.
    stretch : bool, default False
        Optimization strategy:
        - False: Find range with highest R² (quality optimization)
        - True: Find largest range meeting min_R2 threshold (range optimization)
    min_R2 : float, default 0.9985
        Minimum R² threshold for stretch mode. Only ranges with R² ≥ min_R2
        are considered when stretch=True.
    pad_factor : float, optional
        Pad the image with zeros to pad_factor * max box size before counting.
        Off by default: the zero border that every measure adds already keeps
        edge boxes complete, so padding only moves where the grids fall
        relative to the pattern (which shifts minimum-count D0 slightly).
    use_plateau_detection : bool, default False
        Whether to use automatic plateau detection to find optimal range.
        If successful, bypasses the sliding window search for efficiency.
    plateau_window : int, default 4
        Minimum window size for plateau detection algorithms
    plateau_tol : float, default 0.01
        Relative tolerance for plateau detection as fraction of median slope magnitude
    plateau_method : str, default 'pairwise_first'
        Plateau detection strategy:
        - 'pairwise_first': Try pairwise method first, fallback to median
        - 'median_first': Try median method first, fallback to pairwise
        - 'intersection': Use intersection of both methods
        - 'longest': Use whichever method gives longer plateau
    pairwise_tol : float, default 0.01
        Relative tolerance for pairwise slope difference detection
    use_occupancy_filter : bool, default False
        Whether to filter out scales with extreme occupancy rates
    occ_low : float, default 0.05
        Lower occupancy threshold - scales with occupancy ≤ occ_low are removed
    occ_high : float, default 0.95
        Upper occupancy threshold - scales with occupancy ≥ occ_high are removed
    verbose : bool, default False
        Print progress, filtering and plateau-detection messages.
    use_min_count : bool, default True
        D0 only: minimum count over grids (True, the minimum cover) or the
        mean count (False).
    seed : int, optional
        Random seed for reproducible grid offset generation
    offset_sampling : {'random', 'even'}, default 'random'
        How grid offsets are placed (see `grid_offsets`); `seed` applies to 'random'.
    use_bootstrap_ci : bool, default False
        Whether to use bootstrap confidence intervals for dimension estimates
    bootstrap_method : str, default 'residual'
        Bootstrap method; only 'residual' is available
    n_bootstrap : int, default 1000
        Number of bootstrap resamples for confidence interval estimation
    bootstrap_seed : int, optional
        Random seed for bootstrap reproducibility
    alpha : float, default 0.05
        Significance level for confidence intervals (0.05 gives 95% CI)
    use_weighted_fit : bool, default False
        Weight the log-log fit by box count (see compute_dimension). Weighting
        favours the smallest boxes, where pixelation bends the curve, and pulls
        the selected range and D toward them. R² and min_R2 refer to the fit used.
    mass : {'binary', 'intensity'}, default 'binary'
        'binary': every non-zero pixel has unit mass; the image must be
        binary (zeros and one other value), otherwise a ValueError asks to
        threshold it or choose 'intensity'. 'intensity': pixel values are the
        mass (finite, non-negative, zero background).

    Returns
    -------
    dict
        Comprehensive analysis results containing:

        Core Results:
        - 'optimal_range' : tuple - (min_size, max_size) of best scaling range
        - 'D_value' : float - Fractal dimension in optimal range
        - 'R2' : float - R-squared value in optimal range
        - 'optimal_sizes' : np.ndarray - Box sizes used in optimal fit
        - 'optimal_measures' : np.ndarray - Measures used in optimal fit
        - 'decade_span' : float - Span of optimal range in log10 units

        Confidence Intervals (bootstrap for the selected range if
        use_bootstrap_ci=True, otherwise t-based):
        - 'confidence_interval' : tuple - (ci_low, ci_high)
        - 'ci_low' : float - Lower confidence bound
        - 'ci_high' : float - Upper confidence bound
        - 'ci_type' : str - bootstrap_method, or 't'

        Analysis Details:
        - 'all_results' : list - All tested ranges with their metrics
        - 'qualified_results' : list - Ranges meeting quality criteria
        - 'global_sizes' : np.ndarray - All sizes tested globally
        - 'global_measures' : np.ndarray - All measures from global box counting
        - 'num_candidates_tested' : int - Total number of ranges tested
        - 'num_qualified' : int - Number of ranges meeting criteria

        Metadata:
        - 'analysis_type' : str - Type of analysis performed
        - 'optimization_mode' : str - Optimization strategy used
        - 'min_R2_threshold' : float - R² threshold used (stretch mode)
        - 'threshold_met' : bool - Whether threshold was met
        - 'fallback_mode' : bool - Whether fallback was used

    Notes
    -----
    Algorithm Overview:

    1. **Global Box Counting**: Performs dense sampling across the full size range
    2. **Optional Filtering**: Applies occupancy filtering to remove saturated scales
    3. **Plateau Detection**: Optionally uses automatic plateau detection for efficiency
    4. **Sliding Window Search**: Systematically tests all possible size ranges
    5. **Optimization**: Selects optimal range based on chosen strategy

    Optimization Strategies:

    - **Quality Mode** (stretch=False): Finds range with highest R² value
    - **Range Mode** (stretch=True): Finds largest range with R² ≥ min_R2

    Advanced Features:

    - **Plateau Detection**: Automatically identifies stable scaling regions
    - **Occupancy Filtering**: Removes under-sampled and over-sampled scales
    - **Bootstrap Confidence Intervals**: Provides uncertainty estimates
    - **Edge Effect Mitigation**: Padding reduces boundary artifacts

    Performance Considerations:

    - Uses optimized numba functions for maximum speed
    - Plateau detection can significantly reduce computation time
    - Sliding window search scales as O(n²) with number of sizes
    - Bootstrap confidence intervals add computational overhead

    Examples
    --------
    >>> import numpy as np
    >>> # Create a fractal-like pattern
    >>> array = np.random.choice([0, 1], size=(512, 512), p=[0.7, 0.3])
    >>>
    >>> # Basic usage - find highest R² range
    >>> result = dynamic_boxcount(array, mode='D0', show_progress=True)
    >>> print(f"Optimal range: {result['optimal_range']}")
    >>> print(f"Dimension: {result['D_value']:.3f}, R²: {result['R2']:.4f}")
    >>>
    >>> # Advanced usage - find largest high-quality range
    >>> result = dynamic_boxcount(array, mode='D0', stretch=True, min_R2=0.999,
    ...                          use_plateau_detection=True, use_bootstrap_ci=True)
    >>> print(f"Range: {result['optimal_range']}, Span: {result['decade_span']:.2f} decades")
    >>> print(f"D0: {result['D_value']:.3f} ± {(result['ci_high']-result['ci_low'])/2:.3f}")

    See Also
    --------
    boxcount : Basic box counting interface
    compute_dimension : Dimension computation with statistical methods
    detect_scaling_plateau : Plateau detection algorithm
    filter_by_occupancy : Occupancy-based scale filtering
    """

    if global_max_size is None:
        global_max_size = default_max_size(np.shape(array))
    if pad_factor is not None and pad_factor > 1.0:
        array = pad_image_for_boxcounting(array, global_max_size, pad_factor=pad_factor)
    array = np.ascontiguousarray(array.astype(np.float32))
    ci_type = bootstrap_method if use_bootstrap_ci else 't'

    # Step 1: Global box counting with dense sampling using existing numba functions
    if verbose:
        print(f"Performing global box counting from {global_min_size} to {global_max_size}...")

    if mode not in ('D0', 'D1', 'D2'):
        raise ValueError("Invalid mode, use 'D0', 'D1' or 'D2'")
    if offset_sampling == 'random' and seed is None:
        seed = int(np.random.default_rng().integers(2**31))  # one draw, so occupancy counts below use the same grids
    count_kwargs = dict(num_offsets=num_offsets, use_min_count=use_min_count, seed=seed, offset_sampling=offset_sampling,
                        mass=mass)
    sizes = get_sizes(num_sizes, global_min_size, global_max_size)
    sizes_arr = np.array(sizes)
    counts = boxcount(array, mode=mode, sizes=sizes_arr, **count_kwargs)[1]

    # Convert to numpy arrays and filter positive values
    sizes = np.array(sizes)
    measures = np.array(counts)
    valid_mask = (sizes > 0) & (measures > 0)
    sizes = sizes[valid_mask]
    measures = measures[valid_mask]

    if len(sizes) < min_points:
        raise ValueError(f"Insufficient valid data points: {len(sizes)} < {min_points}")

    # Step 2: Occupancy filtering (if enabled)
    if use_occupancy_filter:
        if verbose:
            print(f"Applying occupancy filter (occ_low={occ_low}, occ_high={occ_high})...")

        # Save original data for fallback
        sizes_original = sizes.copy()
        measures_original = measures.copy()
        original_count = len(sizes)

        # Occupancy is based on box counts; for D1/D2 the measures are entropies/correlation sums
        if mode != 'D0':
            box_counts = np.array(boxcount(array, mode='D0', sizes=sizes_arr, **count_kwargs)[1])[valid_mask]

            if verbose:
                H, W = array.shape
                grid_boxes = (np.floor_divide(H, sizes) * np.floor_divide(W, sizes))
                occupancy = box_counts / grid_boxes

                print(f"  {mode} Mode: Using box counts for occupancy calculation")
                print(f"  Original scales: {len(sizes)} sizes from {sizes[0]:.1f} to {sizes[-1]:.1f}")
                print(f"  Occupancy range: {occupancy.min():.4f} to {occupancy.max():.4f}")

                # Show which scales are being filtered
                low_occ_mask = occupancy <= occ_low
                high_occ_mask = occupancy >= occ_high
                excluded_mask = low_occ_mask | high_occ_mask

                if np.any(excluded_mask):
                    excluded_sizes = sizes[excluded_mask]
                    excluded_occ = occupancy[excluded_mask]
                    print(f"  Excluding {np.sum(excluded_mask)} scales:")
                    for sz, occ, reason in zip(excluded_sizes, excluded_occ,
                                               ['low' if o <= occ_low else 'high' for o in excluded_occ]):
                        print(f"    Size {sz:6.1f}: occupancy {occ:.4f} ({reason})")
                else:
                    print(f"No scales excluded by occupancy filter")

            # Filter based on box counts, but apply mask to both sizes and entropy measures
            filtered_sizes, _ = filter_by_occupancy(array, sizes, box_counts, occ_low, occ_high)
            # Create mask to apply to entropy measures
            size_mask = np.isin(sizes, filtered_sizes)
            sizes = sizes[size_mask]
            measures = measures[size_mask]
        else:
            # For D0, measures are already box counts
            if verbose:
                # Show detailed occupancy calculations for D0 mode
                H, W = array.shape
                grid_boxes = (np.floor_divide(H, sizes) * np.floor_divide(W, sizes))
                occupancy = measures / grid_boxes

                print(f"  D0 Mode: Using box counts directly for occupancy")
                print(f"  Original scales: {len(sizes)} sizes from {sizes[0]:.1f} to {sizes[-1]:.1f}")
                print(f"  Occupancy range: {occupancy.min():.4f} to {occupancy.max():.4f}")

                # Show which scales are being filtered
                low_occ_mask = occupancy <= occ_low
                high_occ_mask = occupancy >= occ_high
                excluded_mask = low_occ_mask | high_occ_mask

                if np.any(excluded_mask):
                    excluded_sizes = sizes[excluded_mask]
                    excluded_occ = occupancy[excluded_mask]
                    print(f"  Excluding {np.sum(excluded_mask)} scales:")
                    for sz, occ, reason in zip(excluded_sizes, excluded_occ,
                                               ['low' if o <= occ_low else 'high' for o in excluded_occ]):
                        print(f"    Size {sz:6.1f}: occupancy {occ:.4f} ({reason})")
                else:
                    print(f"  No scales excluded by occupancy filter")

            sizes, measures = filter_by_occupancy(array, sizes, measures, occ_low, occ_high)

        if verbose:
            print(f"Occupancy filter: {original_count} → {len(sizes)} scales retained")

        if verbose and len(sizes) > 0:
            if verbose:
                print(f"  Retained scale range: {sizes[0]:.1f} to {sizes[-1]:.1f}")

        if len(sizes) < min_points:
            if verbose:
                print(f"Warning: Occupancy filter removed too many scales ({len(sizes)} < {min_points})")
                print("Continuing with original data...")
            # Fall back to original data if too much was filtered
            sizes = sizes_original
            measures = measures_original

    # Step 3: Automatic plateau detection (if enabled)
    if use_plateau_detection:
        if verbose:
            print(f"Attempting automatic plateau detection (method={plateau_method}, window={plateau_window}, tol={plateau_tol})...")

        if verbose:
            print(f"  Input data for plateau detection: {len(sizes)} scales")
            print(f"  Scale range: {sizes[0]:.1f} to {sizes[-1]:.1f}")
            print(f"  Plateau method: {plateau_method}")

            # Show slope analysis
            log_eps = np.log(sizes)
            log_N = np.log(measures)
            slopes = np.diff(log_N) / np.diff(log_eps)
            median_slope = np.median(slopes)
            print(f"  Two-point slopes range: {slopes.min():.4f} to {slopes.max():.4f}")
            print(f"  Median slope: {median_slope:.4f}")
            print(f"  Median tolerance threshold: ±{plateau_tol*100:.1f}% of |median_slope| = ±{plateau_tol * np.abs(median_slope):.4f}")

            # Show pairwise slope differences if using pairwise method
            if 'pairwise' in plateau_method:
                if len(slopes) > 1:
                    slope_diffs = np.abs(np.diff(slopes))
                    print(f"  Pairwise slope differences range: {slope_diffs.min():.4f} to {slope_diffs.max():.4f}")
                    print(f"  Pairwise tolerance threshold: {pairwise_tol*100:.1f}% of |median_slope| = {pairwise_tol * np.abs(median_slope):.4f}")
                    stable_pairwise = slope_diffs < pairwise_tol * np.abs(median_slope) if np.abs(median_slope) > 1e-10 else slope_diffs < pairwise_tol
                    print(f"  Stable pairwise slopes: {np.sum(stable_pairwise)}/{len(stable_pairwise)} ({np.sum(stable_pairwise)/len(stable_pairwise)*100:.1f}%)")

            # Show median stability analysis
            stable = np.abs(slopes - median_slope) < plateau_tol * np.abs(median_slope) if np.abs(median_slope) > 1e-10 else np.abs(slopes - median_slope) < plateau_tol
            print(f"  Stable slopes (median): {np.sum(stable)}/{len(stable)} ({np.sum(stable)/len(stable)*100:.1f}%)")
            if np.any(stable):
                stable_indices = np.where(stable)[0]
                print(f"  Stable regions at indices: {stable_indices}")

        # Use the appropriate plateau detection method
        if plateau_method == 'median':
            pl_start, pl_stop = detect_scaling_plateau(sizes, measures,
                                                       window=plateau_window,
                                                       tol=plateau_tol,
                                                       min_pts=min_points)
            method_used = 'median'
        elif plateau_method == 'pairwise':
            pl_start, pl_stop = detect_plateau_pairwise(sizes, measures,
                                                        window=plateau_window,
                                                        d_tol=pairwise_tol,
                                                        min_pts=min_points)
            method_used = 'pairwise'
        else:
            # Use hybrid method
            pl_start, pl_stop, method_used = detect_plateau_hybrid(sizes, measures,
                                                                   window=plateau_window,
                                                                   median_tol=plateau_tol,
                                                                   pairwise_tol=pairwise_tol,
                                                                   min_pts=min_points,
                                                                   method=plateau_method)

        if pl_start is not None:
            subset_sizes = sizes[pl_start:pl_stop]
            subset_measures = measures[pl_start:pl_stop]

            if verbose:
                print(f"  Plateau detected at indices {pl_start}:{pl_stop} using {method_used} method")
                print(f"  Plateau size range: {subset_sizes[0]:.1f} to {subset_sizes[-1]:.1f}")
                print(f"  Plateau contains {len(subset_sizes)} points")
                print(f"  Decade span: {np.log10(subset_sizes[-1]/subset_sizes[0]):.2f}")

            valid_sizes, valid_measures, d_value, fit, r2, ci_low, ci_high = compute_dimension(
                subset_sizes, subset_measures, mode=mode, use_weighted_fit=use_weighted_fit,
                use_bootstrap_ci=use_bootstrap_ci,
                bootstrap_method=bootstrap_method, n_bootstrap=n_bootstrap, random_seed=bootstrap_seed, alpha=alpha
            )

            if verbose:
                print(f"  Dimension computation results:")
                print(f"    D_{mode[1:]}: {d_value:.4f}")
                print(f"    R²: {r2:.6f}")
                print(f"    Confidence interval: [{ci_low:.4f}, {ci_high:.4f}]")
                print(f"    Valid points after filtering: {len(valid_sizes)}")

            if not np.isnan(r2) and len(valid_sizes) >= min_points:
                # Package result identical to what the brute-force code builds
                best_result = {
                    'size_range': (subset_sizes[0], subset_sizes[-1]),
                    'D_value': d_value,
                    'R2': r2,
                    'num_points': len(subset_sizes),
                    'decade_span': np.log10(subset_sizes[-1]/subset_sizes[0]),
                    'valid_sizes': valid_sizes,
                    'valid_measures': valid_measures,
                    'fit_params': fit,
                    'ci_low': ci_low,
                    'ci_high': ci_high
                }

                if verbose:
                    print(f"Plateau detection successful ({method_used}): range {best_result['size_range']} with R² = {r2:.6f}")

                if verbose:
                    print(f"  SUCCESS: Plateau detection found optimal range using {method_used} method!")
                    print(f"  Bypassing sliding window search (saved significant computation)")

                # Return immediately with plateau detection result
                return {
                    'optimal_range': best_result['size_range'],
                    'D_value': best_result['D_value'],
                    'R2': best_result['R2'],
                    'optimal_sizes': best_result['valid_sizes'],
                    'optimal_measures': best_result['valid_measures'],
                    'decade_span': best_result['decade_span'],
                    'confidence_interval': (best_result['ci_low'], best_result['ci_high']),
                    'ci_type': ci_type,
                    'ci_low': best_result['ci_low'],
                    'ci_high': best_result['ci_high'],
                    'all_results': [],  # Not computed in fast path
                    'qualified_results': [],  # Not computed in fast path
                    'global_sizes': sizes,
                    'global_measures': measures,
                    'num_candidates_tested': 1,
                    'num_qualified': 1,
                    'analysis_type': 'plateau_auto',
                    'optimization_mode': f'auto_plateau_{method_used}',
                    'min_R2_threshold': min_R2,
                    'threshold_met': True,
                    'fallback_mode': False
                }
            else:
                if verbose:
                    if np.isnan(r2):
                        print(f"  FAILED: Dimension computation produced NaN R²")
                    if len(valid_sizes) < min_points:
                        print(f"  FAILED: Too few valid points ({len(valid_sizes)} < {min_points})")

        else:
            if verbose:
                print("No stable plateau found, falling back to sliding window search...")
            if verbose:
                print(f"  FAILED: No stable plateau found with current parameters")
                print(f"  Try adjusting plateau_window (currently {plateau_window}) or plateau_tol (currently {plateau_tol})")

    # Step 4: Sliding window optimization (fallback or primary method)
    optimization_mode = "largest_stretch" if stretch else "highest_R2"
    if verbose:
        if stretch:
            print(f"Searching for largest scaling range with R² ≥ {min_R2:.4f}...")
        else:
            print("Searching for optimal scaling range...")

    all_results = []
    best_r2 = -np.inf
    best_decade_span = -np.inf
    best_result = None

    # Progress bar for the sliding window search
    total_combinations = sum(max(0, len(sizes) - i - min_points + 1)
                           for i in range(len(sizes)))

    if show_progress:
        pbar = tqdm(total=total_combinations, desc='Testing size ranges')

    # Try all possible starting points
    for i in range(len(sizes)):
        min_size_candidate = sizes[i]

        # Find all valid ending points that satisfy decade span constraint
        for j in range(i + min_points - 1, len(sizes)):
            max_size_candidate = sizes[j]

            if show_progress:
                pbar.update(1)

            # Check decade span constraint
            size_ratio = max_size_candidate / min_size_candidate
            if size_ratio < 10**min_decade_span:
                continue

            # Extract subset and compute dimension
            subset_sizes = sizes[i:j+1]
            subset_measures = measures[i:j+1]

            valid_sizes, valid_measures, d_value, fit, r2, ci_low, ci_high = compute_dimension(
                subset_sizes, subset_measures, mode=mode, use_weighted_fit=use_weighted_fit,
                use_bootstrap_ci=False
            )

            if np.isnan(r2) or len(valid_sizes) < min_points:
                continue

            result = {
                'size_range': (min_size_candidate, max_size_candidate),
                'D_value': d_value,
                'R2': r2,
                'num_points': len(valid_sizes),
                'decade_span': np.log10(size_ratio),
                'valid_sizes': valid_sizes,
                'valid_measures': valid_measures,
                'fit_params': fit,
                'ci_low': ci_low,
                'ci_high': ci_high,
                'ci_type': 't'
            }

            all_results.append(result)

            # Track best result based on optimization mode
            if stretch:
                # Stretch mode: prioritize largest decade span among results meeting R² threshold
                if r2 >= min_R2:
                    decade_span = np.log10(size_ratio)
                    if decade_span > best_decade_span:
                        best_decade_span = decade_span
                        best_r2 = r2
                        best_result = result
            else:
                # Normal mode: prioritize highest R²
                if r2 > best_r2:
                    best_r2 = r2
                    best_result = result

    if show_progress:
        pbar.close()

    if best_result is None:
        if stretch:
            # In stretch mode, if no results meet threshold, fall back to highest R²
            if all_results:
                best_result = max(all_results, key=lambda x: x['R2'])
                best_r2 = best_result['R2']
                if verbose:
                    print(f"Warning: No ranges found meeting R² ≥ {min_R2:.4f} threshold.")
                    print(f"Falling back to highest R² range: {best_result['size_range']} with R² = {best_r2:.6f}")
            else:
                raise ValueError("No valid scaling ranges found meeting basic criteria")
        else:
            raise ValueError("No valid scaling ranges found meeting criteria")

    if use_bootstrap_ci:
        *_, ci_low, ci_high = compute_dimension(
            best_result['valid_sizes'], best_result['valid_measures'], mode=mode, use_weighted_fit=use_weighted_fit,
            use_bootstrap_ci=True, bootstrap_method=bootstrap_method, n_bootstrap=n_bootstrap,
            random_seed=bootstrap_seed, alpha=alpha)
        best_result = {**best_result, 'ci_low': ci_low, 'ci_high': ci_high, 'ci_type': ci_type}

    # Step 5: Compile results
    if verbose:
        if stretch:
            if best_decade_span > -np.inf:  # Found qualifying result
                print(f"Largest range found: {best_result['size_range']} with R² = {best_r2:.6f}, span = {best_decade_span:.2f} decades")
            # If we fell back to highest R², the warning was already printed above
        else:
            print(f"Optimal range found: {best_result['size_range']} with R² = {best_r2:.6f}")

    # Sort results differently based on mode
    if stretch:
        # In stretch mode, sort by decade span (descending) among results meeting R² threshold
        qualified_results = [r for r in all_results if r['R2'] >= min_R2]
        sorted_results = sorted(qualified_results, key=lambda x: x['decade_span'], reverse=True)
        # Include all results but mark which ones qualified
        all_sorted = sorted(all_results, key=lambda x: x['decade_span'], reverse=True)
    else:
        # In normal mode, sort by R² (descending)
        sorted_results = sorted(all_results, key=lambda x: x['R2'], reverse=True)
        all_sorted = sorted_results

    # Check if we're in fallback mode (stretch mode but no results met threshold)
    threshold_met = True
    if stretch and best_decade_span == -np.inf:
        threshold_met = False

    return {
        'optimal_range': best_result['size_range'],
        'D_value': best_result['D_value'],
        'R2': best_result['R2'],
        'optimal_sizes': best_result['valid_sizes'],
        'optimal_measures': best_result['valid_measures'],
        'decade_span': best_result['decade_span'],
        'confidence_interval': (best_result['ci_low'], best_result['ci_high']),
        'ci_type': ci_type,
        'ci_low': best_result['ci_low'],
        'ci_high': best_result['ci_high'],
        'all_results': all_sorted,
        'qualified_results': sorted_results if stretch else all_sorted,
        'global_sizes': sizes,
        'global_measures': measures,
        'num_candidates_tested': len(all_results),
        'num_qualified': len([r for r in all_results if r['R2'] >= min_R2]) if stretch else len(all_results),
        'analysis_type': 'dynamic_boxcount_stretch' if stretch else 'dynamic_boxcount',
        'optimization_mode': optimization_mode,
        'min_R2_threshold': min_R2 if stretch else None,
        'threshold_met': threshold_met,
        'fallback_mode': not threshold_met if stretch else False
    }

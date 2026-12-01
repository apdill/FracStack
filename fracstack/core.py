import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm # type: ignore
import matplotlib.pyplot as plt

from .boxcount import boxcount
from .correlation import correlation_sums
from .lacunarity import lacunarity_boxcount
from .fitting import compute_dimension
from .scaling_range import dynamic_boxcount, get_pairwise_slopes
from .grids import as_mass, default_max_size
from .image_processing import process_image_to_array, pad_image_for_boxcounting, find_largest_smallest_objects
from .visualization import (
    plot_scaling_results,
    show_image_info,
    plot_object_outlines,
    plot_lacunarity_curve,
)

def measure_dimension(input_array,
                      mode='D0',
                      num_sizes=50,
                      min_size=16,
                      max_size=None,
                      num_offsets=50,
                      pad_factor=None,
                      sparse_threshold=0.025,
                      use_min_count=True,
                      seed=None, offset_sampling='random',
                      use_weighted_fit=False,
                      use_bootstrap_ci=False,
                      bootstrap_method='residual',
                      n_bootstrap=1000,
                      bootstrap_seed=None,
                      method='gliding',
                      finite_size_correction=False,
                      mass='binary'):
    """
    Measure fractal dimension of a binary image using box counting analysis.
    
    This function provides a streamlined interface for fractal dimension calculation,
    handling the complete workflow from input validation through final dimension
    estimation. It automatically ensures binary input, applies padding for edge
    effect mitigation, performs optimized box counting, and computes robust
    statistical estimates with optional confidence intervals.
    
    Parameters
    ----------
    input_array : np.ndarray
        2D image array to analyze; see `mass`.
    mode : str, default 'D0'
        Type of fractal dimension to compute:
        - 'D0': Capacity dimension (box counting dimension)
        - 'D1': Information dimension (entropy-based)
        - 'D2': Correlation/mass dimension
    num_sizes : int, default 50
        Number of box sizes to test, distributed geometrically between
        min_size and max_size
    min_size : int, default 16
        Minimum box size in pixels. Should be larger than the finest
        structural features for reliable results.
    max_size : int, optional
        Maximum box size in pixels. Defaults to a fifth of the shorter side
        of the image (`default_max_size`).
    num_offsets : int, default 50
        Number of grid offset positions to test for each box size.
        More offsets reduce bias from grid alignment effects.
    pad_factor : float, optional
        Pad the image with zeros to pad_factor * max box size before counting.
        Off by default: the zero border that every measure adds already keeps
        edge boxes complete, so padding only moves where the grids fall
        relative to the pattern (which shifts minimum-count D0 slightly).
    sparse_threshold : float, default 0.025
        Sparsity threshold for sparse optimization. Arrays with sparsity
        (non-zero fraction) below this use coordinate-based processing.
    use_min_count : bool, default True
        D0 only: minimum count over grids (True, the minimum cover) or the
        mean count (False).
    seed : int, optional
        Random seed for reproducible grid offset generation. If None,
        uses current random state.
    offset_sampling : {'random', 'even'}, default 'random'
        How grid offsets are placed (see `grid_offsets`); `seed` applies to 'random'.
    use_weighted_fit : bool, default False
        Whether to use weighted least squares instead of ordinary least
        squares. WLS addresses heteroscedasticity in log-log scaling data.
    use_bootstrap_ci : bool, default False
        Whether to compute bootstrap confidence intervals for the dimension
        estimate. Provides more robust uncertainty quantification.
    bootstrap_method : str, default 'residual'
        Bootstrap method for confidence intervals; only 'residual' is available.
    n_bootstrap : int, default 1000
        Number of bootstrap resamples for confidence interval estimation
    bootstrap_seed : int, optional
        Random seed for bootstrap reproducibility. If None, uses current
        random state.
    method : {'gliding', 'box'}, default 'gliding'
        For mode='D2': all grid positions ('gliding') or `num_offsets`
        sampled grids ('box'); see `correlation_sums`.
    finite_size_correction : bool, default False
        Fit with a term linear in box size to absorb the boundary effect of a
        bounded object (see `compute_dimension`). Off by default: it can bias
        D when the curvature has other causes.
    mass : {'binary', 'intensity'}, default 'binary'
        'binary': every non-zero pixel has unit mass; the image must be
        binary (zeros and one other value), otherwise a ValueError asks to
        threshold it or choose 'intensity'. 'intensity': pixel values are the
        mass (finite, non-negative, zero background).
        
    Returns
    -------
    dict
        Dictionary containing fractal dimension analysis results:
        - 'D' : float - Computed fractal dimension
        - 'valid_sizes' : np.ndarray - Box sizes used in final fit after filtering
        - 'valid_counts' : np.ndarray - Corresponding measures used in final fit
        - 'fit' : np.ndarray - Linear fit parameters [slope, intercept]
        - 'R2' : float - R-squared value indicating goodness of fit
        - 'ci_low' : float - Lower bound of confidence interval (if bootstrap enabled)
        - 'ci_high' : float - Upper bound of confidence interval (if bootstrap enabled)
        
    Notes
    -----
    Processing Pipeline:
    1. **Input Validation**: Ensures binary input through boolean casting
    2. **Padding**: Applies edge effect mitigation if pad_factor is specified
    3. **Box Counting**: Performs optimized box counting analysis
    4. **Dimension Calculation**: Computes dimension using robust statistical methods
    
    The function automatically handles:
    - Binary conversion of non-binary inputs
    - Optimal padding for edge effect reduction
    - Selection of appropriate optimization algorithms
    - Robust statistical fitting with optional bootstrap confidence intervals
    
    For D0 (capacity dimension), the fractal dimension is computed as the negative
    slope of log₁₀(N(ε)) vs log₁₀(ε), where N(ε) is the number of boxes of size ε
    containing structure.
    
    For D1 (information dimension), the dimension is computed as the negative slope
    of H(ε) vs log₂(ε), where H(ε) is the Shannon entropy of the box probability
    distribution.
    
    Quality Indicators:
    - R² > 0.99: Excellent linear scaling
    - R² > 0.95: Good linear scaling
    - R² < 0.95: Poor scaling, consider adjusting size range
    
    Examples
    --------
    >>> import numpy as np
    >>> # Create a simple fractal-like pattern
    >>> array = np.random.choice([0, 1], size=(256, 256), p=[0.7, 0.3])
    >>> 
    >>> # Basic dimension measurement
    >>> result = measure_dimension(array, mode='D0')
    >>> print(f"Fractal dimension: {result['D']:.3f}")
    >>> print(f"Fit quality (R²): {result['R2']:.4f}")
    >>> 
    >>> # Advanced analysis with confidence intervals
    >>> result = measure_dimension(array, mode='D0', use_bootstrap_ci=True,
    ...                          bootstrap_method='residual', n_bootstrap=1000)
    >>> print(f"D0 = {result['D']:.3f} [{result['ci_low']:.3f}, {result['ci_high']:.3f}]")
    
    See Also
    --------
    boxcount : Low-level box counting interface
    compute_dimension : Statistical dimension computation
    dynamic_boxcount : Advanced analysis with optimal range detection
    portfolio_plot : Visualization and analysis interface
    """
    
    input_array = as_mass(input_array, mass)
    if max_size is None:
        max_size = default_max_size(input_array.shape)
    
    if pad_factor is None:
        padded_array = input_array
    else:
        padded_array = pad_image_for_boxcounting(input_array, max_size, pad_factor=pad_factor)
        
    if mode == 'D2':
        sizes, counts, _ = correlation_sums(
            padded_array,
            min_size=min_size,
            max_size=max_size,
            num_sizes=num_sizes,
            method=method,
            num_offsets=num_offsets,
            offset_sampling=offset_sampling,
            seed=seed,
            mass='intensity',
        )
    else:
        sizes, counts = boxcount(
            padded_array,
            mode=mode,
            min_size=min_size,
            max_size=max_size,
            num_sizes=num_sizes,
            num_offsets=num_offsets,
            sparse_threshold=sparse_threshold,
            use_min_count=use_min_count,
            seed=seed, offset_sampling=offset_sampling,
            mass='intensity',
        )

    valid_sizes, valid_counts, d_value, fit, r2, ci_low, ci_high = compute_dimension(
        sizes,
        counts,
        mode=mode,
        use_weighted_fit=use_weighted_fit,
        use_bootstrap_ci=use_bootstrap_ci,
        bootstrap_method=bootstrap_method,
        n_bootstrap=n_bootstrap,
        random_seed=bootstrap_seed,
        finite_size_correction=finite_size_correction,
    )

    return {
        'D': d_value,
        'valid_sizes': valid_sizes,
        'valid_counts': valid_counts,
        'fit': fit,
        'R2': r2,
        'ci_low': ci_low,
        'ci_high': ci_high,
    }


def _trapezoid(y, x):
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x) / 2))


def measure_lacunarity(input_array,
                       method='gliding',
                       sizes=None,
                       min_size=None,
                       max_size=None,
                       num_sizes=10,
                       num_offsets=100,
                       offset_sampling='random',
                       seed=None,
                       conditional=False,
                       mass='binary'):
    """
    Measure the lacunarity curve Λ(r) of an image and summarize it.

    Pixel values are used as mass (see `lacunarity_boxcount`): pass a binary
    mask for binary lacunarity or a grayscale image with a zero background for
    intensity-weighted lacunarity. The image is measured as given, unpadded.

    Parameters
    ----------
    input_array : np.ndarray
        2D image; see `mass`.
    method : {'gliding', 'box'}, default 'gliding'
        Gliding-box (Allain & Cloitre, 1991) or fixed-grid (Plotnick et al., 1996).
    sizes : array-like, optional
        Box sizes to evaluate. Otherwise `num_sizes` sizes between `min_size`
        (default 1) and `max_size` (default half the shorter image side).
    num_offsets, offset_sampling, seed :
        Grids per size and their placement for `method='box'` (see `grid_offsets`).
    conditional : bool, default False
        For `method='box'`, use occupied boxes only.
    mass : {'binary', 'intensity'}, default 'binary'
        'binary': every non-zero pixel has unit mass; the image must be
        binary (zeros and one other value), otherwise a ValueError asks to
        threshold it or choose 'intensity'. 'intensity': pixel values are the
        mass (finite, non-negative, zero background).

    Returns
    -------
    dict
        - 'sizes', 'lacunarity', 'mean_mass', 'variance', 'window_counts' :
          per-size arrays from `lacunarity_boxcount`
        - 'mean', 'median' : of Λ over the evaluated sizes
        - 'integral_linear' : trapezoidal integral of Λ over r
        - 'integral_log' : trapezoidal integral of Λ over ln r, which weights
          every scale equally
        - 'slope', 'intercept' : linear fit of ln Λ against ln r
        Summaries use the sizes with a finite Λ and are NaN when there are none
        (or fewer than two, for the integrals and the fit).
    """
    sizes, lac, mean_mass, variance, window_counts = lacunarity_boxcount(
        input_array,
        sizes=sizes,
        min_size=min_size,
        max_size=max_size,
        num_sizes=num_sizes,
        method=method,
        num_offsets=num_offsets,
        offset_sampling=offset_sampling,
        seed=seed,
        conditional=conditional,
        mass=mass,
    )
    ok = np.isfinite(lac)
    r, values = sizes[ok].astype(np.float64), lac[ok]
    result = {
        'sizes': sizes,
        'lacunarity': lac,
        'mean_mass': mean_mass,
        'variance': variance,
        'window_counts': window_counts,
        'mean': float(np.mean(values)) if values.size else np.nan,
        'median': float(np.median(values)) if values.size else np.nan,
        'integral_linear': np.nan,
        'integral_log': np.nan,
        'slope': np.nan,
        'intercept': np.nan,
    }
    if values.size >= 2:
        result['integral_linear'] = _trapezoid(values, r)
        result['integral_log'] = _trapezoid(values, np.log(r))
        result['slope'], result['intercept'] = (float(v) for v in np.polyfit(np.log(r), np.log(values), 1))
    return result


_PANELS = {  # mode: (title, D label, x transform, y is log10 of the measure, x label, y label)
    'D0': ('Fractal Dimension', r'$D_0$', np.log10, True, r'Log($\epsilon$)', r'Log($N(\epsilon)$)'),
    'D1': ('Information Dimension', r'$D_1$', np.log2, False, r'Log$_2$($\epsilon$)', r'$H(\epsilon)$'),
}


def _scaling_xy(mode, sizes, measures):
    _, _, xlog, ylog, _, _ = _PANELS[mode]
    sizes, measures = np.asarray(sizes), np.asarray(measures)
    return xlog(sizes), (np.log10(measures) if ylog else measures)


def _portfolio_dimension(input_array, padded_array, mode, use_dynamic, dynamic_kwargs, box_kwargs, fit_kwargs):
    """Measure one dimension for portfolio_plot: fitted points, fit line, D, R², CI and the dynamic result."""
    if use_dynamic:
        dyn = dynamic_boxcount(input_array, mode=mode, **dynamic_kwargs)
        sizes, measures = dyn['optimal_sizes'], dyn['optimal_measures']
        x, y = _scaling_xy(mode, sizes, measures)
        w = np.sqrt(measures) if fit_kwargs['use_weighted_fit'] else None
        return {'sizes': sizes, 'measures': measures, 'D': dyn['D_value'], 'R2': dyn['R2'],
                'fit': np.polyfit(x, y, 1, w=w), 'ci_low': dyn['ci_low'], 'ci_high': dyn['ci_high'],
                'ci_type': dyn['ci_type'], 'dynamic': dyn}
    sizes, measures = boxcount(padded_array, mode=mode, **box_kwargs)
    sizes, measures, d, fit, r2, ci_low, ci_high = compute_dimension(sizes, measures, mode=mode, **fit_kwargs)
    return {'sizes': sizes, 'measures': measures, 'D': d, 'R2': r2, 'fit': fit, 'ci_low': ci_low,
            'ci_high': ci_high, 'ci_type': fit_kwargs['bootstrap_method'] if fit_kwargs['use_bootstrap_ci'] else 't',
            'dynamic': None}


def _plot_portfolio_panel(ax, mode, res, vertical_lines):
    title, label, xlog, _, xlabel, ylabel = _PANELS[mode]
    x, y = _scaling_xy(mode, res['sizes'], res['measures'])
    line = res['fit'][0] * x + res['fit'][1]
    dyn = res['dynamic']
    if dyn is not None:
        ax.scatter(*_scaling_xy(mode, dyn['global_sizes'], dyn['global_measures']),
                   color='lightgray', alpha=0.5, s=20, label='Global data')
        ax.scatter(x, y, color='black', s=40, label='Optimal range')
        ax.plot(x, line, color='red', linewidth=2)
        ax.legend(fontsize=12)
        title += f" (Dynamic: {dyn['optimal_range'][0]:.0f}-{dyn['optimal_range'][1]:.0f})"
    else:
        ax.scatter(x, y, color='black')
        ax.plot(x, line, color='red')
    ax.text(0.7, 0.95, f"{label} = {res['D']:.3f}\n$R^2$ = {res['R2']:.5f}",
            transform=ax.transAxes, fontsize=18, verticalalignment='top', bbox=dict(boxstyle="round", alpha=0.3))
    if vertical_lines is not None and len(vertical_lines) > 0:
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        for vline in vertical_lines:
            ax.axvline(x=xlog(vline), color='red', linestyle='--', alpha=0.8, linewidth=2)
        ax.set_xlim(xlim)  # keep the lines from widening the axes
        ax.set_ylim(ylim)
    else:
        ax.grid(True)
    ax.set_title(title, fontsize=22)
    ax.set_xlabel(xlabel, fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)


def _plot_portfolio(input_array, results, figsize, vertical_lines, show_plot, save_path):
    fig, axes = plt.subplots(1, len(results) + 1,
                             figsize=figsize if len(results) == 2 else (figsize[0] * 2 / 3, figsize[1]))
    axes[0].imshow(input_array, cmap='gray')
    axes[0].set_title('Fractal Binary Image', fontsize=22)
    axes[0].axis('off')
    for ax, (mode, res) in zip(axes[1:], results.items()):
        _plot_portfolio_panel(ax, mode, res, vertical_lines)
    plt.tight_layout()
    if show_plot:
        plt.show()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def _portfolio_summary(input_array, results, min_size, max_size, num_sizes, num_offsets, use_dynamic,
                       compute_dimensions, custom_sizes):
    info = {
        'min_box_size': min_size if custom_sizes is None else custom_sizes.min(),
        'max_box_size': max_size if custom_sizes is None else custom_sizes.max(),
        'num_sizes': num_sizes if custom_sizes is None else len(custom_sizes),
        'num_offsets': num_offsets,
        'image_width': input_array.shape[1],
        'image_height': input_array.shape[0],
        'use_dynamic': use_dynamic,
        'compute_dimensions': compute_dimensions,
        'ci_type': list(results.values())[-1]['ci_type'],
        'custom_sizes': custom_sizes is not None,
        'actual_sizes': custom_sizes.tolist() if custom_sizes is not None else None,
    }
    for mode, res in results.items():
        info.update({mode: res['D'], f'{mode}_R2': res['R2'], f'{mode}_ci_low': res['ci_low'],
                     f'{mode}_ci_high': res['ci_high'], f'{mode}_confidence_interval': (res['ci_low'], res['ci_high'])})
        dyn = res['dynamic']
        if dyn is not None:
            info.update({f'{mode}_optimal_range': dyn['optimal_range'], f'{mode}_decade_span': dyn['decade_span'],
                         f'{mode}_num_candidates': dyn['num_candidates_tested']})
    return info


def portfolio_plot(input_array = None,
                min_size=16, 
                max_size=None, 
                num_sizes=100, 
                num_offsets=100,
                pad_factor=None,
                figsize=(21, 7),
                save_dir = None,
                f_name = None,
                target_D0 = None,
                D0_threshold = 1,
                R2_D0_threshold = 0,
                D0_D1_threshold = 1,
                show_plot = True,
                sparse_threshold=0.025,
                use_dynamic=False,
                dynamic_params=None,
                compute_dimensions='both',
                use_min_count=True,
                use_weighted_fit=False,
                seed=None, offset_sampling='random',
                use_bootstrap_ci=False,
                bootstrap_method='residual',
                n_bootstrap=1000,
                bootstrap_seed=None,
                include_lacunarity=False,
                show_lacunarity=False,
                lacunarity_kwargs=None,
                include_slope_analysis=False,
                vertical_lines=None,
                custom_sizes=None,
                mass='binary',
                verbose=False):
    """
    Create comprehensive visualization and analysis of fractal dimensions with advanced plotting features.
    
    This function provides a complete fractal analysis workflow, combining dimension
    computation, visualization, and quality assessment in a single interface. It can
    compute both capacity (D0) and information (D1) dimensions, with optional dynamic
    range optimization, bootstrap confidence intervals, and advanced visualization
    features including slope analysis and custom vertical line annotations.
    
    Parameters
    ----------
    input_array : np.ndarray
        2D image array to analyze (binary unless mass='intensity').
    min_size : int, default 16
        Minimum box size in pixels for the analysis
    max_size : int, optional
        Maximum box size in pixels. Defaults to a fifth of the shorter side
        (`default_max_size`).
    num_sizes : int, default 100
        Number of box sizes to test, distributed geometrically between min and max
    num_offsets : int, default 100
        Number of grid offset positions to test for each box size
    pad_factor : float, optional
        Pad the image with zeros to pad_factor * max box size before counting.
        Off by default: the zero border that every measure adds already keeps
        edge boxes complete, so padding only moves where the grids fall
        relative to the pattern (which shifts minimum-count D0 slightly).
    figsize : tuple, default (21, 7)
        Figure size for the portfolio plot (width, height) in inches
    save_dir : str, optional
        Directory to save the generated plots. If None, plots are not saved.
    f_name : str, optional
        Filename for saving plots. Required if save_dir is provided.
    target_D0 : float, optional
        Target D0 value for quality control. If None, uses computed D0 value.
    D0_threshold : float, default 1
        Maximum allowed deviation from target_D0 for quality control
    R2_D0_threshold : float, default 0
        Minimum R² threshold for D0 fit quality control
    D0_D1_threshold : float, default 1
        Maximum allowed deviation between D0 and target for quality control
    show_plot : bool, default True
        Whether to display the generated plots
    sparse_threshold : float, default 0.025
        Sparsity threshold for sparse optimization
    use_dynamic : bool, default False
        Whether to use dynamic box counting for optimal scaling range detection.
        When True, automatically finds the best scaling range rather than using
        the full size range.
    dynamic_params : dict, optional
        Parameters for dynamic box counting. If None, uses sensible defaults.
        See dynamic_boxcount() for available parameters.
    compute_dimensions : str, default 'both'
        Which dimensions to compute and display:
        - 'D0': Only capacity dimension
        - 'D1': Only information dimension  
        - 'both': Both dimensions (default)
    use_min_count : bool, default True
        D0 only: minimum count over grids (True, the minimum cover) or the
        mean count (False).
    use_weighted_fit : bool, default False
        Whether to use weighted least squares instead of ordinary least squares
    seed : int, optional
        Random seed for reproducible grid offset generation
    offset_sampling : {'random', 'even'}, default 'random'
        How grid offsets are placed (see `grid_offsets`); `seed` applies to 'random'.
    use_bootstrap_ci : bool, default False
        Whether to compute bootstrap confidence intervals for dimension estimates
    bootstrap_method : str, default 'residual'
        Bootstrap method for confidence intervals; only 'residual' is available.
    n_bootstrap : int, default 1000
        Number of bootstrap resamples for confidence interval estimation
    bootstrap_seed : int, optional
        Random seed for bootstrap reproducibility
    include_lacunarity : bool, default False
        Whether to compute and display lacunarity curves (gliding or box-count,
        depending on `lacunarity_kwargs`).
    show_lacunarity : bool, default False
        Whether to display the lacunarity plot interactively (in addition to saving
        when a save directory is provided).
    lacunarity_kwargs : dict, optional
        Keyword arguments for `measure_lacunarity` (e.g. `method='box'`, `sizes`).
    include_slope_analysis : bool, default False
        Whether to generate additional slope analysis plots showing pairwise
        slopes and second-order derivatives for detailed scaling behavior analysis
    vertical_lines : array-like, optional
        Array of box sizes where dashed vertical lines should be drawn on the
        scaling plots. Useful for marking specific scales of interest or
        theoretical predictions.
    custom_sizes : array-like, optional
        Array of custom box sizes to use instead of automatic geometric generation.
        When provided, disables dynamic mode and uses these exact sizes.
    mass : {'binary', 'intensity'}, default 'binary'
        'binary': every non-zero pixel has unit mass (the image must be
        binary). 'intensity': pixel values are the mass, for D1, D2 and
        lacunarity (D0 counts any non-zero pixel).
    verbose : bool, default False
        Print progress and summary messages.

    Returns
    -------
    dict or None
        Dictionary containing comprehensive analysis results, or None if quality
        control thresholds are not met. The dictionary includes:
        
        Core Analysis Results:
        - 'D0' : float - Capacity dimension (if computed)
        - 'D0_R2' : float - R² value for D0 fit (if computed)
        - 'D1' : float - Information dimension (if computed)
        - 'D1_R2' : float - R² value for D1 fit (if computed)
        
        Confidence Intervals (bootstrap if enabled, otherwise t-based):
        - 'D0_ci_low', 'D0_ci_high' : float - D0 confidence bounds
        - 'D1_ci_low', 'D1_ci_high' : float - D1 confidence bounds
        - 'D0_confidence_interval' : tuple - D0 confidence interval
        - 'D1_confidence_interval' : tuple - D1 confidence interval
        - 'ci_type' : str - bootstrap_method, or 't'
        
        Analysis Parameters:
        - 'min_box_size', 'max_box_size' : int - Size range used
        - 'num_sizes', 'num_offsets' : int - Sampling parameters
        - 'image_width', 'image_height' : int - Image dimensions
        - 'use_dynamic' : bool - Whether dynamic analysis was used
        - 'compute_dimensions' : str - Which dimensions were computed
        - 'custom_sizes' : bool - Whether custom sizes were used
        - 'actual_sizes' : list - List of actual box sizes used (if custom_sizes=True)
        
        Dynamic Analysis Results (if use_dynamic=True):
        - 'D0_optimal_range' : tuple - Optimal size range for D0
        - 'D0_decade_span' : float - Decade span of D0 optimal range
        - 'D0_num_candidates' : int - Number of ranges tested for D0
        - 'D1_optimal_range' : tuple - Optimal size range for D1
        - 'D1_decade_span' : float - Decade span of D1 optimal range
        - 'D1_num_candidates' : int - Number of ranges tested for D1
        
        Slope Analysis Results (if include_slope_analysis=True):
        - 'slopes' : np.ndarray - Pairwise slopes between consecutive points
        - 'second_order_slopes' : np.ndarray - Second-order slope derivatives
        
    Notes
    -----
    Enhanced Features:
    
    This updated version includes several advanced features:
    
    1. **Custom Size Support**: Allows specification of exact box sizes rather than
       automatic geometric generation
    2. **Vertical Line Annotations**: Adds dashed vertical lines at specified scales
       for marking important features or theoretical predictions
    3. **Slope Analysis**: Optional detailed analysis of pairwise slopes and
       second-order derivatives for deeper scaling behavior insights
    4. **Improved Weighted Fitting**: Enhanced support for weighted least squares
       with proper weight calculation for both D0 and D1 modes
    
    Quality Control System:
    
    The function implements a sophisticated quality control system that filters
    out analyses that don't meet specified criteria:
    
    1. **D0 Deviation Check**: |D0 - target_D0| ≤ D0_threshold
    2. **R² Quality Check**: R² ≥ R2_D0_threshold  
    3. **Target Consistency Check**: |D0 - target_D0| ≤ D0_D1_threshold (When using min count harder for D0 to be bounded by D1)
    
    If any check fails, the function prints a warning and returns None.
    
    Visualization Modes:
    
    The function creates different plot layouts based on compute_dimensions:
    - 'D0': 2-panel layout (image + D0 scaling plot)
    - 'D1': 2-panel layout (image + D1 scaling plot)
    - 'both': 3-panel layout (image + D0 scaling + D1 scaling)
    
    Additional slope analysis plots are generated if include_slope_analysis=True.
    
    Dynamic vs Standard Analysis:
    
    - **Standard Mode**: Uses the full specified size range for analysis
    - **Dynamic Mode**: Automatically finds the optimal scaling range with
      highest R² or largest range meeting quality criteria
    - **Custom Size Mode**: Uses exact user-specified sizes (disables dynamic mode)
    
    Dynamic mode is recommended for research applications where optimal
    scaling range identification is critical.
    
    Examples
    --------
    >>> import numpy as np
    >>> # Create a fractal-like binary pattern
    >>> array = np.random.choice([0, 1], size=(512, 512), p=[0.7, 0.3])
    >>> 
    >>> # Basic portfolio analysis
    >>> result = portfolio_plot(array, compute_dimensions='both', show_plot=True)
    >>> if result is not None:
    ...     print(f"D0 = {result['D0']:.3f}, D1 = {result['D1']:.3f}")
    >>> 
    >>> # Advanced analysis with custom sizes and vertical lines
    >>> custom_sizes = [4, 8, 16, 32, 64, 128]
    >>> vertical_lines = [16, 64]  # Mark specific scales
    >>> result = portfolio_plot(array, custom_sizes=custom_sizes, 
    ...                        vertical_lines=vertical_lines,
    ...                        include_slope_analysis=True)
    >>> 
    >>> # Dynamic analysis with slope analysis
    >>> result = portfolio_plot(array, use_dynamic=True, 
    ...                        include_slope_analysis=True,
    ...                        vertical_lines=[8, 32, 128])
    >>> if result is not None:
    ...     print(f"Slopes: {result['slopes'][:5]}...")  # First 5 slopes
    >>> 
    >>> # Quality-controlled batch processing
    >>> result = portfolio_plot(array, target_D0=1.8, D0_threshold=0.1,
    ...                        R2_D0_threshold=0.99, show_plot=False)
    >>> if result is None:
    ...     print("Analysis failed quality control")
    
    See Also
    --------
    measure_dimension : Core dimension measurement function
    dynamic_boxcount : Advanced optimal range detection
    compute_dimension : Statistical dimension computation with bootstrap
    plot_pairwise_slopes : Detailed slope analysis visualization
    get_pairwise_slopes : Slope calculation function
    """
    
    if compute_dimensions not in ('D0', 'D1', 'both'):
        raise ValueError("compute_dimensions must be 'D0', 'D1', or 'both'")
    input_array = as_mass(input_array, mass)
    save_path = None
    if save_dir is not None:
        assert f_name is not None, "f_name must be provided if save_dir is provided"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f_name)

    if custom_sizes is not None:
        custom_sizes = np.array(custom_sizes, dtype=int)
        use_dynamic = False
        max_size = np.max(custom_sizes)
        if verbose:
            print(f"Using custom sizes: {len(custom_sizes)} sizes from {custom_sizes.min()} to {custom_sizes.max()}")
    elif max_size is None:
        max_size = default_max_size(input_array.shape)
    padded_input_array = input_array if pad_factor is None else pad_image_for_boxcounting(input_array, max_size, pad_factor=pad_factor)

    lacunarity = None
    if include_lacunarity:
        lacunarity = measure_lacunarity(input_array, **{'mass': mass, **(lacunarity_kwargs or {})})

    if dynamic_params is None:
        dynamic_params = {
            'global_min_size': min_size, 'global_max_size': max_size, 'min_decade_span': 1.0, 'min_points': 10,
            'num_sizes': num_sizes, 'num_offsets': num_offsets, 'show_progress': False, 'stretch': False,
            'min_R2': 0.9985, 'use_plateau_detection': False, 'plateau_window': 4, 'plateau_tol': 0.01,
            'plateau_method': 'pairwise_first', 'pairwise_tol': 0.01, 'use_occupancy_filter': False,
            'occ_low': 0.05, 'occ_high': 0.95, 'verbose': False,
        }
    bootstrap = dict(use_bootstrap_ci=use_bootstrap_ci, bootstrap_method=bootstrap_method,
                     n_bootstrap=n_bootstrap)
    dynamic_kwargs = {'pad_factor': pad_factor, 'use_weighted_fit': use_weighted_fit, 'mass': mass,
                      'use_min_count': use_min_count, 'seed': seed, 'offset_sampling': offset_sampling,
                      'bootstrap_seed': bootstrap_seed, **bootstrap, **dynamic_params}
    box_kwargs = dict(sizes=custom_sizes, min_size=min_size, max_size=max_size, num_sizes=num_sizes,
                      num_offsets=num_offsets, sparse_threshold=sparse_threshold, use_min_count=use_min_count,
                      seed=seed, offset_sampling=offset_sampling, mass=mass)
    fit_kwargs = dict(use_weighted_fit=use_weighted_fit, random_seed=bootstrap_seed, **bootstrap)
    modes = ['D0', 'D1'] if compute_dimensions == 'both' else [compute_dimensions]
    results = {mode: _portfolio_dimension(input_array, padded_input_array, mode, use_dynamic, dynamic_kwargs,
                                          box_kwargs, fit_kwargs)
               for mode in modes}

    if 'D0' in results:  # quality control
        d0, r2_d0 = results['D0']['D'], results['D0']['R2']
        target = d0 if target_D0 is None else target_D0
        if abs(d0 - target) > D0_D1_threshold or r2_d0 < R2_D0_threshold or abs(d0 - target) > D0_threshold:
            if verbose:
                d1_str = f", D1 = {results['D1']['D']:.3f}" if 'D1' in results else ""
                print(f"Skipping, D0 = {d0:.3f}{d1_str}, r2 = {r2_d0:.6f}")
            return None

    _plot_portfolio(input_array, results, figsize, vertical_lines, show_plot, save_path)
    if lacunarity is not None and np.any(np.isfinite(lacunarity['lacunarity'])):
        plot_lacunarity_curve(
            sizes=lacunarity['sizes'],
            lacunarity=lacunarity['lacunarity'],
            mean_mass=lacunarity['mean_mass'],
            variance=lacunarity['variance'],
            window_counts=lacunarity['window_counts'],
            show=show_lacunarity,
            save_path=None if save_dir is None else os.path.join(save_dir, f"{f_name}_lacunarity.png"),
            title=f_name,
        )

    info = _portfolio_summary(input_array, results, min_size, max_size, num_sizes, num_offsets, use_dynamic,
                              compute_dimensions, custom_sizes)
    if lacunarity is not None:
        info['lacunarity'] = lacunarity
    if include_slope_analysis:
        slopes_path = None if save_dir is None else os.path.join(save_dir, f"{os.path.splitext(f_name)[0]}_slopes.png")
        info['slopes'], info['second_order_slopes'] = plot_pairwise_slopes(
            input_array, mode='D0', plot_second_order=True, min_size=min_size, max_size=max_size,
            num_sizes=num_sizes, num_offsets=num_offsets, sparse_threshold=sparse_threshold,
            use_min_count=use_min_count, seed=seed, offset_sampling=offset_sampling, figsize=figsize,
            vertical_lines=vertical_lines, save_path=slopes_path, mass=mass)
    return info


def plot_pairwise_slopes(input_array, 
                         mode='D0', 
                         plot_second_order=False, 
                         min_size=16, 
                         max_size=None, 
                         num_sizes=100, 
                         num_offsets=10, 
                         sparse_threshold=0.025,
                         variation_band_threshold = 0.05,
                         use_min_count=True, 
                         seed=None, offset_sampling='random', 
                         figsize=(11, 11),
                         vertical_lines=None,
                         save_path=None, mass='binary'):
    """
    Create detailed visualization of pairwise slopes and second-order derivatives for scaling analysis.
    
    This function generates comprehensive plots showing the local scaling behavior of
    fractal systems by visualizing pairwise slopes between consecutive points in
    log-log scaling data. It can also plot second-order derivatives to reveal
    changes in scaling behavior and identify transitions between different regimes.
    
    Parameters
    ----------
    input_array : np.ndarray
        2D binary image array to analyze
    mode : str, default 'D0'
        Type of fractal dimension analysis:
        - 'D0': Capacity dimension (box counting)
        - 'D1': Information dimension (entropy-based)
    plot_second_order : bool, default False
        Whether to generate additional plots showing second-order slope derivatives
    min_size : int, default 16
        Minimum box size in pixels for box counting analysis
    max_size : int, optional
        Maximum box size in pixels. Defaults to a fifth of the shorter side
        of the image (`default_max_size`).
    num_sizes : int, default 100
        Number of box sizes to test, distributed geometrically
    num_offsets : int, default 10
        Number of grid offset positions to test for each box size
    sparse_threshold : float, default 0.025
        Sparsity threshold for sparse optimization
    variation_band_threshold : float, default 0.05
        Threshold for variation bands around median slopes, expressed as
        fraction of median slope magnitude
    use_min_count : bool, default True
        D0 only: minimum count over grids (True, the minimum cover) or the
        mean count (False).
    seed : int, optional
        Random seed for reproducible grid offset generation
    offset_sampling : {'random', 'even'}, default 'random'
        How grid offsets are placed (see `grid_offsets`); `seed` applies to 'random'.
    figsize : tuple, default (11, 11)
        Figure size for each plot (width, height) in inches
    vertical_lines : array-like, optional
        Array of box sizes where dashed vertical lines should be drawn
        to mark specific scales of interest
    save_path : str, optional
        Path to save the plots. If None, plots are displayed but not saved.
        
    mass : {'binary', 'intensity'}, default 'binary'
        'binary': every non-zero pixel has unit mass (the image must be
        binary). 'intensity': pixel values are the mass, for D1, D2 and
        lacunarity (D0 counts any non-zero pixel).
    Returns
    -------
    np.ndarray or tuple
        If plot_second_order=False:
            slopes : np.ndarray - Pairwise slopes between consecutive points
        If plot_second_order=True:
            (slopes, second_order_slopes) : tuple - Both first and second-order slopes
            
    Notes
    -----
    Visualization Features:
    
    The function creates detailed plots with the following features:
    
    1. **Pairwise Slopes Plot**:
       - Black line with markers showing local slopes
       - Green dashed line indicating median slope
       - Red dashed lines showing variation bands (±variation_band_threshold)
       - Optional vertical lines marking specific scales
       - Grid for easy reading
    
    2. **Second-Order Slopes Plot** (if plot_second_order=True):
       - Red line with square markers showing slope derivatives
       - Similar median and variation band indicators
       - Reveals acceleration/deceleration in scaling behavior
    
    Mathematical Background:
    
    Pairwise slopes are computed as:
    slope[i] = (log(N[i+1]) - log(N[i])) / (log(ε[i+1]) - log(ε[i]))
    
    Second-order slopes (derivatives) are:
    d²slope[i] = (slope[i+1] - slope[i]) / (log(ε[i+2]) - log(ε[i]))
    
    Applications:
    
    - **Scaling Quality Assessment**: Consistent slopes indicate good fractal behavior
    - **Plateau Detection**: Regions of stable slopes are optimal for dimension estimation
    - **Transition Identification**: Abrupt slope changes reveal scaling transitions
    - **Crossover Analysis**: Second-order derivatives help identify crossover points
    - **Method Validation**: Visual confirmation of automatic plateau detection
    
    Interpretation Guidelines:
    
    - **Flat, consistent slopes**: Good fractal scaling
    - **Scattered, variable slopes**: Poor scaling or insufficient data
    - **Systematic trends**: Possible finite-size effects or crossovers
    - **Abrupt changes**: Transitions between scaling regimes
    - **Second-order near zero**: Consistent scaling behavior
    - **Second-order fluctuations**: Variable scaling or noise
    
    Examples
    --------
    >>> import numpy as np
    >>> # Create a binary fractal-like image
    >>> array = np.random.choice([0, 1], size=(512, 512), p=[0.8, 0.2])
    >>> 
    >>> # Basic slope analysis
    >>> slopes = plot_pairwise_slopes(array, mode='D0', min_size=8, max_size=128)
    >>> print(f"Median slope: {np.median(slopes):.3f}")
    >>> 
    >>> # Detailed analysis with second-order derivatives
    >>> slopes, second_order = plot_pairwise_slopes(array, mode='D0', 
    ...                                            plot_second_order=True,
    ...                                            vertical_lines=[16, 32, 64])
    >>> 
    >>> # Save plots for publication
    >>> slopes = plot_pairwise_slopes(array, mode='D0', 
    ...                              figsize=(8, 6), 
    ...                              save_path='./slope_analysis.png')
    
    See Also
    --------
    get_pairwise_slopes : Function that computes the slopes
    detect_scaling_plateau : Automatic plateau detection using slopes
    detect_plateau_pairwise : Plateau detection using slope differences
    portfolio_plot : Main analysis function that can include slope analysis
    """
    
    sizes, measures = boxcount(input_array, mode=mode, min_size=min_size, max_size=max_size, num_sizes=num_sizes, num_offsets=num_offsets, sparse_threshold=sparse_threshold, use_min_count=use_min_count, seed=seed, offset_sampling=offset_sampling, mass=mass)
    
    result = get_pairwise_slopes(sizes, measures, return_second_order=plot_second_order)
    
    # Calculate log sizes for x-axis
    log_sizes = np.log10(sizes)
    
    if plot_second_order:
        # Unpack the tuple when second order is requested
        slopes, second_order_slopes = result
        variation_band_vals = variation_band_threshold*np.median(slopes)
        
        
        # X-axis for first order slopes: midpoints between consecutive log sizes
        x_first_order = (log_sizes[:-1] + log_sizes[1:]) / 2
        
        # X-axis for second order slopes: midpoints of the three consecutive sizes involved
        # second_order_slopes[i] involves sizes[i], sizes[i+1], sizes[i+2]
        x_second_order = (log_sizes[:-2] + log_sizes[2:]) / 2
        
        # Plot first order slopes
        plt.figure(figsize=figsize)
        plt.plot(x_first_order, slopes, color='black', marker='o', markersize=3)
        plt.title('Pairwise Slopes (First Order)')
        plt.xlabel('Log₁₀(Box Size)')
        plt.ylabel('Slope')
        plt.grid(True, alpha=0.3)
        
        plt.axhline(y=np.median(slopes), color='green', linestyle='--', alpha=0.8, linewidth=2)
        plt.axhline(y=np.median(slopes) + variation_band_vals, color='red', linestyle='--', alpha=0.5, linewidth=2)
        plt.axhline(y=np.median(slopes) - variation_band_vals, color='red', linestyle='--', alpha=0.5, linewidth=2)
        
        if vertical_lines is not None:
            for vline in vertical_lines:
                plt.axvline(x=np.log10(vline), color='red', linestyle='--', alpha=0.8, linewidth=2)
        
        # Plot second order slopes
        plt.figure(figsize=figsize)
        plt.plot(x_second_order, second_order_slopes, color='red', marker='s', markersize=3)
        plt.title('Second Order Slopes')
        plt.xlabel('Log₁₀(Box Size)')
        plt.ylabel('Second Order Slope')
        plt.grid(True, alpha=0.3)
        
        plt.axhline(y=np.median(second_order_slopes), color='green', linestyle='--', alpha=0.8, linewidth=2)
        plt.axhline(y=np.median(second_order_slopes) + variation_band_vals, color='red', linestyle='--', alpha=0.5, linewidth=2)
        plt.axhline(y=np.median(second_order_slopes) - variation_band_vals, color='red', linestyle='--', alpha=0.5, linewidth=2)
        
        if vertical_lines is not None:
            for vline in vertical_lines:
                plt.axvline(x=np.log10(vline), color='red', linestyle='--', alpha=0.8, linewidth=2)
                
        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return slopes, second_order_slopes
    else:
        # result is just the slopes array
        slopes = result
        variation_band_vals = variation_band_threshold*np.median(slopes)
        # X-axis for first order slopes: midpoints between consecutive log sizes
        x_first_order = (log_sizes[:-1] + log_sizes[1:]) / 2
        
        plt.figure(figsize=figsize)
        plt.plot(x_first_order, slopes, color='black', marker='o', markersize=3)
        plt.title('Pairwise Slopes')
        plt.xlabel('Log₁₀(Box Size)')
        plt.ylabel('Slope')
        plt.grid(True, alpha=0.3)

        plt.axhline(y=np.median(slopes), color='green', linestyle='--', alpha=0.8, linewidth=2)
        plt.axhline(y=np.median(slopes) + variation_band_vals, color='red', linestyle='--', alpha=0.5, linewidth=2)
        plt.axhline(y=np.median(slopes) - variation_band_vals, color='red', linestyle='--', alpha=0.5, linewidth=2)
        
        if vertical_lines is not None:
            for vline in vertical_lines:
                plt.axvline(x=np.log10(vline), color='red', linestyle='--', alpha=0.8, linewidth=2)
        
        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return slopes


def _load_for_analysis(input_array, image_path, save_path, threshold, invert, edge_detection, mass, verbose):
    """The array to analyze and the name its outputs are saved under."""
    if image_path is not None:
        f_name = os.path.basename(image_path)
        if verbose:
            print(f"Analyzing {'edge-detected' if edge_detection else 'original'} version of {f_name}")
        return process_image_to_array(image_path, threshold=threshold, invert=invert, edge_detection=edge_detection,
                                      mass=mass), f_name
    if input_array is None:
        raise ValueError("Either image_path or input_array must be provided.")
    return input_array, ('input_array' if save_path is None else os.path.basename(save_path))


def _output_dir(save_output, save_path, image_path, f_name, criteria):
    """Where analyze_image writes its files: save_path, or a folder next to the image; None when not saving."""
    if not save_output:
        return None
    if save_path is not None:
        return save_path
    if image_path is None:
        raise ValueError("save_output with input_array needs save_path.")
    save_path = os.path.join(os.path.dirname(image_path), os.path.splitext(f_name)[0] + f'_{criteria or ""}')
    os.makedirs(save_path, exist_ok=True)
    return save_path


def _object_sizes(input_array, save_path, f_name):
    """Largest and smallest object diameters and the minimum feature width, with their outlines plotted."""
    largest_object, _, largest_diameter, smallest_diameter, min_feature_width, min_feature_object, labeled_image = \
        find_largest_smallest_objects(input_array, save_dir=save_path, f_name=f_name, show=False)
    plot_object_outlines(labeled_image, largest_object, min_feature_object, f_name=f_name, save_dir=save_path,
                         largest_diameter=largest_diameter, smallest_diameter=smallest_diameter,
                         min_feature_width=min_feature_width)
    # Border-only patterns may have no eligible smallest object; report NaN for it.
    return {'largest_diameter': np.nan if largest_diameter is None else largest_diameter,
            'smallest_diameter': np.nan if smallest_diameter is None else smallest_diameter,
            'min_feature_width': min_feature_width}


def _save_analysis_files(save_path, f_name, fit, input_array, objects, min_size, max_size):
    """image_properties.txt and the thresholded image as TIFF."""
    with open(os.path.join(save_path, 'image_properties.txt'), mode='w') as file:
        file.write(f"D-value for {f_name}: {fit['D']:.3f}\n")
        file.write(f"R^2 value for fit {fit['R2']}\n\n")
        file.write(f"Total pattern width: {input_array.shape[1]}\n")
        file.write(f"Total pattern height: {input_array.shape[0]}\n\n")
        if objects is not None:
            file.write(f"Smallest object diameter: {objects['smallest_diameter']:.1f}\n")
            file.write(f"Largest object diameter: {objects['largest_diameter']:.1f}\n\n")
        file.write(f"min box width: {min_size:.1f}\n")
        file.write(f"max box width: {max_size:.1f}\n\n")
    as_uint8 = input_array.astype(np.uint8)
    norm_array = ((as_uint8 - as_uint8.min()) / np.ptp(as_uint8) * 255).astype(np.uint8)
    if norm_array.ndim == 3 and norm_array.shape[2] == 1:
        norm_array = np.squeeze(norm_array, axis=2)
    Image.fromarray(norm_array, mode='L').save(
        os.path.join(save_path, f"{os.path.splitext(f_name)[0]}_thresholded.tif"), format='TIFF')


def analyze_image(input_array = None,
                image_path = None,
                save_path = None,
                save_output=False,
                mode='D0', 
                invert=False, 
                threshold='min',
                edge_detection=False,
                pad_factor=None,
                min_size=16, 
                max_size=None, 
                num_sizes=50, 
                num_offsets=50,
                show_image=True,
                plot_objects=False,
                image_info=False,
                criteria=None,
                use_min_count=True,
                seed=None, offset_sampling='random',
                use_weighted_fit=False,
                use_bootstrap_ci=False,
                bootstrap_method='residual',
                n_bootstrap=1000,
                bootstrap_seed=None,
                mass='binary',
                object_sizes=None,
                legend_items=None,
                verbose=False):
    """
    Measure one image's dimension, with plots, object sizes and optional saved outputs.

    Loads and thresholds the image (or takes an array), optionally measures its
    largest and smallest objects, fits the dimension with `measure_dimension`,
    plots the scaling result, and with save_output writes the plots,
    image_properties.txt and the thresholded image as TIFF.
    
    Parameters
    ----------
    input_array : np.ndarray, optional
        2D binary image array to analyze. If None, image_path must be provided.
    image_path : str, optional
        Path to image file to load and analyze. If None, input_array must be provided.
    save_path : str, optional
        Folder for saved outputs (also names the results when input_array is
        given). If None with save_output=True, a folder next to image_path is used.
    save_output : bool, default False
        Whether to save analysis results, plots, and processed images to files
    mode : str, default 'D0'
        Dimension to measure: 'D0', 'D1' or 'D2'.
    invert : bool, default False
        Whether to invert the binary image after thresholding
    threshold : int or 'min', default 'min'
        Threshold for binarizing image_path (see `process_image_to_array`)
    edge_detection : bool, default False
        Whether to apply Canny edge detection after thresholding
    pad_factor : float, optional
        Padding factor for edge effect mitigation. If None, no padding is applied.
    min_size : int, default 16
        Minimum box size in pixels for box counting analysis
    max_size : int, optional
        Maximum box size in pixels. Defaults to a fifth of the shorter side
        of the image (`default_max_size`).
    num_sizes : int, default 50
        Number of box sizes to test, distributed geometrically between min and max
    num_offsets : int, default 50
        Number of grid offset positions to test for each box size
    show_image : bool, default True
        Whether to display plots and visualizations during analysis
    plot_objects : bool, default False
        Whether to analyze and plot object outlines for size characterization
    image_info : bool, default False
        Whether to display detailed information about the analysis results
    criteria : str, optional
        Additional criteria string appended to save paths for organization
    use_min_count : bool, default True
        D0 only: minimum count over grids (True, the minimum cover) or the
        mean count (False).
    seed : int, optional
        Random seed for reproducible grid offset generation
    offset_sampling : {'random', 'even'}, default 'random'
        How grid offsets are placed (see `grid_offsets`); `seed` applies to 'random'.
    use_weighted_fit : bool, default False
        Whether to use weighted least squares instead of ordinary least squares
    use_bootstrap_ci : bool, default False
        Whether to compute bootstrap confidence intervals for dimension estimates
    bootstrap_method : str, default 'residual'
        Bootstrap method for confidence intervals; only 'residual' is available.
    n_bootstrap : int, default 1000
        Number of bootstrap resamples for confidence interval estimation
    bootstrap_seed : int, optional
        Random seed for bootstrap reproducibility
    mass : {'binary', 'intensity'}, default 'binary'
        'binary': every non-zero pixel has unit mass (images loaded from
        image_path are thresholded). 'intensity': pixel values are the mass, for D1, D2 and
        lacunarity (D0 counts any non-zero pixel).
    object_sizes : dict, optional
        Object sizes from an earlier `find_largest_smallest_objects` run on the
        same image ('largest_diameter', 'smallest_diameter',
        'min_feature_width'). With plot_objects, they are reported instead of
        analysing the objects again (no outline figures are drawn).
    legend_items : iterable of str, optional
        What the scaling plots' legend lists, as keys of
        `fracstack.visualization.LEGEND_ITEMS` (default: all of them).
    verbose : bool, default False
        Print progress and summary messages.

    Returns
    -------
    pd.DataFrame
        DataFrame containing comprehensive analysis results with columns:
        - 'filename' : str - Image filename or 'input_array'
        - 'd_value' : float - Computed fractal dimension
        - 'r2' : float - R-squared value of the linear fit
        - 'pattern_width' : int - Image width in pixels
        - 'pattern_height' : int - Image height in pixels
        - 'smallest_diameter' : float - Diameter of smallest object (if plot_objects=True)
        - 'largest_diameter' : float - Diameter of largest object (if plot_objects=True)
        - 'min_box_size' : int - Minimum box size used
        - 'max_box_size' : int - Maximum box size used
        - 'threshold' : int - Threshold value used for binarization
        - 'num_sizes' : int - Number of box sizes tested
        - 'num_offsets' : int - Number of grid positions tested
        
    Notes
    -----
    Files written with save_output=True:
    - `{name}_scaling_plot_{mode}_....png` and `{name}_result_{mode}_....png`
    - `image_properties.txt`: D, R², image size, object sizes and box range
    - `{name}_thresholded.tif`: the analyzed image
    - object outline plots when plot_objects=True

    Examples
    --------
    >>> # Analyze image from file
    >>> result_df = analyze_image(image_path='fractal_image.png', 
    ...                          threshold=128, min_size=8, max_size=64)
    >>> print(f"Fractal dimension: {result_df['d_value'].iloc[0]:.3f}")
    >>> 
    >>> # Analyze array with object detection
    >>> import numpy as np
    >>> array = np.random.choice([0, 1], size=(256, 256), p=[0.8, 0.2])
    >>> result_df = analyze_image(input_array=array, plot_objects=True,
    ...                          save_output=True, save_path='./analysis_results')
    >>> 
    >>> # Batch-compatible analysis
    >>> result_df = analyze_image(image_path='test.png', show_image=False, 
    ...                          image_info=False, save_output=False)
    
    See Also
    --------
    measure_dimension : Modern dimension measurement interface
    portfolio_plot : Advanced visualization and analysis
    analyze_images : Batch processing of multiple images
    """
    input_array, f_name = _load_for_analysis(input_array, image_path, save_path, threshold, invert, edge_detection,
                                             mass, verbose)
    if max_size is None:
        max_size = default_max_size(input_array.shape)
    save_path = _output_dir(save_output, save_path, image_path, f_name, criteria)
    objects = None
    if plot_objects:
        objects = dict(object_sizes) if object_sizes is not None else _object_sizes(input_array, save_path, f_name)

    fit = measure_dimension(input_array, mass=mass, mode=mode, min_size=min_size, max_size=max_size,
                            num_sizes=num_sizes, num_offsets=num_offsets, pad_factor=pad_factor,
                            use_min_count=use_min_count, seed=seed, offset_sampling=offset_sampling,
                            use_weighted_fit=use_weighted_fit, use_bootstrap_ci=use_bootstrap_ci,
                            bootstrap_method=bootstrap_method, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed)
    legend_info = {
        'min_box_size': min_size,
        'max_box_size': max_size,
        'largest_diameter': np.nan if objects is None else objects['largest_diameter'],
        'smallest_feature_width': np.nan if objects is None else objects['min_feature_width'],
        'image_width': input_array.shape[1],
        'image_height': input_array.shape[0],
        'magnificiation_range': np.round(np.log10(max_size) - np.log10(min_size), decimals=2),
    }
    plot_kwargs = dict(invert=invert, input_array=input_array, sizes=fit['valid_sizes'], measures=fit['valid_counts'],
                       d_value=fit['D'], fit=fit['fit'], r2=fit['R2'], mode=mode, save_path=save_path,
                       legend_info=legend_info, legend_items=legend_items)
    if save_output:  # scaling plot alone, and the image beside it
        plot_scaling_results(f_name, save=True, show_image=False, **plot_kwargs)
        plot_scaling_results(f_name, save=True, show_image=True, **plot_kwargs)
        _save_analysis_files(save_path, f_name, fit, input_array, objects, min_size, max_size)
    elif show_image:
        plot_scaling_results(f_name, save=False, show_image=True, **plot_kwargs)

    if image_info:
        show_image_info(fname=f_name, invert=invert, d_value=fit['D'], input_array=input_array,
                        sizes=fit['valid_sizes'], save=save_output, save_path=save_path,
                        largest_diameter=legend_info['largest_diameter'],
                        min_feature_width=legend_info['smallest_feature_width'], r2=fit['R2'])
    if verbose:
        print('')
        print(f"D-value for {f_name}: {fit['D']:.3f}")
        print(f"R^2 value for fit: {fit['R2']:.6f}\n")
        print(f"Total pattern width: {input_array.shape[1]}")
        print(f"Total pattern height: {input_array.shape[0]}\n")
        if objects is not None:
            print(f"Smallest object diameter: {objects['smallest_diameter']:.1f}")
            print(f"Largest object diameter: {objects['largest_diameter']:.1f}\n")
        print(f"min box width: {min_size:.1f}")
        print(f"max box width: {max_size:.1f}")

    return pd.DataFrame([{
        'filename': f_name,
        'd_value': fit['D'],
        'r2': fit['R2'],
        'pattern_width': input_array.shape[1],
        'pattern_height': input_array.shape[0],
        'smallest_diameter': np.nan if objects is None else objects['smallest_diameter'],
        'largest_diameter': np.nan if objects is None else objects['largest_diameter'],
        'min_box_size': min_size,
        'max_box_size': max_size,
        'threshold': threshold,
        'num_sizes': num_sizes,
        'num_offsets': num_offsets,
    }])


def analyze_images(base_path, save=False, invert=False, threshold=150, min_size=16, max_size=None, num_sizes=100, num_offsets=10, criteria = None, use_min_count=True, seed=None, offset_sampling='random', use_weighted_fit=False, mass='binary', verbose=False):
    """
    Batch process multiple images in a directory to calculate fractal dimensions with comprehensive reporting.
    
    This function provides automated batch processing of multiple images for fractal dimension
    analysis. It processes all supported image formats in a directory, applies consistent
    analysis parameters, and generates both individual and summary reports.
    
    **Note**: This function contains legacy code patterns and always shows visualizations.
    For production batch processing, consider using `measure_dimension()` or `portfolio_plot()`
    in a custom loop with better control over visualization and error handling.
    
    Parameters
    ----------
    base_path : str
        Path to directory containing images to analyze. Function will process all
        supported image formats (.tiff, .tif, .jpeg, .png) in this directory.
    save : bool, default False
        Whether to save individual analysis results and visualizations to files.
        Creates subdirectories for each image if True.
    invert : bool, default False
        Whether to invert binary images after thresholding. Applied to all images.
    threshold : int, default 150
        Threshold value for image binarization (0-255 range). Applied to all images.
    min_size : int, default 16
        Minimum box size in pixels for box counting analysis
    max_size : int, optional
        Maximum box size in pixels. Defaults to a fifth of the shorter side
        of each image (`default_max_size`).
    num_sizes : int, default 100
        Number of box sizes to test, distributed geometrically between min and max
    num_offsets : int, default 10
        Number of grid offset positions to test for each box size
    criteria : str, optional
        Additional criteria string appended to save paths and CSV filename for
        organization and identification of different analysis runs
    use_min_count : bool, default True
        D0 only: minimum count over grids (True, the minimum cover) or the
        mean count (False).
    seed : int, optional
        Random seed for reproducible grid offset generation across all images
    offset_sampling : {'random', 'even'}, default 'random'
        How grid offsets are placed (see `grid_offsets`); `seed` applies to 'random'.
    use_weighted_fit : bool, default False
        Whether to use weighted least squares instead of ordinary least squares
        for all dimension calculations
    mass : {'binary', 'intensity'}, default 'binary'
        'binary': every non-zero pixel has unit mass (images are thresholded). 'intensity': grayscale values inside the thresholded
        foreground are the mass, for D1, D2 and
        lacunarity (D0 counts any non-zero pixel).
    verbose : bool, default False
        Print progress and summary messages.

    Returns
    -------
    pd.DataFrame
        DataFrame containing batch analysis results with columns:
        - 'Image Name' : str - Image filename without extension
        - 'D Value' : float - Computed fractal dimension
        - 'Min Box Width' : int - Minimum box size used
        - 'Max Box Width' : int - Maximum box size used  
        - 'R2 Score' : float - R-squared value of the linear fit
        
    Notes
    -----
    Legacy Function Characteristics:
    
    This function exhibits several legacy code patterns:
    - Always displays visualizations (cannot be disabled)
    - Limited error handling for individual image failures
    - Hardcoded file format support
    - Fixed analysis workflow with no customization per image
    - Only supports D0 dimension calculation
    - No progress reporting beyond basic tqdm bar
    
    Processing Workflow:
    1. **Directory Scanning**: Identifies all supported image files
    2. **Image Processing**: Loads, thresholds, and optionally inverts each image
    3. **Object Analysis**: Analyzes object sizes for each image
    4. **Dimension Calculation**: Performs box counting analysis
    5. **Visualization**: Creates and displays plots for each image
    6. **Export**: Saves individual results if requested
    7. **Summary**: Generates and displays summary DataFrame
    
    File Outputs (if save=True):
    For each image:
    - `{filename}_{criteria}/`: Analysis directory
    - `image_properties.txt`: Individual analysis summary
    - `{filename}_thresholded.tif`: Processed binary image
    - Various plot files from visualization functions
    
    Summary output:
    - `D_values_{criteria}.csv`: CSV file with all results
    
    Supported Image Formats:
    - TIFF (.tiff, .tif)
    - JPEG (.jpeg)
    - PNG (.png)
    
    Limitations:
    - Only supports capacity dimension (D0)
    - No per-image parameter customization
    - Always shows visualizations (not suitable for headless processing)
    - Limited error recovery for problematic images
    - No parallel processing support
    - Legacy parameter handling and validation
    
    Performance Considerations:
    - Processing time scales linearly with number of images
    - Memory usage depends on image sizes and visualization
    - Visualization display can be slow for large batches
    - File I/O overhead for saving individual results
    
    Examples
    --------
    >>> # Basic batch processing
    >>> results_df = analyze_images('/path/to/images', threshold=128, 
    ...                            min_size=8, max_size=64)
    >>> print(f"Processed {len(results_df)} images")
    >>> print(f"Mean dimension: {results_df['D Value'].mean():.3f}")
    >>> 
    >>> # Batch processing with results saving
    >>> results_df = analyze_images('/path/to/images', save=True, 
    ...                            criteria='experiment_1', 
    ...                            min_size=16, num_sizes=50)
    >>> 
    >>> # Analysis with specific parameters
    >>> results_df = analyze_images('/path/to/fractal_images', 
    ...                            invert=True, threshold=200,
    ...                            min_size=4, max_size=128, 
    ...                            num_offsets=20, seed=42)
    
    See Also
    --------
    analyze_image : Single image analysis with more options
    measure_dimension : Modern dimension measurement interface  
    portfolio_plot : Advanced visualization and analysis
    """
    D_value_list = []

    for f_name in tqdm(os.listdir(base_path), desc='Doing boxcounts...'):
        
        if os.path.isdir(os.path.join(base_path, f_name)):
            continue
        
        valid_extensions = ('.tiff', '.tif', '.jpeg', '.png')
        if not f_name.lower().endswith(valid_extensions):
            continue
        
        im_path = os.path.join(base_path, f_name)
        input_array = process_image_to_array(im_path, threshold=threshold, invert=invert, mass=mass)
        
        largest_object, smallest_object, largest_diameter, smallest_diameter, min_feature_width, min_feature_object, labeled_image = find_largest_smallest_objects(input_array)

        image_max_size = default_max_size(input_array.shape) if max_size is None else max_size

        if criteria is None:
            criteria = ''
        
        if save:
            save_path = os.path.join(base_path, os.path.splitext(f_name)[0] + f'_{criteria}')

            if not os.path.exists(save_path):
                os.makedirs(save_path)
        else:
            save_path = None

        fit_info_dict = measure_dimension(input_array, mass=mass, mode='D0', min_size=min_size, max_size=image_max_size, num_sizes=num_sizes, num_offsets=num_offsets, use_min_count=use_min_count, seed=seed, offset_sampling=offset_sampling, use_weighted_fit=use_weighted_fit)

        plot_scaling_results(f_name, invert = invert, input_array=input_array, sizes=fit_info_dict['valid_sizes'], measures=fit_info_dict['valid_counts'], d_value=fit_info_dict['D'], fit=fit_info_dict['fit'], r2=fit_info_dict['R2'], save=save, save_path=save_path, show_image=True)
        show_image_info(fname=f_name, invert=invert, d_value=fit_info_dict['D'], input_array=input_array, sizes=fit_info_dict['valid_sizes'], save=save, save_path=save_path, largest_diameter=largest_diameter, min_feature_width=min_feature_width)
        
        if verbose:
            print('')
            print(f"D-value for {f_name}: {fit_info_dict['D']:.3f}")
            print(f"R^2 value for fit: {fit_info_dict['R2']:.6f}\n")
            print(f"Total pattern width: {input_array.shape[1]}")
            print(f"Total pattern height: {input_array.shape[0]}\n")
            print(f"Smallest object diameter: {smallest_diameter:.1f}")
            print(f"Largest object diameter: {largest_diameter:.1f}\n")
            print(f"min box width: {min_size:.1f}")
            print(f"max box width: {image_max_size:.1f}")

        D_value_list.append((os.path.splitext(f_name)[0], fit_info_dict['D'], min_size, image_max_size, fit_info_dict['R2']))

        if save:
            txt_save_path = os.path.join(save_path, 'image_properties.txt') 
            with open(txt_save_path, mode='w') as file:
                file.write(f"D-value for {f_name}: {fit_info_dict['D']:.3f}\n")
                file.write(f"R^2 value for fit {fit_info_dict['R2']}\n\n")
                file.write(f"Total pattern width: {np.max(input_array.shape[1])}\n")
                file.write(f"Total pattern height: {np.max(input_array.shape[0])}\n\n")
                file.write(f"Smallest object diameter: {smallest_diameter:.1f}\n")
                file.write(f"Largest object diameter: {largest_diameter:.1f}\n\n")
                file.write(f"min box width: {min_size:.1f}\n")
                file.write(f"max box width: {image_max_size:.1f}\n\n")

            # Convert boolean array to int before normalization
            input_array_int = input_array.astype(np.uint8)
            norm_array = ((input_array_int - input_array_int.min()) / np.ptp(input_array_int) * 255).astype(np.uint8)
            if norm_array.ndim == 3 and norm_array.shape[2] == 1:
                norm_array = np.squeeze(norm_array, axis=2)
            img = Image.fromarray(norm_array, mode='L')
            tiff_file = os.path.join(save_path, f"{os.path.splitext(f_name)[0]}_thresholded.tif")

            img.save(tiff_file, format='TIFF')

    df = pd.DataFrame(D_value_list, columns=['Image Name', 'D Value', 'Min Box Width', 'Max Box Width', 'R2 Score'])

    if save:
        csv_save_path = os.path.join(base_path, f'D_values_{criteria}.csv')
        df.to_csv(csv_save_path, index=False)

    if verbose:
        print('')
        print('___________________________________________________________')
        print()

        print(df.to_string(index=False, justify='center', formatters={
            'Image Name': lambda x: f'{x:^30}:',  
            'D Value': lambda x: f'{np.round(x, decimals=2):^10}'      
        }))
    
    return df

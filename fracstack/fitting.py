"""Fitting dimensions to box-counting measures: least squares, finite-size correction, bootstrap."""
import numpy as np
from sklearn.metrics import r2_score
from scipy.stats import t
from typing import Optional


def compute_dimension(sizes, measures, mode='D0', use_weighted_fit=False, use_bootstrap_ci=True,
                      bootstrap_method='residual', n_bootstrap=1000, alpha=0.05,
                      random_seed=None, finite_size_correction=False):
    """
    Compute fractal dimension from box counting results using robust statistical methods.
    
    This function performs the critical step of converting box counting measurements into
    fractal dimension estimates. It uses weighted least squares to address heteroscedasticity
    in log-log scaling data and provides multiple methods for confidence interval estimation,
    including bootstrap methods that don't rely on normality assumptions.
    
    Parameters
    ----------
    sizes : array-like
        Box sizes (scale parameters) used in the box counting analysis
    measures : array-like
        Corresponding measures for each box size:
        - For D0: box counts N(ε)
        - For D1: entropy values H(ε)
        - For D2: correlation sums C(ε) = Σ p_i²
    mode : str, default 'D0'
        Type of dimension to compute:
        - 'D0': Capacity dimension from log10(N) vs log10(ε)
        - 'D1': Information dimension from H vs log2(ε)
        - 'D2': Correlation (mass) dimension from log10(C) vs log10(ε)
    use_weighted_fit : bool, default False
        Whether to use weighted least squares (WLS, weights from box counts)
        instead of ordinary least squares (OLS). WLS emphasises the smallest
        boxes, where pixelation bends the curve.
    use_bootstrap_ci : bool, default True
        Whether to use bootstrap confidence intervals instead of traditional t-based intervals.
        Bootstrap methods are more robust and don't assume normality of residuals.
    bootstrap_method : {'residual'}, default 'residual'
        Residual bootstrap: resamples the fit residuals with the sizes fixed.
        It reflects scatter about the fitted line, not grid-placement
        uncertainty.
    n_bootstrap : int, default 1000
        Number of bootstrap resamples for confidence interval estimation
    alpha : float, default 0.05
        Significance level for confidence intervals (0.05 gives 95% CI)
    random_seed : int, optional
        Random seed for bootstrap reproducibility. If None, uses current random state.
    finite_size_correction : bool, default False
        Add a term linear in box size to the fit, y = slope*x + intercept +
        c*size, absorbing the O(size / L) boundary term of a bounded object of
        extent L (partly filled boxes along its edge). This removes most of
        the finite-size bias on bounded shapes, but it also absorbs other
        curvature (such as pixelation at small sizes) and can then bias D, so
        use it only where the boundary term dominates. The fit is unweighted
        (use_weighted_fit must be False); CIs are residual bootstrap or
        t-based with n - 3 degrees of freedom; `fit` gains c as a third element.

    Returns
    -------
    tuple
        (valid_sizes, valid_measures, d_value, fit, r2, ci_low, ci_high) where:
        - valid_sizes : np.ndarray - Box sizes after filtering out non-positive values
        - valid_measures : np.ndarray - Measures after filtering out non-positive values
        - d_value : float - Computed fractal dimension (-slope of the fit)
        - fit : np.ndarray - Fit parameters [slope, intercept] (and c with finite_size_correction)
        - r2 : float - R-squared value indicating goodness of fit
        - ci_low : float - Lower bound of confidence interval for dimension
        - ci_high : float - Upper bound of confidence interval for dimension
        
    Notes
    -----
    Statistical Methods:
    
    Weighted Least Squares (WLS):
    - For D0: Uses box counts N(ε) as weights, addressing the fact that variance of
      log(N) increases as ε decreases (heteroscedasticity)
    - For D1: Uses inverse entropy values as approximate weights
    - Provides more reliable estimates than OLS for fractal data
    
    Bootstrap Confidence Intervals:
    - Residual bootstrap resamples residuals while keeping x-values fixed
    - More robust than t-based intervals, especially for small samples
    - Doesn't assume normality of residuals or homoscedasticity
    - Provides better coverage probabilities for fractal dimension estimates
    
    The fractal dimension is computed as:
    - D0: -slope of log10(N(ε)) vs log10(ε)
    - D1: -slope of H(ε) vs log2(ε)
    
    Edge Cases:
    - Returns NaN values if insufficient valid data points (< 3 points)
    - Filters out non-positive sizes and measures before fitting
    - Falls back to OLS if WLS matrix inversion fails
    
    Examples
    --------
    >>> sizes = [1, 2, 4, 8, 16, 32]
    >>> counts = [1000, 250, 63, 16, 4, 1]  # Approximate D=2 scaling
    >>> valid_sizes, valid_counts, d_value, fit, r2, ci_low, ci_high = compute_dimension(
    ...     sizes, counts, mode='D0', use_bootstrap_ci=True)
    >>> print(f"Dimension: {d_value:.3f} ± {(ci_high-ci_low)/2:.3f}")
    
    See Also
    --------
    bootstrap_residual : Residual bootstrap implementation
    boxcount : Function that generates the input sizes and measures
    """
    
    if use_bootstrap_ci and bootstrap_method != 'residual':
        raise ValueError("bootstrap_method must be 'residual'")
    sizes = np.array(sizes)
    measures = np.array(measures)
    
    # Filter out non-positive sizes and counts
    valid = (sizes > 0) & (measures > 0)
    valid_sizes = sizes[valid]
    valid_measures = measures[valid]

    if finite_size_correction:
        if use_weighted_fit:
            raise ValueError("finite_size_correction uses an unweighted fit; set use_weighted_fit=False")
        if len(valid_sizes) < 4:
            return np.array([]), np.array([]), np.nan, np.full(3, np.nan), np.nan, np.nan, np.nan
        d_value, fit, r2, ci_low, ci_high = _finite_size_fit(
            valid_sizes, valid_measures, mode, use_bootstrap_ci, n_bootstrap, alpha, random_seed)
        return valid_sizes, valid_measures, d_value, fit, r2, ci_low, ci_high
    
    if len(valid_sizes) > 2 and len(valid_measures) > 2:  # Need at least 3 points for WLS
        if use_weighted_fit:
            # Weighted Least Squares (WLS) approach
            if mode == 'D0':
                # For D0: x = log10(ε), y = log10(N(ε)), w = N(ε)
                x = np.log10(valid_sizes)
                y = np.log10(valid_measures)
                w = valid_measures # Weight proportional to N(ε)
                
                # Weighted least squares: (X^T W X)^{-1} X^T W y
                # where X = [x, ones], W = diag(w)
                X = np.vstack([x, np.ones_like(x)]).T  # Design matrix
                W = np.diag(w)  # Weight matrix
                
                # Compute weighted coefficients
                XtWX = X.T @ W @ X
                XtWy = X.T @ W @ y
                
                try:
                    beta = np.linalg.solve(XtWX, XtWy)
                    slope, intercept = beta
                    fit = np.array([slope, intercept])
                    

                    y_pred = slope * x + intercept
                    
                    residuals = y - y_pred
                    if use_weighted_fit:
                        residuals -= np.average(residuals, weights=w)
                    else:
                        residuals -= residuals.mean()
                        
                    y_mean_weighted = np.sum(w * y) / np.sum(w)  # Weighted mean
                    ss_res = np.sum(w * (y - y_pred)**2)  # Weighted residual sum of squares
                    ss_tot = np.sum(w * (y - y_mean_weighted)**2)  # Weighted total sum of squares
                    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                    
                    # Compute covariance matrix for confidence intervals
                    # Cov(β) = (X^T W X)^{-1} * σ²
                    # For weighted regression, σ² is estimated from weighted residuals
                    
                    n = len(x)   
                    sigma_sq = np.sum(w * residuals**2) / (n - 2)  # Weighted MSE
                    cov = np.linalg.inv(XtWX) * sigma_sq
                    
                except np.linalg.LinAlgError:
                    # Fallback to OLS if WLS fails
                    fit, cov = np.polyfit(x, y, 1, cov=True)
                    r2 = r2_score(y, fit[0] * x + fit[1])
                    
            elif mode == 'D1':
                # For D1: x = log2(ε), y = H(ε), w = N(ε) (need box counts for weights)
                # Since measures are entropy values, we need to approximate weights
                # Use inverse of measures as weights (entropy is roughly proportional to log(N))
                x = np.log2(valid_sizes)
                y = valid_measures
                w = 1.0 / (valid_measures + 1e-10)  # Small constant to avoid division by zero
                
                # Weighted least squares
                X = np.vstack([x, np.ones_like(x)]).T
                W = np.diag(w)
                
                try:
                    XtWX = X.T @ W @ X
                    XtWy = X.T @ W @ y
                    beta = np.linalg.solve(XtWX, XtWy)
                    slope, intercept = beta
                    fit = np.array([slope, intercept])
                    
                    # Compute R² for weighted fit
                    y_pred = slope * x + intercept
                    y_mean_weighted = np.sum(w * y) / np.sum(w)
                    ss_res = np.sum(w * (y - y_pred)**2)
                    ss_tot = np.sum(w * (y - y_mean_weighted)**2)
                    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                    
                    # Compute covariance matrix
                    n = len(x)
                    residuals = y - y_pred
                    if use_weighted_fit:
                        residuals -= np.average(residuals, weights=w)
                    else:
                        residuals -= residuals.mean()
                        
                    sigma_sq = np.sum(w * residuals**2) / (n - 2)
                    cov = np.linalg.inv(XtWX) * sigma_sq
                    
                except np.linalg.LinAlgError:
                    # Fallback to OLS if WLS fails
                    fit, cov = np.polyfit(x, y, 1, cov=True)
                    r2 = r2_score(y, fit[0] * x + fit[1])
                    
            elif mode == 'D2':
                x = np.log10(valid_sizes)
                y = np.log10(valid_measures)
                w = np.ones_like(x)
                
                X = np.vstack([x, np.ones_like(x)]).T
                W = np.diag(w)
                
                try:
                    XtWX = X.T @ W @ X
                    XtWy = X.T @ W @ y
                    beta = np.linalg.solve(XtWX, XtWy)
                    slope, intercept = beta
                    fit = np.array([slope, intercept])
                    
                    y_pred = slope * x + intercept
                    y_mean = np.sum(w * y) / np.sum(w)
                    ss_res = np.sum(w * (y - y_pred)**2)
                    ss_tot = np.sum(w * (y - y_mean)**2)
                    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                    
                    n = len(x)
                    residuals = y - y_pred
                    if use_weighted_fit:
                        residuals -= np.average(residuals, weights=w)
                    else:
                        residuals -= residuals.mean()
                    sigma_sq = np.sum(w * residuals**2) / (n - 2)
                    cov = np.linalg.inv(XtWX) * sigma_sq
                except np.linalg.LinAlgError:
                    fit, cov = np.polyfit(x, y, 1, cov=True)
                    r2 = r2_score(y, fit[0] * x + fit[1])
            else:
                raise ValueError(f"Invalid mode: {mode}. Use 'D0', 'D1', or 'D2'")
        else:
            # Original OLS approach (for comparison)
            if mode == 'D0':
                fit, cov = np.polyfit(np.log10(valid_sizes), np.log10(valid_measures), 1, cov=True)
                r2 = r2_score(np.log10(valid_measures), fit[0] * np.log10(valid_sizes) + fit[1])
            elif mode == 'D1':
                fit, cov = np.polyfit(np.log2(valid_sizes), valid_measures, 1, cov=True)
                r2 = r2_score(valid_measures, fit[0] * np.log2(valid_sizes) + fit[1])
            elif mode == 'D2':
                fit, cov = np.polyfit(np.log10(valid_sizes), np.log10(valid_measures), 1, cov=True)
                r2 = r2_score(np.log10(valid_measures), fit[0] * np.log10(valid_sizes) + fit[1])
            else:
                raise ValueError(f"Invalid mode: {mode}. Use 'D0', 'D1', or 'D2'")
        
        d_value = fit[0] if mode == 'D2' else -fit[0]

        # --- Compute confidence intervals ---
        if use_bootstrap_ci and bootstrap_method == 'residual':
            # Residual Bootstrap Confidence Intervals
            _, ci_low, ci_high = bootstrap_residual(
                valid_sizes, valid_measures, mode=mode, 
                n_bootstrap=n_bootstrap, alpha=alpha, 
                use_weighted_fit=use_weighted_fit, random_seed=random_seed
            )
            
        else:
            # Traditional t-based confidence intervals
            # 1) Number of points and degrees of freedom
            N = len(valid_sizes)
            dof = N - 2  # for a linear fit with two parameters

            # 2) Critical t-value
            t_crit = t.ppf(1 - alpha/2, dof)  # two-sided

            # 3) Standard errors for slope (fit[0]) and intercept (fit[1])
            slope_se = np.sqrt(cov[0, 0])
            intercept_se = np.sqrt(cov[1, 1])

            # 4) Confidence intervals
            slope_ci = (fit[0] - t_crit * slope_se, fit[0] + t_crit * slope_se)
            #intercept_ci = (fit[1] - t_crit * intercept_se, fit[1] + t_crit * intercept_se)

            # 5) If you want the CI for d_value = -slope, just flip signs and ensure lower value comes first
            if mode in ('D0', 'D1'):
                ci_low =  min(-slope_ci[1], -slope_ci[0])
                ci_high = max(-slope_ci[1], -slope_ci[0])
            else:
                ci_low, ci_high = slope_ci
    
    else:
        # Handle cases with insufficient data
        valid_sizes = np.array([])
        valid_measures = np.array([])
        d_value = np.nan
        fit = np.array([np.nan, np.nan])
        r2 = np.nan
        ci_low = np.nan
        ci_high = np.nan
    
    return valid_sizes, valid_measures, d_value, fit, r2, ci_low, ci_high


def _finite_size_fit(sizes, measures, mode, use_bootstrap_ci, n_bootstrap, alpha, random_seed):
    """Least-squares fit of y = slope * x + intercept + c * size (see compute_dimension)."""
    sizes = sizes.astype(np.float64)
    x = np.log2(sizes) if mode == 'D1' else np.log10(sizes)
    y = measures.astype(np.float64) if mode == 'D1' else np.log10(measures)
    X = np.column_stack([x, np.ones_like(x), sizes])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    r2 = 1.0 - (resid @ resid) / np.sum((y - y.mean()) ** 2)
    sign = 1.0 if mode == 'D2' else -1.0
    if use_bootstrap_ci:
        rng = np.random.default_rng(random_seed)
        fitted = X @ beta
        slopes = np.array([np.linalg.lstsq(X, fitted + rng.choice(resid, resid.size), rcond=None)[0][0]
                           for _ in range(n_bootstrap)])
        ci_low, ci_high = np.quantile(sign * slopes, [alpha / 2, 1 - alpha / 2])
    else:
        dof = len(y) - 3
        cov = np.linalg.inv(X.T @ X) * (resid @ resid) / dof
        half = t.ppf(1 - alpha / 2, dof) * np.sqrt(cov[0, 0])
        ci_low, ci_high = sign * beta[0] - half, sign * beta[0] + half
    return sign * beta[0], beta, r2, float(ci_low), float(ci_high)


def bootstrap_residual(
        sizes,
        measures,
        mode: str = "D0",
        n_bootstrap: int = 1000,
        alpha: float = 0.05,
        use_weighted_fit: bool = False,
        random_seed: Optional[int] = None,
        studentized: bool = True,
    ):
    """
    Compute bootstrap confidence intervals for fractal dimensions using residual resampling.
    
    The residual bootstrap is a powerful non-parametric method for estimating confidence
    intervals in regression problems. It's particularly well-suited for fractal dimension
    estimation because it doesn't assume normality of residuals or homoscedasticity, which
    are often violated in log-log scaling data. This method preserves the structure of the
    regression relationship while accounting for uncertainty in the residuals.
    
    Parameters
    ----------
    sizes : array-like
        Box sizes ε used in the scaling analysis
    measures : array-like
        Corresponding measures (box counts N for D0, entropy values H for D1)
    mode : str, default "D0"
        Type of dimension analysis:
        - "D0": Capacity dimension using log10(N) vs log10(ε)
        - "D1": Information dimension using H vs log2(ε)
        - "D2": Correlation dimension using log10(C) vs log10(ε)
    n_bootstrap : int, default 1000
        Number of bootstrap resamples. More resamples give more precise confidence
        intervals but increase computation time.
    alpha : float, default 0.05
        Significance level for confidence intervals. Default 0.05 gives 95% CI.
    use_weighted_fit : bool, default False
        Whether to use weighted least squares (recommended) or ordinary least squares.
        WLS addresses heteroscedasticity common in fractal scaling data.
    random_seed : int, optional
        Random seed for reproducible bootstrap results. If None, uses current random state.
    studentized : bool, default True
        Whether to use studentized (t-type) confidence intervals. If True, uses the
        bootstrap distribution of t-statistics; if False, uses percentile method.
        Studentized intervals generally have better coverage properties.
        
    Returns
    -------
    tuple
        (d_hat, ci_low, ci_high) where:
        - d_hat : float - Point estimate of fractal dimension
        - ci_low : float - Lower bound of confidence interval
        - ci_high : float - Upper bound of confidence interval
        
    Notes
    -----
    Theory and Method:
    
    The residual bootstrap works by:
    1. Fitting the original regression model to get fitted values and residuals
    2. Resampling residuals with replacement to create new datasets
    3. Adding resampled residuals to fitted values: y* = ŷ + ε*
    4. Refitting the model to each bootstrap sample
    5. Computing confidence intervals from the bootstrap distribution
    
    Advantages over traditional t-based confidence intervals:
    - Doesn't assume normality of residuals
    - Doesn't assume homoscedasticity (constant variance)
    - More robust for small sample sizes
    - Better coverage probabilities for non-normal data
    - Naturally handles weighted regression
    
    Studentized vs Percentile Bootstrap:
    - Studentized: Uses bootstrap distribution of t-statistics, generally more accurate
    - Percentile: Uses direct percentiles of bootstrap estimates, simpler but less robust
    
    The method is particularly important for fractal analysis because:
    - Log-log scaling data often violates normality assumptions
    - Measurement errors can be heteroscedastic across scales
    - Sample sizes are often small (10-50 data points)
    - Traditional confidence intervals may be unreliable
    
    Examples
    --------
    >>> sizes = [1, 2, 4, 8, 16, 32]
    >>> counts = [1000, 250, 63, 16, 4, 1]
    >>> d_est, ci_low, ci_high = bootstrap_residual(sizes, counts, mode="D0", n_bootstrap=1000)
    >>> print(f"D0 = {d_est:.3f} [{ci_low:.3f}, {ci_high:.3f}]")
    
    See Also
    --------
    compute_dimension : Main function that calls this for bootstrap CI
    """
    rng = np.random.default_rng(random_seed)

    sizes = np.asarray(sizes, dtype=float)
    measures = np.asarray(measures, dtype=float)

    # Prepare x, y and weights for the chosen mode
    if mode == "D0":
        x = np.log10(sizes)
        y = np.log10(measures)
        w = measures if use_weighted_fit else np.ones_like(x)
    elif mode == "D1":
        x = np.log2(sizes)
        y = measures
        w = 1.0 / (measures + 1e-10) if use_weighted_fit else np.ones_like(x)
    elif mode == "D2":
        x = np.log10(sizes)
        y = np.log10(measures)
        w = np.ones_like(x)
    else:
        raise ValueError("mode must be 'D0', 'D1', or 'D2'")

    # Small jitter to avoid singular XtWX if duplicate x values exist
    x = x + 1e-12 * rng.standard_normal(x.shape)

    X = np.column_stack((x, np.ones_like(x)))          # design matrix

    def _wls(Xmat, yvec, weight):
        """Return beta, residuals, cov, sigma² in fast diagonal-weight form."""
        WX = weight[:, None] * Xmat                    # (n,2)
        XtWX = Xmat.T @ WX
        XtWy = Xmat.T @ (weight * yvec)
        beta = np.linalg.solve(XtWX, XtWy)             # slope, intercept
        resid = yvec - Xmat @ beta
        # Unbiased sigma² under 'known weights' assumption
        sigma2 = np.sum(weight * resid**2) / (len(yvec) - 2)
        cov = np.linalg.inv(XtWX) * sigma2
        return beta, resid, cov, sigma2

    # Fit original model
    if use_weighted_fit:
        beta_hat, resid_hat, cov_hat, sigma2_hat = _wls(X, y, w)
    else:
        beta_hat = np.polyfit(x, y, 1)
        resid_hat = y - (beta_hat[0] * x + beta_hat[1])
        sigma2_hat = resid_hat.var(ddof=2)
        # OLS covariance via (XᵀX)⁻¹ σ²
        cov_hat = np.linalg.inv(X.T @ X) * sigma2_hat

    slope_hat, intercept_hat = beta_hat
    se_hat = np.sqrt(cov_hat[0, 0])                    # s.e. of slope
    y_hat = X @ beta_hat

    if mode in ("D0", "D1"):
        sign = -1.0
    else:  # D2 or other positive-slope modes
        sign = 1.0

    d_hat = sign * slope_hat

    # Bootstrap loop
    slopes   = np.empty(n_bootstrap)
    t_stats  = np.empty(n_bootstrap) if studentized else None

    for b in range(n_bootstrap):
        # Resample residuals with replacement
        resampled = rng.choice(resid_hat, size=resid_hat.size, replace=True)
        y_star = y_hat + resampled

        try:
            if use_weighted_fit:
                beta_b, _, cov_b, _ = _wls(X, y_star, w)
            else:
                beta_b = np.polyfit(x, y_star, 1)
                cov_b  = np.linalg.inv(X.T @ X) * \
                         np.sum((y_star - X @ beta_b)**2) / (len(y_star) - 2)
        except np.linalg.LinAlgError:                  # rare singular fallback
            beta_b = np.polyfit(x + 1e-10, y_star, 1)
            cov_b  = np.linalg.inv(X.T @ X) * \
                     np.sum((y_star - X @ beta_b)**2) / (len(y_star) - 2)

        slope_b = beta_b[0]
        se_b = np.sqrt(cov_b[0, 0])

        slopes[b] = slope_b
        if studentized:
            t_stats[b] = (slope_b - slope_hat) / se_b

    # Compute confidence intervals
    if studentized:
        # Studentized bootstrap confidence intervals
        q_low, q_high = np.quantile(t_stats, [1 - alpha/2, alpha/2])
        slope_low  = slope_hat - q_low  * se_hat
        slope_high = slope_hat - q_high * se_hat
    else:
        # Percentile bootstrap confidence intervals
        slope_low, slope_high = np.percentile(slopes, [100*(alpha/2),
                                                       100*(1-alpha/2)])

    if mode in ("D0", "D1"):
        ci_low = -slope_high
        ci_high = -slope_low
    else:
        ci_low, ci_high = slope_low, slope_high

    return d_hat, ci_low, ci_high

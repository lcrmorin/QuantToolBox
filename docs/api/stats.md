# `quanttoolbox.stats`

## `stats.distributions`

!!! info "Python alternatives"
    Standard distributions use SciPy with explicit parameter conventions. Bates
    CDF/PDF calculations use `scipy.stats.irwinhall(n, scale=1/n)`; Poisson-binomial
    probabilities use `scipy.stats.poisson_binom`. Order-statistic CDF calculations
    use `scipy.stats.binom.sf`, while the quantile helper searches a supplied grid.
    Inverse-Gaussian functions use `invgauss` with shape `mu/lam` and scale `lam`.
    Lognormal functions use normal CDF/log-density kernels in log coordinates,
    avoiding the need to form a potentially overflowing `exp(mu)`.
    GQF approximations, Azzalini's skew-t and Hinkley's normal-ratio formulas remain
    local. See [Library alternatives](../library_alternatives.md) for the comparison.

::: quanttoolbox.stats.distributions

### Examples

??? example "Pinball-loss quantile estimation vs. sample and true quantiles — ects/quantile1.py"
    ```python
    --8<-- "examples/ects/quantile1.py"
    ```

## `stats.dose_response`

!!! info "Python alternatives"
    **Keep** — `scipy` has no dose-response-curve module. These are small, closed-form sigmoidal curves (log-logistic, log-normal, Weibull, and two "hormetic" variants) used in toxicology/ecotoxicology; no general-purpose equivalent found.

::: quanttoolbox.stats.dose_response

## `stats.multivariate`

!!! info "Python alternatives"
    `bvn_cdf` and `bvt_cdf` wrap SciPy probabilities with explicit bivariate arguments `(x, y, rho[, nu])`. Use SciPy directly for its general multivariate interfaces. The toolbox delegates integration to SciPy rather than maintaining a separate Genz integrator.

::: quanttoolbox.stats.multivariate

## `stats.moments`

!!! info "Python alternatives"
    Skewness and raw kurtosis delegate to SciPy with column-wise NaN omission and
    no bias correction. Rolling volatility uses pandas with the toolbox's window,
    missing-value and output-alignment conventions. Rolling correlation remains
    local: direct pandas correlation lost translation invariance in the recorded
    high-offset comparison. Its `method=2` also computes returns within each window.
    Active share, concentration and asynchronous/weekly covariance retain their
    portfolio-specific calculations.

::: quanttoolbox.stats.moments

### Examples

??? example "Black-Litterman view sensitivity across five scenarios — rpb/test_bl2.py"
    ```python
    --8<-- "examples/rpb/test_bl2.py"
    ```

??? example "Equal risk contribution and box-constrained risk budgeting — rpb/test_box1.py"
    ```python
    --8<-- "examples/rpb/test_box1.py"
    ```

??? example "Mean-variance frontier: risk-aversion, return, and volatility targets — rpb/test_mvo2.py"
    ```python
    --8<-- "examples/rpb/test_mvo2.py"
    ```

??? example "Mean-variance optimization plus ridge/lasso-penalized portfolios — rpb/test_lasso1.py"
    ```python
    --8<-- "examples/rpb/test_lasso1.py"
    ```

??? example "Minimum-variance portfolio under general linear constraints — rpb/test_minvar2.py"
    ```python
    --8<-- "examples/rpb/test_minvar2.py"
    ```

??? example "Mixed ridge+lasso penalties toward two different target vectors — rpb/test_lasso5.py"
    ```python
    --8<-- "examples/rpb/test_lasso5.py"
    ```

??? example "Ridge, lasso, and mixed-norm penalized portfolios — rpb/test_lasso3.py"
    ```python
    --8<-- "examples/rpb/test_lasso3.py"
    ```

??? example "Risk budgeting toward unequal target budgets — rpb/test_erc3.py"
    ```python
    --8<-- "examples/rpb/test_erc3.py"
    ```

??? example "Risk contribution decomposition and equal-budget risk budgeting — rpb/test_erc2.py"
    ```python
    --8<-- "examples/rpb/test_erc2.py"
    ```

## `stats.regression.ols`

!!! info "Python alternatives"
    **Hybrid**: `statsmodels.OLS`/`WLS` offers a broader regression interface and diagnostics. This module provides compact OLS, centering/standardization, conditional-normal regression and PCA helpers. The `restriction=(RR, r)` parameterization belongs to [`econometrics.estimation.ols_estimation`](econometrics.md), not to this module's `ols` function.

::: quanttoolbox.stats.regression.ols

`ols` adds no intercept automatically. It returns a stable minimum-norm fit and
records `rank`, `nobs_valid` and `df_residual`; `nobs` still counts original input
rows, including those omitted for NaNs. Residual variance uses
`SSE / (nobs_valid - rank)`, replacing the former centered residual sample
variance with divisor `nobs_valid - 1`. Full-column-rank fits with positive
residual degrees of freedom have homoskedastic coefficient covariance.
Rank-deficient or saturated fits retain coefficients/predictions but report
NaN covariance and standard errors. Weighted or restricted fitting uses the
separate econometrics API, which requires an identified free design.

### Examples

??? example "Elastic-net regression path — stats/elasticnet1.py"
    ```python
    --8<-- "examples/stats/elasticnet1.py"
    ```

??? example "Lasso path with R-squared, degrees of freedom, and complexity — stats/lasso1.py"
    ```python
    --8<-- "examples/stats/lasso1.py"
    ```

??? example "Norm-budget (tau-targeted) ridge regression vs. fixed-lambda ridge — stats/ridge2.py"
    ```python
    --8<-- "examples/stats/ridge2.py"
    ```

??? example "Penalized-form lasso path via coordinate descent — stats/lasso2.py"
    ```python
    --8<-- "examples/stats/lasso2.py"
    ```

??? example "Principal component analysis of a 3-asset correlation matrix — stats/pca1.py"
    ```python
    --8<-- "examples/stats/pca1.py"
    ```

## `stats.regression.ridge`

!!! info "Python alternatives"
    `ridge` reuses one SVD across the penalty grid and returns effective
    degrees of freedom as well as coefficients. Zero penalty gives the
    minimum-norm fit for redundant predictors. `ridge_tau_targeted` keeps
    the separate nearest-grid norm-budget interface. Use
    `sklearn.linear_model.Ridge`/`RidgeCV` directly when estimator pipelines,
    cross-validation or sparse designs are needed.

::: quanttoolbox.stats.regression.ridge

### Examples

??? example "Norm-budget (tau-targeted) ridge regression vs. fixed-lambda ridge — stats/ridge2.py"
    ```python
    --8<-- "examples/stats/ridge2.py"
    ```

## `stats.regression.lasso`

!!! info "General fitting and teaching algorithms"
    Use `lasso_fit`, `elastic_net_fit`, or
    `lasso_regularization_path(..., backend="sklearn")` for ordinary penalized
    regression. Follow the [development installation](../index.md#installation)
    with the `sklearn` extra; these APIs are not in the older PyPI release.
    They use scikit-learn with `alpha=lambda_/n`, no automatic intercept,
    and no implicit standardization. Elastic net's toolbox `alpha` is
    sklearn's `l1_ratio`; its pure-ridge endpoint uses the shared SVD solver.
    The sklearn Lasso path reuses fits from stronger to weaker penalties,
    then restores the requested order and duplicates. Its default remains
    `backend="ccd"` for compatibility. `lasso_ccd`, `lasso_admm` and `elastic_net_ccd` retain
    their explicit algorithms and iteration histories for teaching;
    `lasso_tau_constrained` retains the separate L1-budget contract.

::: quanttoolbox.stats.regression.lasso

### Examples

??? example "Elastic-net mixing parameters — stats/elasticnet1.py"
    ```python
    --8<-- "examples/stats/elasticnet1.py"
    ```

??? example "Lasso path with R-squared, degrees of freedom, and complexity — stats/lasso1.py"
    ```python
    --8<-- "examples/stats/lasso1.py"
    ```

??? example "Penalized-form lasso path via coordinate descent — stats/lasso2.py"
    ```python
    --8<-- "examples/stats/lasso2.py"
    ```

## `stats.regression.kernel`

!!! info "Python alternatives"
    **Hybrid**: `statsmodels.nonparametric.KernelReg` supports automatic bandwidth selection via cross-validation and both local-constant/local-linear estimators. Switch for general use; use this module when its specific bandwidth formula is required.

::: quanttoolbox.stats.regression.kernel

### Examples

??? example "Gaussian kernel density of two correlated series — stats/kernel1.py"
    ```python
    --8<-- "examples/stats/kernel1.py"
    ```

??? example "Kernel mean and quantile regression vs. true population curves — stats/qreg2.py"
    ```python
    --8<-- "examples/stats/qreg2.py"
    ```

## `stats.regression.quantile`

!!! info "Python alternatives"
    **Switch** to `statsmodels.regression.quantile_regression.QuantReg` or `sklearn.linear_model.QuantileRegressor` for general fitting. This module uses `scipy.optimize.linprog`. Use the toolbox implementation when the LP slack-variable outputs (`u`, `v`) are needed.

::: quanttoolbox.stats.regression.quantile

### Examples

??? example "Linear quantile regression at nine quantile levels — stats/qreg1.py"
    ```python
    --8<-- "examples/stats/qreg1.py"
    ```

??? example "Monte Carlo OLS vs. LAD regression under heteroskedastic noise — ects/quantile2.py"
    ```python
    --8<-- "examples/ects/quantile2.py"
    ```

??? example "OLS, LAD, quantile, and SVM regression compared — svm/svm6.py"
    ```python
    --8<-- "examples/svm/svm6.py"
    ```

??? example "OLS, median, LAD, and Huber regression compared — ects/robust2.py"
    ```python
    --8<-- "examples/ects/robust2.py"
    ```

??? example "OLS/median/LAD plus quantile regression via IRLS and exact LP — ects/robust3.py"
    ```python
    --8<-- "examples/ects/robust3.py"
    ```

??? example "OLS/SVM-LS and quantile/SVM-epsilon regression on synthetic data — svm/svm8.py"
    ```python
    --8<-- "examples/svm/svm8.py"
    ```

## `stats.scoring`

Score transformations and aggregation, including quantile, standardized and
beta-based scores. The functions state their scaling and aggregation order;
choosing a transformation is part of the scoring model.

::: quanttoolbox.stats.scoring

## `stats.regression.robust`

!!! info "Python alternatives"
    **Hybrid**: `statsmodels.robust.robust_linear_model.RLM` covers Huber, Tukey biweight, Andrew's wave, Hampel, and trimmed-mean M-estimators via IRLS — a superset of this module's Huber implementation. It does *not* cover LAD or quantile M-estimation directly (though `QuantReg(q=0.5)` is exactly LAD). Use RLM for general M-estimation; keep `lad_regression`/`quantile_m_regression`/`inverse_quantile_m_regression` for those specific losses.

::: quanttoolbox.stats.regression.robust

### Examples

??? example "OLS, LAD, quantile, and SVM regression compared — svm/svm6.py"
    ```python
    --8<-- "examples/svm/svm6.py"
    ```

??? example "OLS, median, LAD, and Huber regression compared — ects/robust2.py"
    ```python
    --8<-- "examples/ects/robust2.py"
    ```

??? example "OLS/median/LAD plus quantile regression via IRLS and exact LP — ects/robust3.py"
    ```python
    --8<-- "examples/ects/robust3.py"
    ```

??? example "OLS/SVM-LS and quantile/SVM-epsilon regression on synthetic data — svm/svm8.py"
    ```python
    --8<-- "examples/svm/svm8.py"
    ```

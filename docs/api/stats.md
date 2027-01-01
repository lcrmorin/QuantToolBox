# `quanttoolbox.stats`

## `stats.distributions`

| Quantity | Parameter or calculation |
|---|---|
| Mean of `n` independent uniform draws on [0, 1] | The Bates CDF and PDF use `scipy.stats.irwinhall(n, scale=1/n)`. |
| Count of independent successes with unequal probabilities | Pass one probability per trial to the Poisson-binomial functions. |
| Order statistic | The CDF uses a binomial survival probability. The quantile search is limited to the supplied grid. |
| Inverse Gaussian | SciPy's `invgauss` takes shape `mu/lam` and scale `lam`. |
| Lognormal | The normal CDF and log density are evaluated in log coordinates to avoid overflow in `exp(mu)`. |

The module also includes approximations for Gaussian quadratic forms,
Azzalini's skew-t distribution and Hinkley's normal-ratio formulas.
See [how to match distribution parameters](../library_interoperability.md#positive-distributions-keep-parameter-conventions).

::: quanttoolbox.stats.distributions

<a id="examples"></a>

### Sample and population quantiles

??? example "Quantiles as asymmetric-loss minimizers — ects/quantile1.py"
    ```python
    --8<-- "examples/ects/quantile1.py"
    ```

## `stats.dose_response`

Evaluate a log-logistic, log-normal or Weibull response at a given dose.
The hormetic curves allow an initial response in the opposite direction.

::: quanttoolbox.stats.dose_response

## `stats.multivariate`

`bvn_cdf(x, y, rho)` and `bvt_cdf(x, y, rho, nu)` return joint lower-tail
probabilities. The Student-t calculation also requires degrees of freedom `nu`.

::: quanttoolbox.stats.multivariate

<a id="examples_1"></a>

## `stats.moments`

For volatilities of 10% and 20% and a correlation of 0.3, the covariance
is `0.10 * 0.20 * 0.3 = 0.006`.

```python
import numpy as np
from quanttoolbox.stats.moments import corr_to_cov

sigma = np.array([0.10, 0.20])
rho = np.array([[1.0, 0.3], [0.3, 1.0]])
cov = corr_to_cov(sigma, rho)
print(cov)
```

`skewness` and `kurtosis` omit NaNs separately in each column and use
`bias=True`, without a finite-sample bias correction. Kurtosis is raw
(`fisher=False`), so a normal distribution has kurtosis 3.

For `rolling_correlation`, `method=1` converts prices to returns before
forming windows. With `method=2` the conversion happens inside each window.
See [window alignment and missing pairs](../library_interoperability.md#rolling-statistics-match-windows-and-missing-pairs)
or [use a covariance matrix to allocate capital](portfolio.md).

### How much active share can the weights reach?

Active share is half the sum of absolute differences from the benchmark.
The four caps below allow a greedy allocation to reach 60%. A different
allocation reaches 65% under exactly the same caps.

```python
from quanttoolbox.stats.moments import active_share_greedy, active_share_upper_bound

benchmark = [0.40, 0.30, 0.20, 0.10]
caps = [0.40, 0.65, 0.25, 0.70]
candidate, _, feasible = active_share_greedy(benchmark, x_plus=caps)
maximum, weights, status = active_share_upper_bound(benchmark, x_plus=caps)
assert feasible == status == 1
print(f"Greedy {candidate:.0%}, maximum {maximum:.0%}")
```

The greedy method fills positions in order of distance from their bounds.
Its success code means that the weights are feasible. The second method
uses SciPy's mixed-integer solver to choose the overweight positions and
checks the reconstructed portfolio against the solver's bound. Use its
result only when `status == 1`. A status of `-1` means the bounds exclude
full investment. A status of `0` means the maximum could not be verified.

::: quanttoolbox.stats.moments

## `stats.regression.ols`

Supply a constant column if the model needs an intercept. `ols` returns a
minimum-norm fit. `nobs` counts every input row, while `nobs_valid` excludes
rows omitted for NaNs. The residual degrees of freedom are
`df_residual = nobs_valid - rank`. Residual variance is `SSE / df_residual`
when this divisor is positive.

A full-column-rank fit with positive residual degrees of freedom gives
homoskedastic coefficient covariance. A rank-deficient or saturated fit
still gives coefficients and predictions, with NaN covariance and standard
errors. For weights or linear restrictions, see
[`ols_estimation`](econometrics.md#restricted-estimation).

::: quanttoolbox.stats.regression.ols

<a id="examples_2"></a>

### Principal components

??? example "Explained variance with correlated variables — stats/pca1.py"
    ```python
    --8<-- "examples/stats/pca1.py"
    ```

## `stats.regression.ridge`

<a id="ridge-grid"></a>

### Selecting a penalty by coefficient norm

`ridge` reuses one singular value decomposition across the penalty grid.
It returns coefficients, effective degrees of freedom and their reciprocal
in the requested order. Zero penalty gives the minimum-norm fit. Supply
the design matrix at the desired scale, including any intercept column.

`ridge_tau_targeted` selects the grid point whose **squared** coefficient
norm is closest to the target. Ties select the first supplied penalty.
A coarse grid can miss the target on either side. See the
[penalty comparison](../examples/regression.md) and
[matching conventions across libraries](../library_interoperability.md#match-the-statistical-model-before-the-function-name).

::: quanttoolbox.stats.regression.ridge

<a id="examples_3"></a>

### A ridge path

??? example "Selecting ridge shrinkage by coefficient norm — stats/ridge2.py"
    ```python
    --8<-- "examples/stats/ridge2.py"
    ```

## `stats.regression.lasso`

For ordinary penalized fits, use `lasso_fit`, `elastic_net_fit` or
`lasso_regularization_path(..., backend="sklearn")` with the
[`sklearn` extra](../index.md#installation). These calls pass
`alpha=lambda_/n` to scikit-learn, with no automatic intercept or
standardization. The toolbox's elastic-net `alpha` is scikit-learn's
`l1_ratio`. The pure ridge endpoint uses the shared SVD solver.

The scikit-learn path works from stronger to weaker penalties and restores
the requested order, including duplicates. The path defaults to
`backend="ccd"`. To inspect iteration histories, use `lasso_ccd`,
`lasso_admm` or `elastic_net_ccd`. For a bound on the L1 norm, use
`lasso_tau_constrained`.

::: quanttoolbox.stats.regression.lasso

<a id="examples_4"></a>

### Penalties and coefficient paths

??? example "A Lasso coefficient path — stats/lasso1.py"
    ```python
    --8<-- "examples/stats/lasso1.py"
    ```

??? example "Lasso versus unpenalized least squares — stats/lasso2.py"
    ```python
    --8<-- "examples/stats/lasso2.py"
    ```

??? example "Mixing L1 and L2 penalties — stats/elasticnet1.py"
    ```python
    --8<-- "examples/stats/elasticnet1.py"
    ```

## `stats.regression.kernel`

`kernel_density` returns the density, CDF and bandwidth for each column.
The default bandwidth is `1.364 * std * n**(-0.2)`, using the sample
standard deviation and the number of non-missing observations in the column.
Conditional means use local polynomial weighted least squares. Conditional
quantiles use a weighted linear program.

::: quanttoolbox.stats.regression.kernel

<a id="examples_5"></a>

### Local estimates

??? example "Bandwidth and marginal density estimates — stats/kernel1.py"
    ```python
    --8<-- "examples/stats/kernel1.py"
    ```

??? example "Local polynomial quantile curves — stats/qreg2.py"
    ```python
    --8<-- "examples/stats/qreg2.py"
    ```

## `stats.regression.quantile`

`quantile_regression` fits each level separately by linear programming.
Along with the coefficients, it returns nonnegative slack variables `u`
and `v`. Their difference equals the residual, multiplied by the row weight
when weights are supplied. A level of 0.5 minimizes absolute error.

::: quanttoolbox.stats.regression.quantile

<a id="examples_6"></a>

### Conditional quantiles

??? example "Conditional quantiles versus conditional means — stats/qreg1.py"
    ```python
    --8<-- "examples/stats/qreg1.py"
    ```

??? example "Monte Carlo comparison of OLS and LAD — ects/quantile2.py"
    ```python
    --8<-- "examples/ects/quantile2.py"
    ```

## `stats.regression.robust`

Huber loss is quadratic up to an absolute residual of `c` and linear
beyond it. Express `c` in the same units as the response. The
[robust regression example](../examples/robust_regression.md) shows the
effect on the fitted coefficients. For absolute or asymmetric loss, compare the
iterative fit with the [quantile linear program](#statsregressionquantile).

::: quanttoolbox.stats.regression.robust

<a id="examples_7"></a>

### Comparing loss functions

??? example "OLS, median, LAD, and Huber regression — ects/robust2.py"
    ```python
    --8<-- "examples/ects/robust2.py"
    ```

??? example "Iterative and exact quantile regression — ects/robust3.py"
    ```python
    --8<-- "examples/ects/robust3.py"
    ```

## `stats.scoring`

`qscore` scales ranks by `1 / (n + 1)` before applying `scaling`.
`zscore` uses the population standard deviation. `bz_score` maps that
standardized value through the normal CDF and then the beta quantile
function. `aggregate` takes the weighted sum of two scores, so the order
of transformation and aggregation matters.

::: quanttoolbox.stats.scoring

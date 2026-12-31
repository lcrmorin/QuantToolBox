# Using standard libraries alongside the toolbox

Use the toolbox for its financial conventions and specialized models. Use
scikit-learn directly when you need preprocessing, cross-validation or a prediction
pipeline, and statsmodels for ordinary VAR forecasting and diagnostics. The examples
below show where results agree and where an apparently similar call means something
different. Explicit CCD, ADMM and primal/dual algorithms remain available for teaching.

## Learning the methods and applying them

The [HSF technical pre-course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/PRECOURSE.md)
combines methods, algorithm explanations and worked library examples in each
lesson. The [main course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/INDEX.md#main-hsf-course)
applies those techniques to financial and environmental questions. Its lessons
use named parts for related applications and end with review exercises and
suggested answers.

[Regularization](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/00a_linear_models.ipynb#regularization)
connects coefficient paths and CCD/ADMM convergence to model selection.
[Classification](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/15d_svm_margins_and_duality.ipynb)
connects logistic probabilities and SVM margins to a held-out evaluation.
The recipes below focus on matching conventions between library calls.

## Running the recipes

Install the source checkout with `python -m pip install -e ".[sklearn,viz]"`.
Run the Python blocks in page order. All inputs are small synthetic examples;
the checks compare implementations, not forecasting performance on real data.

```python
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

checks = {}
rng = np.random.default_rng(20261221)
```

## Match the statistical model before the function name

| Choice | Toolbox convention | Standard-library use |
|---|---|---|
| Lasso penalty | Half the residual sum of squares plus `lambda_ * sum(abs(beta))` | sklearn uses a mean loss: set `alpha=lambda_/n_train`. |
| Intercept and scaling | `lasso_fit` adds neither | Fit preprocessing on the training rows. sklearn estimators usually fit an intercept by default. |
| ElasticNet penalty | `lambda_` is the overall penalty; the toolbox mixing parameter is `alpha` | sklearn names these `alpha=lambda_/n_train` and `l1_ratio`, respectively. Pure ridge and zero-penalty limits need their own solver. |
| Ridge outputs | Coefficients, effective degrees of freedom and a complexity summary; a separate helper targets an L2 budget | sklearn `Ridge` provides an estimator interface. Its coefficient fit is a useful reference, but it does not supply the same result tuple or budget search. |
| Missing regression values | General-use toolbox fits reject nonfinite inputs | Choose rejection or imputation explicitly; put learned imputation inside a training pipeline. |
| Convergence | A failed library-backed toolbox fit raises `RuntimeError` | sklearn can issue `ConvergenceWarning`; treat it as an error when comparing fits. |
| Data order | Toolbox regression calls take `(y, x, ...)` | sklearn and statsmodels generally take `(X, y)` or use different model constructors. |

An equal penalty number is not necessarily an equal penalty. Standardizing columns
also changes what a coefficient penalty means. These choices must match before
comparing coefficients or objectives.

## A training pipeline and a toolbox fit

The pipeline owns preprocessing and prediction. The toolbox comparison uses that
same training transformation and centers the response explicitly.

```python
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from quanttoolbox.stats.regression.lasso import lasso_fit

x = rng.normal(size=(180, 4)) * [1.0, 10.0, 0.2, 3.0] + [4.0, 0.0, 10.0, -5.0]
y = x @ [0.5, 0.1, -2.0, 0.0] + 7.0 + rng.normal(scale=0.1, size=len(x))
x_train, x_test = x[:120], x[120:]
y_train, y_test = y[:120], y[120:]

pipeline = make_pipeline(
    StandardScaler(), Lasso(alpha=0.03, tol=1e-10, max_iter=10000)
)
pipeline.fit(x_train, y_train)
scaler = pipeline.named_steps["standardscaler"]
local = lasso_fit(
    y_train - y_train.mean(), scaler.transform(x_train),
    lambda_=0.03 * len(y_train), tol=1e-10,
)
local_predictions = scaler.transform(x_test) @ local.beta + y_train.mean()
assert_allclose(local_predictions, pipeline.predict(x_test), atol=1e-8)
checks["pipeline_prediction_difference"] = float(
    np.max(np.abs(local_predictions - pipeline.predict(x_test)))
)
```

For ordered observations, fit the entire pipeline separately inside each training
fold. The example uses a one-row gap between training and validation. A real study
needs a gap and split design appropriate to its forecast horizon and information
availability. The held-out test rows above are not used in parameter selection.

```python
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

search = GridSearchCV(
    pipeline,
    {"lasso__alpha": [0.01, 0.03, 0.1]},
    cv=TimeSeriesSplit(n_splits=4, gap=1),
    scoring="neg_mean_squared_error",
    error_score="raise",
)
with warnings.catch_warnings():
    warnings.simplefilter("error", ConvergenceWarning)
    search.fit(x_train, y_train)
checks["selected_sklearn_alpha"] = float(search.best_params_["lasso__alpha"])
checks["heldout_mse"] = float(np.mean((search.predict(x_test) - y_test) ** 2))
```

The grid above selects sklearn's per-observation `alpha`. Its equivalent toolbox
`lambda_` depends on the number of training rows in each fold. Do not compare it
with a fixed toolbox penalty across unequal fold sizes without that conversion.
See sklearn's [pipeline guidance](https://scikit-learn.org/stable/modules/compose.html#pipeline-chaining-estimators)
and [time-series splitting](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).

## Ordinary VAR: use statsmodels directly

For an unrestricted VAR with a constant, an explicit column of ones in the toolbox
corresponds to `trend="c"` in statsmodels. Both examples below use two lags and
the same observations. The residual covariance uses the residual-degrees-of-freedom
normalization in both fits.

```python
from statsmodels.tsa.api import VAR
from quanttoolbox.econometrics.var import varx_estimate

series = rng.normal(size=(160, 2))
for t in range(2, len(series)):
    series[t] += np.array([[0.4, 0.1], [-0.05, 0.3]]) @ series[t - 1]
    series[t] += 0.1 * series[t - 2] + [0.2, -0.1]

lag_order = 2
local_var = varx_estimate(
    series, np.ones((len(series), 1)), p=lag_order, compute_cov=False
)
standard_var = VAR(series, missing="raise").fit(lag_order, trend="c")
standard_phi = np.concatenate(standard_var.coefs, axis=1)
assert_allclose(local_var.phi, standard_phi, atol=1e-10)
assert_allclose(local_var.beta[:, 0], standard_var.intercept, atol=1e-10)
assert_allclose(local_var.residuals[lag_order:], standard_var.resid, atol=1e-10)
assert_allclose(local_var.sigma, standard_var.sigma_u, atol=1e-10)
forecast = standard_var.forecast(series[-lag_order:], steps=3)
assert forecast.shape == (3, 2)
checks["var_max_coefficient_difference"] = float(
    np.max(np.abs(local_var.phi - standard_phi))
)
```

| Detail | Mapping or difference |
|---|---|
| Deterministic terms | No `x` means no intercept in the toolbox. Use `trend="n"` for that statsmodels comparison; a constant uses `"c"`, and a constant plus the row numbers `1, …, n` uses `"ct"` on a complete series. |
| Coefficients | Toolbox `phi` concatenates lag matrices horizontally; statsmodels `coefs` has shape `(p, k, k)`. |
| Residuals | Toolbox residuals retain the input row count with NaN padding; statsmodels returns the fitted residual rows. |
| Covariance | Toolbox `method="ls"` matches `sigma_u`; `method="ml"` matches `sigma_u_mle` for an unrestricted fit. |
| Likelihood and degrees of freedom | The LS toolbox likelihood uses its LS covariance, while statsmodels `llf` uses the ML covariance. The toolbox's `df` field is not statsmodels' per-equation `df_resid`. Do not copy these fields by name. |
| Restrictions and results | Toolbox affine coefficient restrictions and its packed parameter/covariance results require separate handling. This ordinary-VAR recipe does not replace restricted VARX or concentrated-likelihood estimation. |

### What happens to a lag after a missing observation?

With the default `missing="drop"`, the toolbox removes incomplete rows of `y`
or `x` before creating lags. The preceding row then means the previous *available*
observation. To reproduce this in statsmodels, filter the same rows, pass the
original row numbers as an explicit trend if needed, and put residuals back at
the retained indices after the first `p` observations.

For evenly spaced calendar data, keep a row for each period, including an explicit
NaN for every gap. With `missing="preserve"`, a missing response at row 40
rules out the equations at 40, 41 and 42 in a two-lag fit. A missing exogenous
variable alone rules out just its own equation.

```python
gapped = series.copy()
gapped[40, 0] = np.nan
constant = np.ones((len(gapped), 1))
compressed = varx_estimate(gapped, constant, p=2, missing="drop", compute_cov=False)
calendar = varx_estimate(gapped, constant, p=2, missing="preserve", compute_cov=False)
for model in (compressed, calendar):
    unavailable = np.flatnonzero(np.isnan(model.residuals[:, 0]))
    print("Rows without an equation:", unavailable)
assert calendar.n_obs_usable == len(gapped) - 5
checks["var_equations_lost_at_gap"] = compressed.n_obs_usable - calendar.n_obs_usable
```

Both fits lose the first two rows to initialization. The calendar fit loses
two additional equations after the gap. See [the missing-month example](examples/time_series.md)
for a visual comparison. The complete-series statsmodels call above uses
`missing="raise"` to catch gaps before fitting. The [statsmodels VAR guide](https://www.statsmodels.org/stable/vector_ar.html)
covers lag selection, forecasts and diagnostics.

## Rolling statistics: match windows and missing pairs

The current toolbox's `n_lags` includes the current observation plus that many
preceding rows, giving a window length of `n_lags + 1`. It suppresses the first
`n_lags` results even when a shorter initial window has enough observations.
Rolling volatility now delegates to pandas with these conventions. The adapter
shifts each column before evaluation to limit rounding error from a large level,
and keeps windows containing infinity undefined rather than omitting it as NaN.

```python
from quanttoolbox.stats.moments import rolling_volatility

observations = rng.normal(size=(40, 2))
observations[[8, 17], 0] = np.nan
n_lags = 5
local_rolling = rolling_volatility(observations, n_lags)
pandas_rolling = (
    pd.DataFrame(observations)
    .rolling(n_lags + 1, min_periods=int(np.ceil(n_lags / 2)))
    .std(ddof=1)
    .to_numpy(copy=True)
)
pandas_rolling[:n_lags] = np.nan
assert_allclose(local_rolling, pandas_rolling, atol=1e-10, equal_nan=True)
checks["rolling_max_difference"] = float(
    np.nanmax(np.abs(local_rolling - pandas_rolling))
)
```

| Routine | Additional convention to preserve |
|---|---|
| Volatility | Sample standard deviation (`ddof=1`); at least `ceil(n_lags/2)` nonmissing observations. No automatic annualization. |
| Correlation | Remove rows missing in either member of each pair before computing both standard deviations and correlation. Separate column-wise standard deviations need not match. Constant series have undefined correlation. |
| `method=1` | Convert prices to adjacent simple returns first, without filling gaps. Volatility returns one fewer row. Correlation retains the original array length and leaves its last row NaN; result row numbers otherwise refer to the shortened return array. |
| Correlation `method=2` | Within each window, remove jointly missing prices first, then calculate returns. A return can span several original rows. This differs from a global `pct_change()` followed by rolling correlation. |

These are compatibility rules for the current API. The unusual window naming and
`method=1` output alignment should be resolved through an explicit API change,
not an unnoticed backend substitution. The focused comparisons cover the standard
modes and the within-window gap convention.

Rolling correlation still uses centered calculations in the toolbox. In the
recorded pandas 2.2.2 and 3.0.5 comparison, `x = 1e9 + arange(12)` and
`y = 2e9 + 2*arange(12)` produced pandas rolling correlations of zero and even
−64 for five-row windows, although the exact answer is one. The local calculation
retains that answer. Matching ordinary random-data examples alone was insufficient
to justify this replacement.

## Positive distributions: keep parameter conventions

For the inverse Gaussian, the toolbox uses mean `mu` and shape `lam`. SciPy uses
shape `mu/lam` and scale `lam`; this mapping is documented in
[SciPy's inverse-Gaussian reference](https://docs.scipy.org/doc/scipy-1.15.0/reference/generated/scipy.stats.invgauss.html).
Increasing `lam` at fixed mean concentrates the distribution: its variance is
`mu**3/lam`. The plot shows both the density and the resulting sharper CDF.

```python
import matplotlib.pyplot as plt
from quanttoolbox.stats.distributions import inverse_gaussian_cdf, inverse_gaussian_pdf

grid = np.linspace(0.5, 1.5, 500)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for shape, color in [(2, "#2466a0"), (20, "#be5328"), (1000, "#007569")]:
    density = inverse_gaussian_pdf(grid, mu=1, lam=shape)
    probability = inverse_gaussian_cdf(grid, mu=1, lam=shape)
    assert np.isfinite(density).all() and np.isfinite(probability).all()
    assert np.all(np.diff(probability) >= 0)
    axes[0].plot(grid, density, color=color, label=f"shape = {shape}")
    axes[1].plot(grid, probability, color=color, label=f"shape = {shape}")
for ax in axes:
    ax.axvline(1, color="0.5", linestyle="--", linewidth=1)
    ax.set_xlabel("Observation")
    ax.legend()
axes[0].set(title="Density concentrates around the mean", ylabel="Density")
axes[1].set(title="CDF becomes steeper", ylabel="Cumulative probability", ylim=(0, 1))
fig.tight_layout()
plt.show()
checks["concentrated_inverse_gaussian_cdf_at_mean"] = float(inverse_gaussian_cdf(1, 1, 1000))
```

![Inverse-Gaussian density and cumulative probability at three concentration levels](assets/examples/library-interoperability-inverse-gaussian.png)

The former direct CDF formula multiplied a tiny normal probability by
`exp(2*lam/mu)`, which overflowed for the most concentrated curve. SciPy's
implementation avoids that product. Both CDF and density now handle nonpositive
observations and infinite support endpoints explicitly through the backend.

Lognormal functions retain `log(X) ~ N(mu, sigma**2)`. They use SciPy's normal
CDF and log-density after transforming the observation, so even finite `mu`
values whose exponential cannot be represented remain usable. The PDF includes
the change-of-variable factor `1/x`; it is zero for nonpositive observations.
Sample skewness and raw kurtosis similarly use SciPy, retaining column-wise NaN
omission and `bias=True`; kurtosis uses `fisher=False`, so normal kurtosis is three.

## EWMA: distinguish historical initialization from a causal estimate

`compute_ewma` estimates an annualized mean and the square root of an annualized
raw second moment. It does **not** subtract the squared estimated mean. Its
initial mean is zero. By default, `initial_volatility=None` uses the sample
standard deviation of all available returns, annualized. That choice lets
later observations affect earlier estimates. For a live signal, pass an annualized
initial volatility known before the first return, as a scalar or one value per
asset.

The pandas equivalent uses `ewm(..., adjust=False).mean()` on suitably scaled
inputs, with the same initial conditions. It is not `ewm.std()`. This recipe
requires positive `lambda_mu * dt` and `lambda_sigma * dt` no larger than one.

```python
from quanttoolbox.maths.simulation import compute_ewma

prices = 100 * np.exp(np.cumsum(rng.normal(scale=0.01, size=(100, 1)), axis=0))
prices[35, 0] = np.nan
dt, lambda_mu, lambda_sigma = 1 / 260, 4.0, 6.0
frame = pd.DataFrame(prices)
returns = frame.pct_change(fill_method=None)
mean_inputs = returns.fillna(0) / dt
second_inputs = returns.fillna(0).pow(2) / dt
second_inputs.iloc[0] = returns.var(ddof=1) / dt

pandas_mu = mean_inputs.ewm(alpha=lambda_mu * dt, adjust=False).mean().mask(frame.isna())
pandas_sigma = (
    second_inputs.ewm(alpha=lambda_sigma * dt, adjust=False)
    .mean().pow(0.5).mask(frame.isna())
)
local_mu, local_sigma = compute_ewma(prices, lambda_mu, lambda_sigma, dt)
assert_allclose(local_mu, pandas_mu, atol=1e-12, equal_nan=True)
assert_allclose(local_sigma, pandas_sigma, atol=1e-12, equal_nan=True)
checks["ewma_max_difference"] = float(np.nanmax(np.abs(local_sigma - pandas_sigma.to_numpy())))
```

Missing returns contribute zero to these recursions, and outputs are masked where
the corresponding price is missing. This is a compatibility convention, not a
general recommendation for treating unobserved returns. The mean-reversion rate
becomes the pandas smoothing factor `alpha=lambda_*dt`, with returns scaled by
`1/dt` before averaging. Pandas documents the recursion and its different missing-
value options in [the EW window reference](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.ewm.html).

For a simple comparison, start both implementations at zero. Change prices
from index 70 onward and compare the earlier estimates. A live calculation
should give identical results up to index 69.

```python
causal_inputs = second_inputs.copy()
causal_inputs.iloc[0] = 0.0
pandas_live = (
    causal_inputs.ewm(alpha=lambda_sigma * dt, adjust=False)
    .mean().pow(0.5).mask(frame.isna())
)
_, live = compute_ewma(prices, lambda_mu, lambda_sigma, dt, initial_volatility=0.0)
assert_allclose(live, pandas_live, atol=1e-12, equal_nan=True)

changed_prices = prices.copy()
changed_prices[70:, 0] *= np.exp(np.linspace(0.02, 0.6, len(prices) - 70))
_, changed_history = compute_ewma(changed_prices, lambda_mu, lambda_sigma, dt)
_, changed_live = compute_ewma(changed_prices, lambda_mu, lambda_sigma, dt, initial_volatility=0.0)
assert_allclose(live[:70], changed_live[:70], equal_nan=True)
checks["ewma_live_prefix_change"] = float(np.nanmax(np.abs(live[:70] - changed_live[:70])))
checks["ewma_full_sample_prefix_change"] = float(
    np.nanmax(np.abs(local_sigma[:70] - changed_history[:70]))
)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
for ax, base, changed, title in (
    (axes[0], local_sigma, changed_history, "Full-sample start"),
    (axes[1], live, changed_live, "Fixed start at zero"),
):
    ax.axvspan(70, 99, color="0.88", label="Changed prices")
    ax.plot(100 * base[:, 0], label="Original", color="#2466a0", lw=2)
    ax.plot(100 * changed[:, 0], "--", label="Recalculated", color="#be5328")
    ax.set(title=title, xlabel="Observation index", xlim=(0, 99))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Annualized root second moment (%)")
axes[0].legend(fontsize=8, loc="lower left")
plt.show()
```

![Changing prices from index 70 affects earlier estimates only with a full-sample start](assets/examples/library-interoperability-ewma.png)

Look to the left of the shaded region. Only the curves with a fixed start
coincide there. The gap at index 35 is the missing price. Zero is convenient
for the comparison, but understates early volatility. A pre-sample estimate
can provide a better starting value. A position based on an estimate through
row `t` can earn a subsequent return only.

See the [rolling statistics lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/rolling_statistics.ipynb#rolling-statistics)
for how missing prices and timing affect the inputs.

## Reproduce the checks

Run `python scripts/check_library_interoperability.py --report /tmp/interop-check.json`
from a checkout; add `--render-plots` to refresh the figures from this page's code.
The runner refuses to overwrite an existing report. Focused tests in
`tests/integration/test_library_interoperability.py` compare VAR orders 0, 1, 2
and 4, deterministic terms, missing-row alignment, covariance normalization,
rolling boundaries, paired missingness and EWMA prefix behavior. They also check
that cross-validation fits preprocessing only on each training fold.

These comparisons support direct-library recipes. They do not establish full
interchangeability with the toolbox's restricted VARX result, specialized rolling
modes or legacy EWMA initialization. The existing APIs retain those conventions.


## Technical lessons

The [advanced comparison sequence](https://github.com/lcrmorin/HSF-Notebooks/blob/main/COMPARISONS.md) builds the algorithms before comparing libraries. It covers fourteen areas, including fixed-scale robust fitting, constrained estimators, state-space timing, numerical methods and portfolio objectives. General mixture/SVR fitting and spline delegation are documented in the [replacement tracker](library_alternatives.md#completed-technical-comparisons).

# `quanttoolbox.econometrics`

<a id="restricted-estimation"></a>

## `econometrics.estimation` (OLS/GMM/ML, Wald test)

Pass `restriction=(RR, r)` to express the full parameter vector as
`theta = RR @ gamma + r`. The estimator fits the free coordinates `gamma`.
For weighted least squares, `ols_estimation` drops zero-weight rows and
rows with missing data. Include a constant column for an intercept.
The free design must have full column rank and positive residual degrees
of freedom.

Use `gmm_estimation` with moment conditions or `ml_estimation` with
log likelihood contributions. A Wald test uses the fitted coefficients
and their covariance to test restrictions.

::: quanttoolbox.econometrics.estimation

<a id="examples"></a>

### Estimation and covariance

??? example "Uncertainty estimates for regression — stats/cov1.py"
    ```python
    --8<-- "examples/stats/cov1.py"
    ```

??? example "OLS, likelihood, and moment conditions — ects/gmm1.py"
    ```python
    --8<-- "examples/ects/gmm1.py"
    ```

??? example "Maximum likelihood and covariance estimators — ects/ml2.py"
    ```python
    --8<-- "examples/ects/ml2.py"
    ```

??? example "A beta likelihood for bounded observations — ects/ml3.py"
    ```python
    --8<-- "examples/ects/ml3.py"
    ```

??? example "Analytical derivatives in maximum likelihood — ects/ml4.py"
    ```python
    --8<-- "examples/ects/ml4.py"
    ```

## `econometrics.var`

`varx_estimate` accepts exogenous regressors and linear restrictions
`restriction=(RR, r)` on the stacked coefficients. `varx_estimate_cml`
fits by concentrated maximum likelihood. For an unrestricted VAR,
see the [statsmodels recipe](../library_interoperability.md#ordinary-var-use-statsmodels-directly).

With `missing="drop"`, incomplete rows are discarded before constructing
lags. To keep lags at fixed calendar intervals, include one row per date,
using NaNs for missing dates, and choose `missing="preserve"`. Each
equation needs the current response and regressors and the preceding
`p` responses. A missing regressor alone affects only its own date.
See [missing dates and available information](../examples/time_series.md).

::: quanttoolbox.econometrics.var

<a id="examples_1"></a>

### Lag selection and predictive restrictions

??? example "A first vector autoregression — ects/varx1a.py"
    ```python
    --8<-- "examples/ects/varx1a.py"
    ```

??? example "Testing predictive restrictions in a VAR — ects/varx1b.py"
    ```python
    --8<-- "examples/ects/varx1b.py"
    ```

??? example "Contemporaneous residual dependence — ects/varx1c.py"
    ```python
    --8<-- "examples/ects/varx1c.py"
    ```

??? example "A restricted VAR — ects/varx1d.py"
    ```python
    --8<-- "examples/ects/varx1d.py"
    ```

??? example "Selecting a VAR lag order — ects/varx1e.py"
    ```python
    --8<-- "examples/ects/varx1e.py"
    ```

### Restrictions and systems of equations

??? example "Adding exogenous regressors to a VAR — ects/varx2a.py"
    ```python
    --8<-- "examples/ects/varx2a.py"
    ```

??? example "Restricted VARX least squares — ects/varx2b.py"
    ```python
    --8<-- "examples/ects/varx2b.py"
    ```

??? example "Restricted VARX likelihood — ects/varx2c.py"
    ```python
    --8<-- "examples/ects/varx2c.py"
    ```

??? example "OLS as a zero-lag VAR — ects/varx3.py"
    ```python
    --8<-- "examples/ects/varx3.py"
    ```

??? example "Seemingly unrelated regressions — ects/varx4a.py"
    ```python
    --8<-- "examples/ects/varx4a.py"
    ```

??? example "Restrictions across a three-equation system — ects/varx4b.py"
    ```python
    --8<-- "examples/ects/varx4b.py"
    ```

??? example "Structural and reduced-form systems — ects/varx5a.py"
    ```python
    --8<-- "examples/ects/varx5a.py"
    ```

## `econometrics.kalman`

Pass a state-space model, observations, initial state mean and covariance
to `kalman_filter`. It returns predictions, innovations and filtered states.
For a singular innovation covariance, the likelihood is evaluated on its
support. A matching deterministic observation contributes zero log mass.
An observation outside the support or an indefinite innovation covariance
raises `ValueError`.

::: quanttoolbox.econometrics.kalman

<a id="examples_2"></a>

### Filtering and estimating states

??? example "A first local-level filter — ects/panel1.py"
    ```python
    --8<-- "examples/ects/panel1.py"
    ```

??? example "Estimating changing regression coefficients — stats/kalman1.py"
    ```python
    --8<-- "examples/stats/kalman1.py"
    ```

??? example "Sensitivity to the initial state — stats/kalman2.py"
    ```python
    --8<-- "examples/stats/kalman2.py"
    ```

??? example "Likelihood sensitivity to initialization — ects/kalman1b.py"
    ```python
    --8<-- "examples/ects/kalman1b.py"
    ```

??? example "Time-domain and frequency-domain estimation — ects/kalman1c.py"
    ```python
    --8<-- "examples/ects/kalman1c.py"
    ```

??? example "Filtering a level and a slope — ects/kalman2a.py"
    ```python
    --8<-- "examples/ects/kalman2a.py"
    ```

??? example "Whittle estimation before trend filtering — ects/kalman2b.py"
    ```python
    --8<-- "examples/ects/kalman2b.py"
    ```

??? example "Likelihood estimation before trend filtering — ects/kalman2c.py"
    ```python
    --8<-- "examples/ects/kalman2c.py"
    ```

### Multivariate filtering and changing coefficients

??? example "A multivariate state-space model — ects/kalman3a.py"
    ```python
    --8<-- "examples/ects/kalman3a.py"
    ```

??? example "Time-varying matrix representation — ects/kalman3b.py"
    ```python
    --8<-- "examples/ects/kalman3b.py"
    ```

??? example "Uncertainty around filtered states — ects/kalman3c.py"
    ```python
    --8<-- "examples/ects/kalman3c.py"
    ```

??? example "Identification before state-space estimation — ects/kalman3d.py"
    ```python
    --8<-- "examples/ects/kalman3d.py"
    ```

??? example "Regression coefficients as latent states — ects/kalman4a.py"
    ```python
    --8<-- "examples/ects/kalman4a.py"
    ```

??? example "Estimating coefficient process noise — ects/kalman4b.py"
    ```python
    --8<-- "examples/ects/kalman4b.py"
    ```

## `econometrics.whittle`

`whittle_estimation` fits a spectral density to the periodogram. Pass
levels to `whittle_local_level` and `whittle_local_linear_trend`. They take
first and second differences respectively before fitting.

<a id="whittle-convergence"></a>

### Interpreting the stopping tolerance

With `EstimationConfig(tol=1e-6)`, BFGS checks whether the largest absolute
gradient component of the **total weighted negative log likelihood** in
the free parameters is at most `1e-6`. The total depends on the number of
frequencies and their weights. A tight tolerance can leave `converged=False`
near the optimum, especially with numerical gradients. The tolerance controls
the optimizer. Sampling uncertainty in the estimates is a separate question.

See the [Whittle estimation example](../examples/whittle.md).

::: quanttoolbox.econometrics.whittle

<a id="examples_3"></a>

### Periodograms and spectral estimates

??? example "FFT coefficients and spectral scaling — maths/pdgm1.py"
    ```python
    --8<-- "examples/maths/pdgm1.py"
    ```

??? example "Periodogram frequency resolution — maths/pdgm2.py"
    ```python
    --8<-- "examples/maths/pdgm2.py"
    ```

??? example "A spectral fit of a local-level model — ects/whittle1.py"
    ```python
    --8<-- "examples/ects/whittle1.py"
    ```

??? example "Supplying a custom spectral density — ects/whittle2.py"
    ```python
    --8<-- "examples/ects/whittle2.py"
    ```

## `econometrics.tests` (ADF)

`adf_test` removes NaNs and fits each fixed lag from 0 to `max_lags`
under three specifications (no constant, constant, constant with trend).
It returns test statistics and MacKinnon p-values on a `(3, max_lags + 1)`
grid, with critical values at 1%, 5% and 10% for each fit. Unestimable
entries remain NaN.

::: quanttoolbox.econometrics.tests

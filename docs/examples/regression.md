# Ridge, lasso and robust regression

Compare regularization with robust loss functions. First fit standardized
predictors with a ridge penalty, then change the loss used to handle response
outliers. Familiarity with least squares is enough.

This is a training-data demonstration. For predictive evaluation, split the
data first and learn centering/scaling from the training set only.

Start with 15 observations and 5 standardized predictors. As the penalty
`lambda` increases, the coefficient norm shrinks toward zero.

```python
import numpy as np
from quanttoolbox.stats.regression.ols import standardize
from quanttoolbox.stats.regression.ridge import ridge

data = np.array(
    [
        [3.1, 2.8, 4.3, 0.3, 2.2, 3.5],
        [24.9, 5.9, 3.6, 3.2, 0.7, 6.4],
        [27.3, 6.0, 9.6, 7.6, 9.5, 0.9],
        [25.4, 8.4, 5.4, 1.8, 1.0, 7.1],
        [46.1, 5.2, 7.6, 8.3, 0.6, 4.5],
        [45.7, 6.0, 7.0, 9.6, 0.6, 0.6],
        [47.4, 6.1, 1.0, 8.5, 9.6, 8.6],
        [-1.8, 1.2, 9.6, 2.7, 4.8, 5.8],
        [20.8, 3.2, 5.0, 4.2, 2.7, 3.6],
        [6.8, 0.5, 9.2, 6.9, 9.3, 0.7],
        [12.9, 7.9, 9.1, 1.0, 5.9, 5.4],
        [37.0, 1.8, 1.3, 9.2, 6.1, 8.3],
        [14.7, 7.4, 5.6, 0.9, 5.6, 3.9],
        [-3.2, 2.3, 6.6, 0.0, 3.6, 6.4],
        [44.3, 7.7, 2.2, 6.5, 1.3, 0.7],
    ]
)
y = standardize(data[:, 0])
x = standardize(data[:, 1:6])

for lam in [0.0, 1.0, 10.0]:
    beta, df, complexity = ridge(y, x, lambda_=lam)
    mse = np.mean((y - x @ beta) ** 2)
    print(f"lambda={lam}: beta={np.round(beta, 3)}, df={round(df, 2)}, mse={round(mse, 4)}")
```

Output:

```text
lambda=0.0: beta=[ 0.459 -0.185  0.834 -0.189  0.093], df=5.0, mse=0.0118
lambda=1.0: beta=[ 0.426 -0.205  0.762 -0.166  0.063], df=4.59, mse=0.0164
lambda=10.0: beta=[ 0.267 -0.198  0.454 -0.088 -0.004], df=2.77, mse=0.1648
```

For this full-rank dataset, `lambda=0` recovers plain OLS (5 effective model
degrees of freedom, one per coefficient); as `lambda` grows, the coefficient norm and effective degrees of freedom
decrease, while training MSE increases. Individual coefficient magnitudes
need not decrease monotonically: inspect the second coefficient above.
Ridge usually does not produce exact zeros. A test set is needed to assess
whether this loss of training fit improves prediction.
The model degrees of freedom shown here are distinct from the residual degrees
of freedom used to estimate an OLS error variance.

## See the entire ridge path

![Ridge coefficient paths and training error as the penalty increases](../assets/examples/ridge-path.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
    import matplotlib.pyplot as plt

    penalties = np.logspace(-3, 3, 90)
    coefficients, _, _ = ridge(y, x, lambda_=penalties)
    training_mse = np.mean((y[:, None] - x @ coefficients.T) ** 2, axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for j in range(x.shape[1]):
        axes[0].semilogx(penalties, coefficients[:, j], label=f"Predictor {j + 1}")
    axes[0].axhline(0, color="gray", linewidth=0.7)
    axes[0].set(
        xlabel="Ridge penalty",
        ylabel="Standardized coefficient",
        title="Individual coefficients need not shrink monotonically",
    )
    axes[0].legend(fontsize=8)
    axes[1].semilogx(penalties, training_mse, color="tab:red")
    axes[1].set(
        xlabel="Ridge penalty",
        ylabel="Training mean squared error",
        title="Stronger shrinkage gives up training fit",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
    plt.show()
    ```

The second coefficient initially moves further from zero. Shrinkage applies
to the overall coefficient norm, not monotonically to every coordinate.
The training-error curve cannot tell us which penalty predicts best.
The grid call reuses one SVD. At zero penalty, redundant predictors receive
the minimum-norm least-squares solution; their individual coefficients are
not identified. `ridge_tau_targeted` uses the same calculation to choose the
closest grid point to a coefficient-norm budget, which need not match exactly.

## General-use lasso and its sparsity path

Install `quanttoolbox[sklearn]` for the library-backed fit. `lasso_fit` minimizes
half the residual sum of squares plus `lambda_ * sum(abs(beta))`, mapping to
scikit-learn's `alpha=lambda_/n`. The standardized data above already have zero
means; neither this function nor the path adds an intercept or standardizes
again. Zero penalty uses stable least squares. An unfinished positive-penalty
fit raises an error rather than returning apparently valid coefficients.

![Lasso coefficient paths and number of active coefficients](../assets/examples/regression-lasso-path.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
    from quanttoolbox.stats.regression.lasso import lasso_fit, lasso_regularization_path

    lasso_penalties = np.linspace(0, np.max(np.abs(x.T @ y)), 100)
    path = lasso_regularization_path(y, x, lasso_penalties, backend="sklearn")
    reference = lasso_fit(y, x, lambda_=2.5)
    print(f"lambda=2.5: objective={reference.objective:.6f}, dual gap={reference.dual_gap:.2e}")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for j in range(x.shape[1]):
        axes[0].plot(path.lambda_grid, path.beta[:, j], label=f"Predictor {j + 1}")
    axes[0].axhline(0, color="gray", linewidth=0.7)
    axes[0].set(xlabel="Lasso penalty", ylabel="Standardized coefficient", title="Coefficients can reach exact zero")
    axes[0].legend(fontsize=8)
    axes[1].step(path.lambda_grid, path.df, where="mid")
    axes[1].set(xlabel="Lasso penalty", ylabel="Active coefficients", title="A sparsity count, not a prediction score")
    for ax in axes:
        ax.grid(alpha=0.2)
    plt.show()
    ```

This example uses the library backend explicitly. The path's default remains
`backend="ccd"` for compatibility. For the numerical algorithms themselves,
`lasso_ccd` and `lasso_admm` expose iteration histories, and the dedicated HSF
15b notebook compares their progress with the library fit. The algorithms keep
their names and outputs. A coefficient's entry order is not a causal ranking;
correlation and scaling affect which variables enter first.
The sklearn backend fits distinct positive penalties from largest to smallest,
reusing the preceding solution, then restores the supplied order and duplicates.
Zero penalties are handled separately by least squares. With non-unique Lasso
solutions, compare predictions and objectives as well as individual coefficients.

## Combine sparsity and ridge shrinkage

Elastic net combines the L1 penalty's exact zeros with L2 shrinkage. Hold the
overall penalty fixed and vary the mixing fraction from pure ridge (`alpha=0`)
to Lasso (`alpha=1`). Here `alpha` is a mixing fraction, whereas sklearn calls
it `l1_ratio`; sklearn's overall `alpha` is `lambda_/n`.

![Elastic-net coefficients and active predictors as the mixing fraction changes](../assets/examples/regression-elastic-net.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
    from quanttoolbox.stats.regression.lasso import elastic_net_fit

    mixing = np.linspace(0, 1, 41)
    fits = [elastic_net_fit(y, x, lambda_=2.5, alpha=a) for a in mixing]
    coefficients = np.array([fit.beta for fit in fits])
    active = np.count_nonzero(np.abs(coefficients) >= 1e-6, axis=1)
    np.testing.assert_allclose(coefficients[0], ridge(y, x, 2.5)[0])
    np.testing.assert_allclose(coefficients[-1], lasso_fit(y, x, 2.5).beta)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for j in range(x.shape[1]):
        axes[0].plot(mixing, coefficients[:, j], label=f"Predictor {j + 1}")
    axes[0].axhline(0, color="gray", linewidth=0.7)
    axes[0].set(xlabel="L1 mixing fraction", ylabel="Standardized coefficient",
                title="From ridge shrinkage to Lasso sparsity")
    axes[0].legend(fontsize=8)
    axes[1].step(mixing, active, where="mid", color="tab:purple")
    axes[1].set_yticks(np.arange(active.min(), active.max() + 1))
    axes[1].set(xlabel="L1 mixing fraction", ylabel="Active coefficients",
                title="More L1 weight can produce exact zeros")
    for ax in axes:
        ax.grid(alpha=0.2)
    plt.show()
    ```

These are converged fits to the same training sample. The curve is not a rule
for selecting the mixing fraction: use validation data for that choice.
The general fit requires no full-rank initialization and supports duplicated
or zero predictor columns. The dedicated `elastic_net_ccd` function remains
available for studying coordinate-descent iterates.

## OLS and robust regression

Fit OLS, Huber, and LAD regressions to the same small dataset, then compare
how they respond to an outlier.

```python
from quanttoolbox.econometrics.estimation import ols_estimation
from quanttoolbox.stats.regression.robust import huber_regression, lad_regression

data = np.array(
    [
        [1.5, 1.0, 2.4, 3.6, 0.3],
        [20.4, 1.0, 1.1, 3.8, 5.9],
        [17.1, 1.0, 5.1, 6.3, 6.1],
        [30.9, 1.0, 2.7, 2.4, 9.5],
        [22.2, 1.0, 3.3, 3.0, 7.4],
        [9.1, 1.0, 1.0, 5.4, 4.9],
        [39.2, 1.0, 9.6, 2.8, 8.1],
        [3.1, 1.0, 2.9, 4.4, 1.0],
        [7.2, 1.0, 4.2, 5.6, 1.7],
        [27.6, 1.0, 8.1, 1.7, 5.4],
    ]
)
y, x = data[:, 0], data[:, 1:5]

result = ols_estimation(y, x)
print("OLS beta:", np.round(result.beta, 4))
print("R2:", round(result.r_squared, 4))

print("Huber beta:", np.round(huber_regression(y, x, c=1.345).beta, 4))
print("LAD beta:", np.round(lad_regression(y, x).beta, 4))
```

Output:

```text
OLS beta: [ 3.4461  1.5442 -1.6454  2.8951]
R2: 0.9913
Huber beta: [ 2.7533  1.6542 -1.6258  2.8471]
LAD beta: [ 2.374   1.8844 -1.7413  2.9071]
```

The design contains an explicit intercept and four independent columns.
OLS therefore has `10 - 4 = 6` residual degrees of freedom; its homoskedastic
covariance uses the residual sum of squares divided by 6. The printed
`result.r_squared` is the uncentered measure; use `result.r_squared_centered`
for the usual comparison with the response mean in this intercept model.
The omnibus F-test uses that centered baseline when a free intercept is present
and a zero-response baseline otherwise. Inspect `has_intercept`, `df_model`
and `f_test_available`; nonzero affine restrictions leave the omnibus F-test
unavailable because a suitable comparison null is not assumed.
`ols_estimation` rejects an unidentified free design or a fit with no residual
degrees of freedom. The simpler `stats.regression.ols.ols` instead permits a
minimum-norm rank-deficient fit, with NaN coefficient covariance and standard
errors; finite predictions alone do not identify duplicate coefficients.

Huber's loss is quadratic for residuals within `c` and linear beyond that
cutoff. Here `c=1.345` is measured in the same units as `y`; the function
does not estimate a residual scale. If you rescale the response, rescale
`c` too. This example compares fitted coefficients, not predictive accuracy.

Check `converged` before interpreting an iterative fit. For a converged
Huber fit, `vcv` is an HC1 sandwich covariance for independent observations
and coefficient p-values use a normal approximation. LAD and quantile IRLS
do not supply the density estimate their inference needs: their standard
errors and p-values are NaN and `inference_available` is false. Use the
exact quantile-regression LP below to check LAD coefficient estimates.

## A controlled outlier experiment

Keep the predictors fixed and add one response outlier. Compare each method
with its own clean-data fit; the norms measure sensitivity, not forecasting quality.

```python
y_contaminated = y.copy()
y_contaminated[0] += 50.0
fitters = {
    "OLS": lambda response: ols_estimation(response, x).beta,
    "Huber": lambda response: huber_regression(response, x, c=1.345).beta,
    "LAD": lambda response: lad_regression(response, x).beta,
}
for name, fit in fitters.items():
    change = np.linalg.norm(fit(y_contaminated) - fit(y))
    print(f"{name}: coefficient change = {change:.3f}")
```

## Move the outlier and watch the fit respond

Sweep a response outlier in the left panel. In the right panel, instead move
one predictor value while keeping that observation's response fixed. The
horizontal axes have different units; the panels demonstrate two distinct
ways an observation can affect the fit.

![OLS, Huber, and LAD coefficient sensitivity to response and predictor outliers](../assets/examples/regression-outlier-sensitivity.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
    from quanttoolbox.stats.regression.quantile import quantile_regression


    # Use the exact median-regression LP for LAD so iteration limits do not
    # masquerade as changes in sensitivity along the curve.
    def fitted_coefficients(response, design):
        huber = huber_regression(response, design, c=1.345)
        return [
            ols_estimation(response, design).beta,
            huber.beta,
            quantile_regression(response, design, 0.5)[0],
        ], huber.converged


    baseline, _ = fitted_coefficients(y, x)
    response_shifts = np.linspace(0, 50, 26)
    predictor_shifts = np.linspace(0, 50, 26)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, shifts, which in zip(
        axes, [response_shifts, predictor_shifts], ["response", "predictor"], strict=True
    ):
        changes, huber_ok = [], []
        for shift in shifts:
            response, design = y.copy(), x.copy()
            if which == "response":
                response[0] += shift
            else:
                design[0, 1] += shift  # first non-intercept predictor
            estimates, converged = fitted_coefficients(response, design)
            changes.append(
                [np.linalg.norm(b - original) for b, original in zip(estimates, baseline, strict=True)]
            )
            huber_ok.append(converged)
        changes = np.array(changes)
        for j, name in enumerate(["OLS", "Huber", "LAD (exact LP)"]):
            ax.plot(shifts, changes[:, j], label=name)
        unfinished = ~np.array(huber_ok)
        if unfinished.any():
            ax.scatter(
                shifts[unfinished],
                changes[unfinished, 1],
                marker="x",
                color="black",
                label="Huber iteration limit",
                zorder=4,
            )
        ax.set(
            xlabel=f"Amount added to first {which} observation",
            ylabel="Coefficient change from clean fit (L2 norm)",
            title=f"Contamination in the {which}",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    plt.show()
    ```

A robust response loss limits some effects of a large response residual.
It does not automatically protect against an observation whose predictor
values give it high leverage. These curves measure coefficient sensitivity,
not out-of-sample accuracy; any crosses flag unfinished Huber iterations.

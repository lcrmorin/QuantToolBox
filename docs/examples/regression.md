# Which coefficients shrink and which disappear?

Fit the same 15 observations with ridge, Lasso and elastic net. Start
with the second coefficient. Can it move **away** from zero as the overall
penalty rises? Then [change one observation](#how-much-can-one-observation-move-the-fit)
to see what a robust loss protects against.

The first three fits use standardized predictors and a standardized
response. Install the `sklearn` extra for Lasso and elastic net. For a
prediction task, learn the scaling on training rows alone as in the
[training pipeline](../library_interoperability.md#a-training-pipeline-and-a-toolbox-fit).

## Five predictors and one ridge penalty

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

```text
lambda=0.0: beta=[ 0.459 -0.185  0.834 -0.189  0.093], df=5.0, mse=0.0118
lambda=1.0: beta=[ 0.426 -0.205  0.762 -0.166  0.063], df=4.59, mse=0.0164
lambda=10.0: beta=[ 0.267 -0.198  0.454 -0.088 -0.004], df=2.77, mse=0.1648
```

With zero penalty, ridge recovers least squares on these five linearly
independent columns. Raising the penalty from 0 to 1 takes the second coefficient from
**−0.185 to −0.205**. The total coefficient norm still falls. The effective
model degrees of freedom decline from 5 to 4.59.

![Ridge coefficient paths and training error as the penalty increases](../assets/examples/ridge-path.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
    import matplotlib.pyplot as plt

    palette = ["#2466a0", "#be5328", "#007569", "#80539c", "#837126"]
    penalties = np.logspace(-3, 3, 90)
    coefficients, _, _ = ridge(y, x, lambda_=penalties)
    training_mse = np.mean((y[:, None] - x @ coefficients.T) ** 2, axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for j in range(x.shape[1]):
        axes[0].semilogx(penalties, coefficients[:, j], color=palette[j], label=f"Predictor {j + 1}")
    axes[0].axhline(0, color="gray", linewidth=0.7)
    axes[0].set(
        xlabel="Ridge penalty",
        ylabel="Standardized coefficient",
        title="Predictor 2 first moves away from zero",
    )
    axes[0].legend(fontsize=8)
    axes[1].semilogx(penalties, training_mse, color="#be5328")
    axes[1].set(
        xlabel="Ridge penalty",
        ylabel="Training mean squared error",
        title="Stronger shrinkage gives up training fit",
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    plt.show()
    ```

The training error rises with the penalty. Choosing a penalty for prediction
requires separate validation data. The grid calculation reuses one singular
value decomposition. Use `ridge_tau_targeted` to select the closest grid point
to a desired coefficient norm.

## When does Lasso set a coefficient to zero?

`lasso_fit` minimizes half the residual sum of squares plus
`lambda_ * sum(abs(beta))`. This corresponds to scikit-learn's
`alpha=lambda_/n`. Both `lasso_fit` and `lasso_regularization_path` expect
you to handle the intercept and scaling.

![Lasso coefficient paths and number of active coefficients](../assets/examples/regression-lasso-path.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
    from quanttoolbox.stats.regression.lasso import lasso_fit, lasso_regularization_path

    lasso_penalties = np.linspace(0, np.max(np.abs(x.T @ y)), 100)
    path = lasso_regularization_path(y, x, lasso_penalties, backend="sklearn")
    reference = lasso_fit(y, x, lambda_=2.5)
    print("Lasso coefficients at 2.5", np.round(reference.beta, 3))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for j in range(x.shape[1]):
        axes[0].plot(path.lambda_grid, path.beta[:, j], color=palette[j], label=f"Predictor {j + 1}")
    axes[0].axhline(0, color="gray", linewidth=0.7)
    axes[0].set(xlabel="Lasso penalty", ylabel="Standardized coefficient", title="Coefficients can reach exact zero")
    axes[0].legend(fontsize=8)
    axes[1].step(path.lambda_grid, path.df, where="mid", color="#007569")
    axes[1].set(xlabel="Lasso penalty", ylabel="Active coefficients", title="Fewer predictors remain active")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    plt.show()
    ```

At `lambda_=2.5`, Lasso keeps predictors 1, 2 and 3. Predictors 4 and 5
receive zero weight. The order depends on scaling and correlations.
With redundant predictors, different coefficient vectors can give the same
predictions. Compare fitted values and objectives in that case.

The path uses `backend="sklearn"` explicitly. For the default coordinate
descent and its comparison with ADMM, see the
[linear models lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/00a_linear_models.ipynb#lasso-solvers).

## Hold the penalty fixed and vary the mix

In `elastic_net_fit`, `alpha` sets the L1 fraction. The endpoints are pure
ridge at 0 and Lasso at 1. Scikit-learn calls this fraction `l1_ratio` and
uses `alpha` for the overall penalty divided by the sample size.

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
        axes[0].plot(mixing, coefficients[:, j], color=palette[j], label=f"Predictor {j + 1}")
    axes[0].axhline(0, color="gray", linewidth=0.7)
    axes[0].set(xlabel="L1 mixing fraction", ylabel="Standardized coefficient",
                title="From ridge shrinkage to Lasso sparsity")
    axes[0].legend(fontsize=8)
    axes[1].step(mixing, active, where="mid", color="#007569")
    axes[1].set_yticks(np.arange(active.min(), active.max() + 1))
    axes[1].set(xlabel="L1 mixing fraction", ylabel="Active coefficients",
                title="More L1 weight can produce exact zeros")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    plt.show()
    ```

At this penalty, the number of active coefficients falls from five to
three between the two endpoints. The two endpoint comparisons in the code
also check that the penalty scales agree across the three routines.

## How much can one observation move the fit?

Start a separate experiment with ten observations, three predictors and a
column of ones for the intercept. Fit ordinary least squares (OLS), Huber
regression and least absolute deviations (LAD). Huber's loss switches
from quadratic to linear at an absolute residual of 1.345 **response
units**. Rescaling the response requires rescaling that cutoff.

```python
import numpy as np
import matplotlib.pyplot as plt
from quanttoolbox.econometrics.estimation import ols_estimation
from quanttoolbox.stats.regression.robust import huber_regression
from quanttoolbox.stats.regression.quantile import quantile_regression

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

def fitted_coefficients(response, design):
    huber = huber_regression(response, design, c=1.345)
    return [
        ols_estimation(response, design).beta,
        huber.beta,
        quantile_regression(response, design, 0.5)[0],
    ], huber.converged


baseline, converged = fitted_coefficients(y, x)
assert converged
print(np.round(baseline, 4))
```

For LAD, median regression solves the absolute-loss problem as a linear
program. The iterative `lad_regression` fit reaches its default iteration
limit on this sample, so the comparison uses the linear program throughout.

First add up to 50 units to the first response. Then restore the response
and shift only its first predictor. The vertical axis measures the distance
between each new coefficient vector and that method's original fit.

![OLS, Huber, and LAD coefficient sensitivity to response and predictor outliers](../assets/examples/regression-outlier-sensitivity.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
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
            ax.plot(shifts, changes[:, j], color=["#2466a0", "#007569", "#be5328"][j], label=name)
        unfinished = ~np.array(huber_ok)
        if unfinished.any():
            ax.scatter(
                shifts[unfinished],
                changes[unfinished, 1],
                marker="x",
                color="#b33746",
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

Adding 50 to the first response moves the OLS coefficients by **41.85**
in Euclidean distance, compared with **4.79** for Huber and **8.25** for
LAD. Shifting the predictor instead can still move a robust fit substantially.
Crosses mark Huber iterations that stopped before convergence.

The [Advanced robust regression lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/robust_quantile.ipynb#robust-regression)
compares the loss functions and solvers behind these estimates.

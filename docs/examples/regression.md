# Which coefficients shrink and which disappear?

Fit the same 15 observations with ridge, Lasso and elastic net. Start
with the second coefficient. Can it move **away** from zero as the overall
penalty rises?

All three fits use standardized predictors and a standardized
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

??? example "Plot the ridge paths and training error"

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
requires separate validation data. The [ridge reference](../api/stats.md#ridge-grid)
describes the penalty grid and how to target a squared coefficient norm.

## When does Lasso set a coefficient to zero?

`lasso_fit` minimizes half the residual sum of squares plus
`lambda_ * sum(abs(beta))`. Here we have already centered and scaled
the data. The penalty grid ends at the smallest value that sets all
coefficients to zero. See [how to match penalty scales across libraries](../library_interoperability.md#match-the-statistical-model-before-the-function-name)
for the equivalent scikit-learn settings.

```python
from quanttoolbox.stats.regression.lasso import lasso_fit, lasso_regularization_path

lasso_penalties = np.linspace(0, np.max(np.abs(x.T @ y)), 100)
path = lasso_regularization_path(y, x, lasso_penalties, backend="sklearn")
reference = lasso_fit(y, x, lambda_=2.5)
print("Lasso coefficients at 2.5", np.round(reference.beta, 3))
```

![Lasso coefficient paths and number of active coefficients](../assets/examples/regression-lasso-path.png)

??? example "Plot the Lasso paths and active coefficients"

    ```python
    import matplotlib.pyplot as plt

    palette = ["#2466a0", "#be5328", "#007569", "#80539c", "#837126"]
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
ridge at 0 and Lasso at 1. Keep `lambda_=2.5` throughout so the final
fit uses exactly the same penalty as the Lasso fit above.

```python
from quanttoolbox.stats.regression.lasso import elastic_net_fit

mixing = np.linspace(0, 1, 41)
fits = [elastic_net_fit(y, x, lambda_=2.5, alpha=a) for a in mixing]
coefficients = np.array([fit.beta for fit in fits])
active = np.count_nonzero(np.abs(coefficients) >= 1e-6, axis=1)
np.testing.assert_allclose(coefficients[0], ridge(y, x, 2.5)[0])
np.testing.assert_allclose(coefficients[-1], reference.beta)
print("Active predictors at the two endpoints", active[[0, -1]])
```

![Elastic-net coefficients and active predictors as the mixing fraction changes](../assets/examples/regression-elastic-net.png)

??? example "Plot the effect of the mixing fraction"

    ```python
    import matplotlib.pyplot as plt

    palette = ["#2466a0", "#be5328", "#007569", "#80539c", "#837126"]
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

<a id="how-much-can-one-observation-move-the-fit"></a>

A penalty controls coefficient size. To see how the choice of loss changes
the influence of an outlier, try [robust regression](robust_regression.md).

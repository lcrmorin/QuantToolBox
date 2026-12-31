# How much can one observation move the fit?

If a single response is unusually large, a least-squares fit can change
substantially. Does a loss that gives large residuals less weight help?
What happens when the unusual value is a predictor instead?

## Fit the original observations

The first column holds ten responses. The next four columns contain a
constant for the intercept and three predictors. Fit ordinary least
squares (OLS), Huber regression and least absolute deviations (LAD).
Huber's loss switches from quadratic to linear at an absolute residual
of **1.345 response units**. Rescaling the response requires rescaling
that cutoff.

```python
import numpy as np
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
    coefficients = np.array([
        ols_estimation(response, design).beta,
        huber.beta,
        quantile_regression(response, design, 0.5)[0],
    ])
    return coefficients, huber.converged


baseline, converged = fitted_coefficients(y, x)
assert converged
print(np.round(baseline, 4))
```

For LAD, median regression solves the absolute-loss problem as a linear
program. The iterative `lad_regression` fit reaches its default iteration
limit on this sample, so the comparison uses the linear program throughout.

## Change one entry at a time

Add 50 units to the first response and measure how far each coefficient
vector moves from its original fit. Then start again with the original
data and add 50 to the first predictor in that row. Column zero of `x`
is the intercept, so the first predictor is in column one.

```python
def coefficient_change(response_shift=0, predictor_shift=0):
    response, design = y.copy(), x.copy()
    response[0] += response_shift
    design[0, 1] += predictor_shift
    estimates, huber_ok = fitted_coefficients(response, design)
    return np.linalg.norm(estimates - baseline, axis=1), huber_ok


print("Coefficient changes for OLS, Huber and LAD")
for shift in ({"response_shift": 50}, {"predictor_shift": 50}):
    change, huber_ok = coefficient_change(**shift)
    print(shift, change.round(2), "Huber converged", huber_ok)
```

![OLS, Huber, and LAD coefficient sensitivity to response and predictor outliers](../assets/examples/regression-outlier-sensitivity.png)

??? example "Plot coefficient changes over a range of shifts"

    ```python
    import matplotlib.pyplot as plt

    shifts = np.linspace(0, 50, 26)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, which in zip(axes, ["response", "predictor"], strict=True):
        results = [coefficient_change(**{f"{which}_shift": d}) for d in shifts]
        changes = np.array([change for change, _ in results])
        huber_ok = [ok for _, ok in results]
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
LAD. Shifting the predictor moves the coefficients by 9.51, 5.46 and 4.79,
respectively. Both robust fits are sensitive to an extreme predictor.
Crosses mark Huber fits that reached the iteration limit before convergence.

The [Advanced robust regression lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/robust_quantile.ipynb#robust-regression)
compares the loss functions and solvers behind these estimates.

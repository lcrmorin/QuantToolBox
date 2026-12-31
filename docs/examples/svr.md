# Which prediction errors count in support-vector regression?

A prediction misses its target by 0.30. With a tolerance of 0.05, the
loss counts 0.25. With a tolerance of 0.25, it counts only 0.05. How
much does the fitted line move when every observation gets this extra room?

Here 45 points follow a noisy line. Four responses have an extra unit
added. Fit the same observations twice with `svm_regression`, keeping
the penalty `c=0.8` fixed. The values in `fit.xi` measure how far each
observation falls outside the tolerance band. This example uses the `sklearn` extra.

```python
import numpy as np
from quanttoolbox.svm.svm import svm_regression

rng = np.random.default_rng(16)
x = np.linspace(-2, 2, 45)
y = .3 + 1.2 * x + rng.normal(0, .1, len(x))
y[::13] += 1

fits = {}
for eps in (0.05, 0.25):
    fit = svm_regression(y, x[:, None], c=0.8, epsilon=eps)
    fits[eps] = fit
    print(f"Tolerance {eps:g}, slope {fit.beta[0]:.3f}, total excess {fit.xi.sum():.2f}")
```

![Two fitted regression lines with narrow and wide tolerance bands. Red segments show the residual amounts outside each band](../assets/examples/library-svr.png)

??? example "Plot the two tolerance bands"

    ```python
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained",
                             sharex=True, sharey=True)
    for ax, (eps, fit) in zip(axes, fits.items(), strict=True):
        prediction = fit.beta0 + x * fit.beta[0]
        lower, upper = prediction - eps, prediction + eps
        edge = np.clip(y, lower, upper)
        np.testing.assert_allclose(fit.xi, abs(y - edge), atol=1e-10)
        ax.fill_between(x, lower, upper, color="#007569", alpha=.2)
        ax.plot(x, prediction, color="#007569", label="Prediction")
        ax.scatter(x, y, s=12, color="#2466a0", label="Observation")
        ax.vlines(x, edge, y, color="#b33746", lw=1.6, label="Excess error")
        ax.set(xlabel="Feature", title=f"ε = {eps:g}  ·  total excess {fit.xi.sum():.2f}")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Response")
    axes[0].legend(fontsize=8)
    plt.show()
    ```

The red segments shrink in total from **5.31 to 2.89** response units.
The slope shifts from **1.208 to 1.140**. The wider band changes which
observations influence the line. A smaller total excess alone gives no
evidence of better predictions, since the tolerance changed too.

The objective is `0.5 * ||beta||² + c * sum(xi)`. Each `xi` measures
the excess vertical error beyond `epsilon`. Setting `epsilon=0` gives
a penalized absolute-error fit. The intercept is free and features keep
their original scale.

See [classification margins](svm.md) for discrete labels and the
[Advanced regression lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/svm_regression.ipynb#svm-regression)
for the constrained formulation and an independent solver comparison.

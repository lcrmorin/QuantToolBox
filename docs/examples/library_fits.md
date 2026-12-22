# Mixture fitting and epsilon-insensitive regression

Use the optional `sklearn` extra for these general-use fits. The explicit
algorithms remain available in the [technical comparisons](https://github.com/lcrmorin/HSF-Notebooks/blob/main/COMPARISONS.md).

## Separate two populations

A two-component mixture assigns probabilities rather than hard cluster labels.
Component 1 is ordered by its first-coordinate mean; that label does not identify
an economic regime. The regularizer is in squared data units, so scaling matters.

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from quanttoolbox.mixtures.gaussian_mixture import gaussian_mixture_fit

rng = np.random.default_rng(42)
data = np.r_[rng.normal(-2, .5, 120), rng.normal(1.5, .8, 100)]
fit = gaussian_mixture_fit(data, random_state=0)
p = fit.params
grid = np.linspace(-4, 4, 250)
component1 = p.pi1 * norm.pdf(grid, p.mu1[0], np.sqrt(p.sigma1[0, 0]))
component2 = p.pi2 * norm.pdf(grid, p.mu2[0], np.sqrt(p.sigma2[0, 0]))
assert fit.converged
assert np.allclose(fit.pi1_t + fit.pi2_t, 1)
plt.figure(figsize=(7, 4))
plt.hist(data, bins=25, density=True, alpha=.25, label="Observed sample")
plt.plot(grid, component1, "--", label="Weighted component 1")
plt.plot(grid, component2, "--", label="Weighted component 2")
plt.plot(grid, component1 + component2, label="Mixture density")
plt.xlabel("Observation"); plt.ylabel("Density"); plt.legend(); plt.tight_layout()
plt.show()
```

![The weighted normal components add to the fitted mixture density](../assets/examples/library-mixture.png)

Use `estimate_em_mixture(..., estimate_mixing_weights=False)` when probabilities
are fixed externally. Estimating those weights instead changes the model.

## Ignore small errors, penalize larger ones

Linear SVR penalizes only the portion of a residual outside the epsilon tube.
It minimizes `0.5 * ||beta||² + C * sum(slacks)` with a free intercept.
Features are not standardized automatically.

```python
from quanttoolbox.svm.svm import svm_regression

x = np.linspace(-2, 2, 45)[:, None]
y = .3 + 1.2 * x[:, 0] + rng.normal(0, .1, len(x))
y[::13] += 1
result = svm_regression(y, x, c=.8, epsilon=.15)
prediction = result.beta0 + x @ result.beta
assert np.allclose(result.xi, np.maximum(abs(y - prediction) - .15, 0))
plt.figure(figsize=(7, 4))
plt.scatter(x[:, 0], y, s=18, label="Observed response")
plt.plot(x[:, 0], prediction, label="SVR prediction")
plt.fill_between(x[:, 0], prediction - .15, prediction + .15, alpha=.2, label="Epsilon tube")
plt.xlabel("Feature"); plt.ylabel("Response"); plt.legend(); plt.tight_layout()
plt.show()
```

![Linear regression surrounded by its epsilon-insensitive tube](../assets/examples/library-svr.png)

A larger `C` makes errors outside the tube more expensive. Setting epsilon to zero
produces absolute-error loss with a coefficient penalty; it does not produce
least-squares SVM. Both adapters raise an error when the requested fit fails to
converge, rather than returning an unfinished estimate as successful.

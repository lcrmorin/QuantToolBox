"""Conditional quantiles versus conditional means.

Learning goal
-------------
Fit several quantiles to the same predictors. Quantile regression minimizes asymmetric
absolute loss, not residual standard deviation; this design has no intercept.

Estimate conditional quantiles at levels 0.1 through 0.9 using a simulated
sample with three predictors and a fixed random seed.

Try it
------
Compare the quantile loss at each fitted coefficient vector.
"""

import numpy as np

from quanttoolbox.stats.regression.quantile import quantile_regression

rng = np.random.default_rng(0)
n, m = 100, 3
tau = np.arange(0.1, 0.91, 0.1)
x = 10 * rng.random((n, m))
b = 10 * rng.standard_normal(m)
sigma = 5.20
u = sigma * rng.standard_normal(n)
y = x @ b + u

beta, u_pos, v_neg = quantile_regression(y, x, tau)
res = y[:, None] - x @ beta

print("tau:", np.round(tau, 2))
print("beta (rows=predictors, cols=tau):")
print(np.round(beta, 4))
print("\nresidual std by tau:", np.round(np.std(res, axis=0), 4))

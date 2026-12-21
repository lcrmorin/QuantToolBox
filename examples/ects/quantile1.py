"""Quantiles as asymmetric-loss minimizers.

Learning goal
-------------
Minimize pinball loss for a scalar location. A finite-sample minimizer need not equal an
interpolated NumPy quantile; multiple minimizers can exist.

A fixed-seed normal sample allows comparison of pinball-loss minimization,
`np.quantile`, and the population normal quantile. The methods can differ in
finite samples because of interpolation and nonunique loss minimizers.

Try it
------
Try a small even-sized sample and inspect the loss between its middle observations.
"""

import numpy as np
from scipy.optimize import minimize_scalar

from quanttoolbox.stats.distributions import normal_ppf

rng = np.random.default_rng(0)
n_s = 1000
y = rng.standard_normal(n_s)

alpha = np.array([0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99])

# Empirical quantile via sorting
q1 = np.quantile(y, alpha)


def pinball_objective(q, data, a):
    u = data - q
    e = u > 0
    return a * np.sum(np.abs(u[e])) + (1 - a) * np.sum(np.abs(u[~e]))


q3 = np.array([minimize_scalar(pinball_objective, args=(y, a)).x for a in alpha])

# True Normal quantiles
q4_true = normal_ppf(alpha)

print(
    "alpha, empirical quantile (sorted), M-estimator quantile (pinball minimization), true Normal quantile:"
)
print(np.round(np.column_stack([alpha, q1, q3, q4_true]), 4))

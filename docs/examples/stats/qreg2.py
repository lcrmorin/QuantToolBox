"""Local polynomial quantile curves.

Learning goal
-------------
Estimate a curved conditional 95th percentile with local linear and quadratic fits. The
known conditional mean and quantile are different comparison curves.

Local linear and quadratic kernel fits estimate a nonlinear conditional mean
and 95th percentile. A fixed random seed makes comparisons with the known
population curves reproducible.

Try it
------
Change bandwidth and inspect errors near the boundaries separately.
"""

import numpy as np

from quanttoolbox.stats.regression.kernel import kernel_mean_regression, kernel_quantile_regression

rng = np.random.default_rng(123)
n = 500
x = rng.random(n)
y = rng.random(n) * (np.cos(2 * np.pi * x - np.pi) + 1)

tau = 0.95
p = 50
z = np.arange(0, 1 + 1e-9, 1 / (p - 1))[:p]

m0 = 0.5 * (np.cos(2 * np.pi * z - np.pi) + 1)
m1 = kernel_mean_regression(y, x, z, order=1)
m2 = kernel_mean_regression(y, x, z, order=2)

q0 = tau * (np.cos(2 * np.pi * z - np.pi) + 1)
q1 = kernel_quantile_regression(y, x, tau, z, order=1)
q2 = kernel_quantile_regression(y, x, tau, z, order=2)

print("z, population mean m0, local-linear m1, local-quadratic m2 (every 10th point):")
print(np.round(np.column_stack([z, m0, m1, m2])[::10], 4))
print("\nz, population q(0.95) q0, local-linear q1, local-quadratic q2 (every 10th point):")
print(np.round(np.column_stack([z, q0, q1, q2])[::10], 4))

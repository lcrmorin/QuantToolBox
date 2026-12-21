"""Monte Carlo comparison of OLS and LAD.

Learning goal
-------------
Compare coefficient distributions over repeated heteroskedastic samples. Their spread is
estimator variability, not the standard error of the Monte Carlo mean.

Repeated samples use heteroskedastic noise and a fixed random seed. The
reported means and standard deviations summarize the simulated sampling
distributions of the OLS and median-regression slope estimates.

Try it
------
Increase repetitions and separate simulation noise from differences between estimators.
"""

import numpy as np

from quanttoolbox.stats.regression.quantile import quantile_regression

rng = np.random.default_rng(0)
n_s = 2000
n_t = 200

b0, b1 = 0.1, 0.2
alpha = 0.50

beta_ols = np.zeros(n_s)
beta_lad = np.zeros(n_s)

for it in range(n_s):
    x = rng.standard_normal(n_t)
    sigma = 0.20 + 0.60 * rng.random(n_t)
    sigma = sigma**2.5
    u = sigma * rng.standard_normal(n_t)
    y = b0 + b1 * x + u

    design = np.column_stack([np.ones(n_t), x])
    beta = np.linalg.inv(design.T @ design) @ (design.T @ y)
    beta_ols[it] = beta[1]

    beta_q, _, _ = quantile_regression(y, design, alpha)
    beta_lad[it] = beta_q[1]

print("parameters      estimate      stderr")
print(f"OLS             {np.mean(beta_ols):.4f}        {np.std(beta_ols, ddof=1):.4f}")
print(f"LAD             {np.mean(beta_lad):.4f}        {np.std(beta_lad, ddof=1):.4f}")

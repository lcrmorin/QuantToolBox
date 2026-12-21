"""Iterative and exact quantile regression.

Learning goal
-------------
Compare an IRLS approximation with a linear-programming quantile fit. Check convergence
and asymmetric loss, not just rounded coefficients.

The fixed-seed simulation compares OLS, LAD, and quantile regression at
levels 0.5 and 0.90. `quantile_m_regression` uses an iterative approximation;
`quantile_regression` solves the linear program. Compare their achieved loss
as well as their coefficients.

Try it
------
Vary the target quantile and inspect the two objective values.
"""

import numpy as np

from quanttoolbox.econometrics.estimation import ols_estimation
from quanttoolbox.stats.regression.quantile import quantile_regression
from quanttoolbox.stats.regression.robust import lad_regression, quantile_m_regression

rng = np.random.default_rng(0)
n, k = 100, 3
beta_true = np.arange(1, k + 1, dtype=float)
sigma = 0.20

x = rng.random((n, k))
y = x @ beta_true + sigma * rng.standard_normal(n)

r_ols = ols_estimation(y, x)
u_ols = r_ols.residuals
print("OLS beta:", np.round(r_ols.beta, 4))

alpha = 0.50
beta_med, _, _ = quantile_regression(y, x, alpha)
print("\nMedian regression beta:", np.round(beta_med, 4))

r_lad = lad_regression(y, x)
# LAD's nonsmooth loss can make IRLS stop at its iteration limit.
# The median-regression LP above supplies an objective-value cross-check.
if not r_lad.converged:
    print("LAD IRLS reached its iteration limit; compare absolute loss with the LP fit.")

print("\nLAD regression beta:", np.round(r_lad.beta, 4), "converged:", r_lad.converged)

alpha = 0.90
r_qm = quantile_m_regression(y, x, alpha)
print(f"\nQuantile (alpha={alpha}) regression via IRLS M-estimator, beta:", np.round(r_qm.beta, 4))

beta_q, _, _ = quantile_regression(y, x, alpha)
print(f"Quantile (alpha={alpha}) regression via exact LP, beta:        ", np.round(beta_q, 4))

# Absolute-loss agreement can be useful even when IRLS has not met its stopping rule.
loss_lp = np.abs(y - x @ beta_med).sum()
loss_irls = np.abs(y - x @ r_lad.beta).sum()
print("LAD absolute loss, LP / IRLS:", loss_lp, loss_irls)

"""Uncertainty estimates for regression.

Learning goal
-------------
Compare OLS and Gaussian maximum likelihood with Hessian, outer-product, and sandwich
covariance estimates. Coefficient estimates and their standard errors answer different
questions.

`ml_estimation` selects Hessian, score outer-product, and sandwich covariance
estimates with `cov="hessian"`, `"opg"`, and `"hc"`. The Gaussian
log-density is defined below, and the simulation uses a fixed random seed.

Try it
------
Increase the sample size and compare the scale of the standard errors.
"""

import numpy as np

from quanttoolbox.econometrics.estimation import ml_estimation

rng = np.random.default_rng(0)
n = 100
beta_true = np.array([1.0, 2.0])
sigma_true = 0.20
x = 10 * (rng.random((n, 2)) - 0.5)
u = sigma_true * rng.standard_normal(n)
y = x @ beta_true + u

beta_hat = np.linalg.lstsq(x, y, rcond=None)[0]
u_hat = y - x @ beta_hat
# Residual degrees of freedom are n - k, even without an intercept.
sigma_hat = np.sqrt((u_hat @ u_hat) / (n - x.shape[1]))
cov_beta = (sigma_hat**2) * np.linalg.inv(x.T @ x)
stderr_ols = np.sqrt(np.diag(cov_beta))

print("OLS: beta_true, beta_hat, stderr")
print(np.round(np.column_stack([beta_true, beta_hat, stderr_ols]), 4))


def logpdf(theta, y, x):
    k = x.shape[1]
    beta = theta[:k]
    sigma2 = theta[k] ** 2
    u = y - x @ beta
    return -0.5 * np.log(2 * np.pi) - 0.5 * np.log(sigma2) - 0.5 * (u**2) / sigma2


sv = np.concatenate([beta_true, [sigma_true]])

r_hess = ml_estimation(lambda th: logpdf(th, y, x), sv, cov="hessian")
r_opg = ml_estimation(lambda th: logpdf(th, y, x), sv, cov="opg")
r_hc = ml_estimation(lambda th: logpdf(th, y, x), sv, cov="hc")

print("\nMLE (Gaussian log-likelihood): sv, theta, stderr(hessian), stderr(opg), stderr(hc)")
print(
    np.round(
        np.column_stack([sv, r_hess.theta, r_hess.stderr, r_opg.stderr, r_hc.stderr]),
        4,
    )
)
print("\nconverged:", r_hess.converged, r_opg.converged, r_hc.converged)

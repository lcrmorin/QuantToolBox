"""Estimating changing regression coefficients.

Learning goal
-------------
Fit noise parameters, then inspect one-step predicted states. Predicted states precede
the current observation; filtered states incorporate it.

The 200-observation simulation has
`y_t = b0_t + x1_t * b1_t + u_t`, with random-walk coefficients starting at
10 and 4. A fixed seed makes the simulation reproducible.

`scipy.optimize.minimize` with L-BFGS-B fits the initial state and noise
scales under box constraints. The observation scale is bounded below by
1e-5 and the two state scales by 1e-4; all have an upper bound of 100.
Squaring the scales gives variances. The initial state covariance equals
the per-period state innovation covariance, an explicit modeling assumption.

Try it
------
Compare a_pred with a_filt to see the effect of each observation.
"""

import numpy as np
from scipy.optimize import minimize

from quanttoolbox.econometrics.kalman import StateSpaceModel, kalman_filter

rng = np.random.default_rng(0)
nobs = 200

b0 = 10.0 + np.cumsum(1.5 * rng.standard_normal(nobs))
b1 = 4.0 + np.cumsum(0.2 * rng.standard_normal(nobs))

x0 = np.ones(nobs)
x1 = 25.0 * rng.standard_normal(nobs)
u = 2.0 * rng.standard_normal(nobs)
y = x0 * b0 + x1 * b1 + u

z = np.zeros((1, 2, nobs))
z[0, 0, :] = x0
z[0, 1, :] = x1
d = np.zeros((1, nobs))
t_mat = np.repeat(np.eye(2)[:, :, None], nobs, axis=2)
c = np.zeros((2, nobs))
r_mat = np.repeat(np.eye(2)[:, :, None], nobs, axis=2)


def _neg_sum_logl(theta: np.ndarray) -> float:
    th = theta.copy()
    th[2:5] = th[2:5] ** 2
    a0 = th[0:2]
    p0 = np.diag(th[3:5])
    h = np.full((1, 1, nobs), th[2])
    q = np.repeat(p0[:, :, None], nobs, axis=2)
    ssm = StateSpaceModel(z=z, d=d, h=h, t=t_mat, c=c, r=r_mat, q=q)
    result = kalman_filter(ssm, y[:, None], a0, p0)
    return -float(np.sum(result.log_l))


sv = np.ones(5)
lb = np.array([-10.0, -10.0, 0.00001, 0.0001, 0.0001])
ub = np.array([10.0, 10.0, 100.0, 100.0, 100.0])

opt_result = minimize(_neg_sum_logl, sv, method="L-BFGS-B", bounds=list(zip(lb, ub, strict=True)))
print("optimizer converged:", opt_result.success, "message:", opt_result.message)
theta = opt_result.x.copy()
theta[2:5] = theta[2:5] ** 2

print("theta (a0_1, a0_2, sigma_epsilon^2, sigma_b0^2, sigma_b1^2):", np.round(theta, 4))

a0 = theta[0:2]
p0 = np.diag(theta[3:5])
h = np.full((1, 1, nobs), theta[2])
q = np.repeat(p0[:, :, None], nobs, axis=2)
ssm = StateSpaceModel(z=z, d=d, h=h, t=t_mat, c=c, r=r_mat, q=q)
result = kalman_filter(ssm, y[:, None], a0, p0)
a_cond = result.a_pred

s = np.arange(1, nobs + 1)
print("\ns, true b0, predicted b0, true b1, predicted b1 -- first/last 10:")
print(np.round(np.column_stack([s, b0, a_cond[:, 0], b1, a_cond[:, 1]])[:10], 4))
print(np.round(np.column_stack([s, b0, a_cond[:, 0], b1, a_cond[:, 1]])[-10:], 4))

"""Cross-checking a tracking-error solution.

Learning goal
-------------
Compare direct quadratic programming with the portfolio wrapper and target-based
formulation. Agreement checks the formulation, not future investment performance.

Use the four-asset setup from `test_bl5.py`. Compare a direct QP with
`te_portfolio` at fixed gamma, then give `te_target_portfolio` the tracking
error that solution achieves.

The direct QP uses Hessian `covMatrix` and linear reward
`gamma0 * mu + covMatrix @ x0`, matching the benchmark-relative objective
inside `te_portfolio`.

Try it
------
Change the benchmark and compare achieved tracking error again.
"""

import numpy as np

from quanttoolbox.linalg.special_matrices import xpnd
from quanttoolbox.optim.quadprog import solve_qp
from quanttoolbox.portfolio.tracking_error import te_portfolio, te_target_portfolio
from quanttoolbox.stats.moments import corr_to_cov

mu = np.array([0.03, 0.03, 0.08, 0.07])
sigma = np.array([0.06, 0.07, 0.18, 0.17])
rho = xpnd(np.array([1.00, 0.50, 1.00, -0.40, -0.40, 1.00, -0.40, -0.40, 0.80, 1.00]), method=1)
cov_matrix = corr_to_cov(sigma, rho)
print("Sigma_hat =\n", np.round(100 * cov_matrix, 2))

x0 = np.array([0.40, 0.40, 0.10, 0.10])
gamma0 = 0.0422

# Solve the benchmark-relative quadratic objective directly.
x_raw = solve_qp(
    cov_matrix,
    gamma0 * mu + cov_matrix @ x0,
    a_eq=np.ones((1, 4)),
    b_eq=np.array([1.0]),
    lb=0.0,
    ub=1.0,
)
print("x (raw quadprog) =", np.round(x_raw, 6))

# Same QP via te_portfolio -- should match x_raw exactly.
res = te_portfolio(
    x0, mu, cov_matrix, gamma=gamma0, a_eq=np.ones((1, 4)), b_eq=np.array([1.0]), lb=0.0, ub=1.0
)
te_x = np.sqrt((res.weights - x0) @ cov_matrix @ (res.weights - x0))
ir_x = res.active_return / te_x
print("x0 =", x0, " x (te_portfolio) =", np.round(res.weights, 6))
print(f"te(x) = {100 * te_x:.2f}   IR = {ir_x:.4f}")

# Cross-check: te_target_portfolio's sigma-problem, targeting the tracking
# error the fixed-gamma solution above actually achieves, should recover
# gamma0 (and the same portfolio) via bisection.
target_res = te_target_portfolio(
    x0,
    mu,
    cov_matrix,
    te_x,
    problem="sigma",
    a_eq=np.ones((1, 4)),
    b_eq=np.array([1.0]),
    lb=0.0,
    ub=1.0,
)[0]
print(
    f"cross-check: gamma from te_target_portfolio={target_res.gamma:.4f} "
    f"(vs gamma0={gamma0}), weights match={np.allclose(target_res.weights, res.weights, atol=1e-4)}"
)

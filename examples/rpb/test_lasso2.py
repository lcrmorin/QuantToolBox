"""Static and reference-based regularization.

Learning goal
-------------
Compare penalties toward zero with penalties toward existing equal-weight holdings.
Budget constraints and penalty targets both affect the interpretation.

Following Roncalli (2013), *Introduction to Risk Parity and Budgeting*,
Example 1, page 53, evaluate representative penalty strengths for four
cases: L2 or L1 penalties toward zero with a budget constraint, and toward
equal weights without a budget constraint.

`solve_qp` expresses the L1 penalty directly through CVXPY. An independent
Octave comparison was inconclusive because its variable-splitting QP
returned infeasible or degenerate results for the L1 cases. Do not treat
this example as evidence of agreement with that implementation.

Try it
------
Set penalties to zero before attributing any difference to regularization.
"""

import numpy as np

from quanttoolbox.linalg.special_matrices import xpnd
from quanttoolbox.optim.quadprog import solve_qp
from quanttoolbox.stats.moments import corr_to_cov

mu = np.array([0.05, 0.06, 0.08, 0.06])
sigma = np.array([0.15, 0.20, 0.25, 0.30])
rho = xpnd(np.array([1.00, 0.10, 1.00, 0.40, 0.70, 1.00, 0.50, 0.40, 0.80, 1.00]), method=1)
cov_matrix = corr_to_cov(sigma, rho)
n = 4
x0 = np.full(n, 1 / n)
gamma_x = 0.5
a_eq, b_eq = np.ones((1, n)), np.array([1.0])

lambda_ridge_grid = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
lambda_lasso_grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]) / 100

print("Ridge (Static, toward zero, budget constrained):")
for lam in lambda_ridge_grid:
    x = solve_qp(
        cov_matrix,
        gamma_x * mu,
        a_eq=a_eq,
        b_eq=b_eq,
        lb=-100.0,
        ub=100.0,
        ridge_penalty=(lam * np.eye(n), np.zeros(n)),
    )
    print(f"  lambda={lam:.2f}  w={np.round(100 * x, 2)}")

print("Ridge (Dynamic, toward equal-weight, no budget constraint):")
for lam in lambda_ridge_grid:
    x = solve_qp(cov_matrix, gamma_x * mu, lb=-100.0, ub=100.0, ridge_penalty=(lam * np.eye(n), x0))
    print(f"  lambda={lam:.2f}  w={np.round(100 * x, 2)}")

print("Lasso (Static, toward zero, budget constrained):")
for lam in lambda_lasso_grid:
    x = solve_qp(
        cov_matrix,
        gamma_x * mu,
        a_eq=a_eq,
        b_eq=b_eq,
        lb=-100.0,
        ub=100.0,
        lasso_penalty=(lam * np.ones(n), np.zeros(n)),
    )
    print(f"  lambda={100 * lam:.2f}  w={np.round(100 * x, 2)}")

print("Lasso (Dynamic, toward equal-weight, no budget constraint):")
for lam in lambda_lasso_grid:
    x = solve_qp(
        cov_matrix, gamma_x * mu, lb=-100.0, ub=100.0, lasso_penalty=(lam * np.ones(n), x0)
    )
    print(f"  lambda={100 * lam:.2f}  w={np.round(100 * x, 2)}")

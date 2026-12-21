"""Comparing views at matched volatility.

Learning goal
-------------
Match each portfolio to benchmark volatility before comparing active returns. The
historical alpha/portfolio-volatility ratio is not the usual information ratio
alpha/tracking-error.

The five view scenarios follow Roncalli (2013), *Introduction to Risk Parity
and Budgeting*, pages 24–26. Each portfolio targets the benchmark's
volatility. The output reports weights, expected return, volatility, and
active return.

The column labelled `100*IR` is 100 times active return divided by the
portfolio's own volatility. This historical convention matches the book's
table; it is not the usual information ratio, whose denominator is tracking
error.

Try it
------
Compute alpha divided by tracking error and compare it with the historical ratio.
"""

import numpy as np

from quanttoolbox.linalg.special_matrices import xpnd
from quanttoolbox.portfolio.black_litterman import black_litterman_moments, implied_risk_premia
from quanttoolbox.portfolio.mean_variance import mvo_target_portfolio
from quanttoolbox.stats.moments import corr_to_cov

mu = np.array([0.05, 0.06, 0.08, 0.06])
sigma = np.array([0.15, 0.20, 0.25, 0.30])
rho = xpnd(np.array([1.00, 0.10, 1.00, 0.40, 0.70, 1.00, 0.50, 0.40, 0.80, 1.00]), method=1)
cov_matrix = corr_to_cov(sigma, rho)

x0 = np.array([0.40, 0.30, 0.20, 0.10])
sigma0 = np.sqrt(x0 @ cov_matrix @ x0)
r = 0.03
irp = implied_risk_premia(x0, cov_matrix, 0.25)
mu_tilde = r + irp.pi

print(f"x0={np.round(100 * x0, 2)}  mu0={100 * (x0 @ mu_tilde):.2f}  sigma0={100 * sigma0:.2f}")

# (P, Q, Omega, tau) for the 5 view scenarios
p_matrix = np.array([[1, 0, 0, 0], [0, 1, -1, 0]], dtype=float)
scenarios = [
    (np.array([0.04, -0.01]), np.diag([0.10**2, 0.05**2]), 1.0),
    (np.array([0.07, -0.01]), np.diag([0.10**2, 0.05**2]), 1.0),
    (np.array([0.04, -0.01]), np.diag([0.20**2, 0.20**2]), 1.0),
    (np.array([0.04, -0.01]), np.diag([0.10**2, 0.05**2]), 0.10),
    (np.array([0.04, -0.01]), np.diag([0.10**2, 0.05**2]), 0.01),
]

for i, (q, omega, tau) in enumerate(scenarios, start=1):
    bl = black_litterman_moments(mu_tilde, tau * cov_matrix, p_matrix, q, omega)
    res = mvo_target_portfolio(bl.mu_bar, cov_matrix, sigma0, problem="sigma", lb=0.0, ub=1.0)[0]
    alpha = (res.weights - x0) @ bl.mu_bar
    te = np.sqrt((res.weights - x0) @ cov_matrix @ (res.weights - x0))
    ir = alpha / res.volatility
    print(
        f"scenario {i}: gamma={res.gamma:.3f}  w={np.round(100 * res.weights, 2)}  "
        f"mu={100 * res.expected_return:.2f}  sigma={100 * res.volatility:.2f}  "
        f"alpha={100 * alpha:.2f}  te={100 * te:.2f}  100*IR={100 * ir:.2f}"
    )

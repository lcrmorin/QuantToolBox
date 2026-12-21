"""Long-only and capped frontiers.

Learning goal
-------------
Compare broad signed bounds, long-only weights, and a 40 percent cap. Constraints alter
the feasible risk-return set and may make targets unattainable.

The constrained-frontier comparison follows Roncalli (2013), *Introduction
to Risk Parity and Budgeting*, Example 1, page 10. Compare broad signed
bounds, long-only weights, and long-only weights capped at 40 percent.

Always check the achieved volatility against the requested target. The
source audit in `docs/matlab_bugs_found.md` documents how an unset stopping
tolerance can silently prevent target matching; the solver here receives
an explicit tolerance.

Try it
------
Check achieved volatility and weight bounds for each target.
"""

import numpy as np

from quanttoolbox.linalg.special_matrices import xpnd
from quanttoolbox.portfolio.mean_variance import mvo_target_portfolio
from quanttoolbox.stats.moments import corr_to_cov

mu = np.array([0.05, 0.06, 0.08, 0.06])
sigma = np.array([0.15, 0.20, 0.25, 0.30])
rho = xpnd(np.array([1.00, 0.10, 1.00, 0.40, 0.70, 1.00, 0.50, 0.40, 0.80, 1.00]), method=1)
cov_matrix = corr_to_cov(sigma, rho)

sigma_targets = np.array([15.00, 20.00]) / 100

bound_configs = {
    "x1 (lb=-100, ub=100)": (-100.0, 100.0),
    "x2 (lb=0, ub=100, long-only)": (0.0, 100.0),
    "x3 (lb=0, ub=40, long-only, capped)": (0.0, 0.40),
}

for label, (lb, ub) in bound_configs.items():
    print(f"{label}:")
    results = mvo_target_portfolio(mu, cov_matrix, sigma_targets, problem="sigma", lb=lb, ub=ub)
    for target, r in zip(sigma_targets, results, strict=False):
        print(
            f"  target_sigma={100 * target:5.2f}  gamma={r.gamma:6.3f}  mu={100 * r.expected_return:6.2f}  "
            f"sigma={100 * r.volatility:6.2f}  w={np.round(100 * r.weights, 2)}"
        )

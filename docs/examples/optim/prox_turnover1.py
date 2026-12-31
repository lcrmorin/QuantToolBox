"""Penalty versus turnover budget.

A soft threshold penalizes the size of trades. An L1 projection limits the
total absolute trade. Use the same number for both and compare the results
from two starting portfolios. The target vector is unconstrained, so this
example isolates the trade limit without requiring weights to sum to one.

Method 1 projects by sorting trade sizes. Method 2 subtracts the proximal
map of the infinity norm. They should return the same constrained trades.
"""

import numpy as np

from quanttoolbox.optim.projection import projection_l1
from quanttoolbox.optim.proximal import soft_thresholding

rng = np.random.default_rng(0)
target = 5 * (rng.random(10) - 0.5)

for start, limit in [(np.zeros(10), 1.20), (np.full(10, 0.1), 2.00)]:
    trades = target - start
    penalized = soft_thresholding(trades, limit)
    projected = projection_l1(trades, limit, method=1)
    alternative = projection_l1(trades, limit, method=2)
    np.testing.assert_allclose(projected, alternative, atol=1e-12)
    np.testing.assert_allclose(np.abs(projected).sum(), min(limit, np.abs(trades).sum()))

    print("Initial weight per asset", start[0], "Penalty or budget", limit)
    print("Holdings after trading (target, penalty, projection 1, projection 2)")
    print(np.column_stack([target, start + penalized, start + projected, start + alternative]))
    print("Total absolute trades with penalty", np.abs(penalized).sum())
    print("Total absolute trades with budget", np.abs(projected).sum())

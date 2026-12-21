"""Watch a carbon cap reshape a portfolio while reusing the same QP structure.

The inputs are a small synthetic illustration, not an investment recommendation.
The left plot shows the allocations; the right shows when the cap becomes active.
Only the inequality's right-hand side changes between solves. The covariance,
budget row, intensity row and long-only bounds remain fixed.
"""

import matplotlib.pyplot as plt
import numpy as np

from quanttoolbox.optim.quadprog import ReusableQP

cov = np.diag([0.15, 0.20, 0.25]) ** 2
mu = np.array([0.04, 0.06, 0.09])
intensity = np.array([20.0, 80.0, 160.0])
caps = np.linspace(25, 150, 51)
problem = ReusableQP(
    cov,
    default_budget_constraint=True,
    c_ineq=intensity[None, :],
    d_ineq=np.array([150.0]),
    lb=0.0,
    ub=1.0,
)
weights = np.array([problem.solve(mu, d_ineq=np.array([cap])) for cap in caps])
achieved = weights @ intensity
np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-7)
assert weights.min() >= -1e-7
assert np.max(achieved - caps) <= 1e-7

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for i, label in enumerate(["Low intensity", "Medium intensity", "High intensity"]):
    axes[0].plot(caps, weights[:, i], label=label)
axes[0].set(
    xlabel="Carbon-intensity cap", ylabel="Portfolio weight", title="Allocations respond to the cap"
)
axes[0].legend()
axes[1].plot(caps, achieved, label="Portfolio intensity")
axes[1].plot(caps, caps, "--", color="gray", label="Allowed cap")
axes[1].set(
    xlabel="Carbon-intensity cap", ylabel="Carbon intensity", title="Binding and slack constraints"
)
axes[1].legend()
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.set_facecolor("white")
print("Last solve:", problem.last_info)
print("Largest carbon-cap violation:", max(0.0, float(np.max(achieved - caps))))
if plt.get_backend().lower() != "agg":
    plt.show()

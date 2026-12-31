# How does a ban on short sales change the portfolio?

Four assets have expected annual returns of 5%, 6%, 8% and 6%.
Asset 4 has the same expected return as asset 2 and higher volatility.
Will it receive a positive weight, a zero weight or a short position?

## Compare two solutions at the same return weight

`mvo_portfolio` minimizes `0.5 * w @ cov @ w - gamma * mu @ w`.
Increasing `gamma` puts **more weight on expected return**. At zero the
solver minimizes variance. For positive `gamma`, dividing the objective by
`gamma` gives the usual risk-aversion coefficient `1 / gamma` on half the
variance. For instance, `gamma=0.5` corresponds to risk aversion of 2.

Supply annual returns and volatilities as decimals. `xpnd` reconstructs
the correlation matrix from its lower triangle, entered row by row.

```python
import numpy as np
from quanttoolbox.linalg.special_matrices import xpnd
from quanttoolbox.stats.moments import corr_to_cov
from quanttoolbox.portfolio.mean_variance import mvo_portfolio, minvar_portfolio

mu = np.array([0.05, 0.06, 0.08, 0.06])
sigma = np.array([0.15, 0.20, 0.25, 0.30])
rho_vech = np.array([1.00, 0.10, 1.00, 0.40, 0.70, 1.00, 0.50, 0.40, 0.80, 1.00])
rho = xpnd(rho_vech, method=1)
cov_matrix = corr_to_cov(sigma, rho)

mvo = mvo_portfolio(mu, cov_matrix, gamma=0.5)
long_only = mvo_portfolio(mu, cov_matrix, gamma=0.5, lb=0.0, ub=1.0)
for p in (mvo, long_only):
    print("Weights (%)", (100 * p.weights).round(2))
    print(f"Return {p.expected_return:.2%}, volatility {p.volatility:.2%}, "
          f"gross exposure {np.abs(p.weights).sum():.2%}")
    assert np.isclose(p.weights.sum(), 1)
```

| Annual model estimates and exposures | Shorts allowed | Long only |
|---|---:|---:|
| Expected return | 6.62% | 5.88% |
| Volatility | 15.23% | 14.03% |
| Weight in asset 4 | −38.48% | 0.00% |
| Gross exposure | 176.95% | 100.00% |

![Asset 4 is sold short to fund larger positions in other assets. A long-only constraint changes all four weights.](../assets/examples/mean-variance-weights.png)

??? example "Show the change in all four holdings"

    ```python
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    x = np.arange(4)
    for dx, p, color, label in [
        (-0.19, mvo, "#2466a0", "Shorts allowed"),
        (0.19, long_only, "#007569", "Long only"),
    ]:
        values = 100 * p.weights
        bars = ax.bar(x + dx, values, width=0.38, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.1f}" if abs(v) > 0.05 else "0" for v in values],
                     padding=3, fontsize=9)
    ax.axhline(0, color="0.35", lw=0.8)
    ax.set(xticks=x, xticklabels=["Asset 1", "Asset 2", "Asset 3", "Asset 4"],
           ylabel="Portfolio weight (%)", ylim=(-55, 80))
    ax.legend(loc="lower left", ncols=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()
    ```

Both portfolios have 100% net exposure. The first sells asset 4 short,
financing about 138.48% in long positions. Gross exposure adds the absolute
sizes of both sides. Prohibiting short sales also moves asset 3 from 62.21%
to 19.62%. Simply setting a negative holding to zero would miss this change.

## Vary the reward for return

`mvo_frontier` solves a series of problems using a fixed covariance and
constraints. The dots mark the two portfolios in the table. The chart on
the right follows the long-only weights as the return weight increases.

![Annual return and volatility rise with gamma. Long-only weights change slope when holdings reach zero.](../assets/examples/mean-variance-frontier.png)

??? example "Trace both frontiers and the long-only weights"

    ```python
    import matplotlib.pyplot as plt
    from quanttoolbox.portfolio.mean_variance import mvo_frontier

    gammas = np.linspace(0, 1, 61)
    signed = mvo_frontier(mu, cov_matrix, gammas)
    positive = mvo_frontier(mu, cov_matrix, gammas, lb=0., ub=1.)
    weights = np.array([p.weights for p in positive])
    np.testing.assert_allclose(signed[30].weights, mvo.weights, atol=1e-6)
    np.testing.assert_allclose(weights[30], long_only.weights, atol=1e-6)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for portfolios, label, color in [
        (signed, "Shorts allowed", "#2466a0"), (positive, "Long only", "#007569"),
    ]:
        axes[0].plot(
            [100 * p.volatility for p in portfolios],
            [100 * p.expected_return for p in portfolios],
            label=label, color=color, lw=2,
        )
        p = portfolios[30]
        axes[0].scatter(100*p.volatility, 100*p.expected_return, color=color, zorder=3)
    axes[0].set(xlabel="Annual volatility (%)", ylabel="Expected annual return (%)",
                title="Dots mark γ = 0.5")
    for j, color in enumerate(["#2466a0", "#007569", "#be5328", "#765d94"]):
        axes[1].plot(gammas, 100*weights[:, j], label=f"Asset {j + 1}", color=color, lw=2)
    axes[1].axvline(0.5, color="0.4", ls=":", lw=1)
    axes[1].set(xlabel="Return weight γ", ylabel="Capital weight (%)",
                title="Long-only allocations")
    for ax in axes:
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    plt.show()
    ```

The unconstrained portfolio already has short positions at minimum
variance. The long-only portfolio starts at a higher volatility. As
`gamma` rises, asset 3 eventually receives the largest long-only weight.
These are model expectations for a fixed set of inputs.

## Minimize total risk or active risk?

Minimum variance measures fluctuations in the portfolio itself.
Minimum tracking error measures fluctuations in its return **relative to
a benchmark**. If the benchmark is feasible, holding it exactly gives zero
tracking error even when its own volatility is substantial.

```python
from quanttoolbox.portfolio.tracking_error import minimum_te_portfolio

minvar = minvar_portfolio(cov_matrix)
benchmark = np.full(4, 0.25)
te = minimum_te_portfolio(benchmark, cov_matrix)
print(f"Minimum volatility {minvar.volatility:.2%}")
print(f"Benchmark volatility {np.sqrt(benchmark @ cov_matrix @ benchmark):.2%}")
print(f"Minimum tracking error {te.tracking_error:.2%}")
np.testing.assert_allclose(te.weights, benchmark, atol=1e-6)
```

<a id="turnover"></a>

## What if we can only trade a quarter of the portfolio?

Start from the equal-weight benchmark. Keep the budget constraint, allow
short sales and set `gamma=1`. Selling 25% of the portfolio and reinvesting
the proceeds changes the weights by 50% in total absolute value. The
turnover limit in `solve_qp` counts both sides of each trade.

```python
from quanttoolbox.optim.quadprog import solve_qp

free = solve_qp(cov_matrix, mu, default_budget_constraint=True)
limited = solve_qp(cov_matrix, mu, default_budget_constraint=True,
                   turnover=(benchmark, 0.50))
for weights in (free, limited):
    print(weights.round(3), "Total traded", np.abs(weights - benchmark).sum().round(4))
np.testing.assert_allclose(limited, [0.25, 0.25, 0.50, 0.00], atol=1e-6)
```

The unconstrained trade would move **292.65%** of portfolio value across
buys and sells. With the cap, the optimizer sells the entire position in
asset 4 to buy asset 3 and leaves the other two weights unchanged.
See [projections and penalties](projections.md) for the geometry of a limit
and [trading costs](trading_costs.md) for the effect on realized wealth.

Continue with [a binding constraint](constraints.md) or use the same
covariance matrix to [combine forecasts with market-implied returns](black_litterman.md).
[Chapter 3](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/03a_esg_risk_and_factors.ipynb)
derives the portfolio decomposition.

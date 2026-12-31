# What are the return and risk of a 50/50 portfolio?

Suppose asset A has an expected annual return of 4% and a volatility of
10%. For B the figures are 8% and 20%. Assume the returns are uncorrelated.
What happens if we invest half in each?

## Calculate return and risk

Use decimal rates and keep the assets in the same order throughout.
`corr_to_cov` combines the volatilities and the correlation matrix.
The two ones on the diagonal are each asset's correlation with itself.

```python
import numpy as np
from quanttoolbox.stats.moments import corr_to_cov

mu = np.array([0.04, 0.08])
vol = np.array([0.10, 0.20])
cov = corr_to_cov(vol, np.eye(2))
w = np.array([0.50, 0.50])

print(f"Expected return = {w @ mu:.2%}")
print(f"Volatility = {np.sqrt(w @ cov @ w):.2%}")
```

The expected return is the weighted average, **6%**. To get volatility,
first calculate the portfolio variance, `w @ cov @ w`, then take its square
root. That gives **11.18%**. Averaging the two volatilities would give 15%,
the result for perfectly correlated returns.

## Which mix has the lowest volatility?

Let the weights vary between zero and one while keeping the same two assets.
The minimum-variance solver needs only the covariance matrix. Use the
return estimates separately to see what the new weights imply.

```python
from quanttoolbox.portfolio.mean_variance import minvar_portfolio

best = minvar_portfolio(cov, lb=0.0, ub=1.0).weights
print(f"A = {best[0]:.0%}, B = {best[1]:.0%}")
print(f"Expected return = {best @ mu:.2%}")
print(f"Volatility = {np.sqrt(best @ cov @ best):.2%}")
```

![As the share of B rises, expected return increases steadily. Volatility reaches a minimum at 20% in B and then rises.](../assets/examples/basics-portfolio.png)

??? example "Plot return and volatility for every mix"

    ```python
    import matplotlib.pyplot as plt

    share = np.linspace(0, 1, 101)
    weights = np.column_stack([1 - share, share])
    returns = weights @ mu
    risks = np.array([np.sqrt(mix @ cov @ mix) for mix in weights])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, values, label in zip(axes, [returns, risks],
                                 ["Expected return", "Volatility"], strict=True):
        ax.plot(100 * share, 100 * values, lw=2, color="#2466a0")
        for mix, color, name in [(w, "#be5328", "50/50"), (best, "#007569", "Minimum risk")]:
            x = 100 * mix[1]
            y = 100 * np.interp(mix[1], share, values)
            ax.scatter(x, y, color=color, zorder=3)
            offset = 0 if label == "Volatility" and name == "Minimum risk" else -16
            ax.annotate(f"{name}\n{y:.2f}%", (x, y), xytext=(offset, 14),
                        textcoords="offset points", ha="center", color=color, fontsize=9)
        ax.set(xlabel="Weight in B (%)", title=label, ylabel="Annual return (%)" if label == "Expected return" else "Annual volatility (%)",
               xticks=[0, 20, 50, 75, 100])
        ax.grid(axis="y", alpha=.2)
    plt.show()
    ```

Moving from 50% to **20% in B** brings volatility down to **8.94%** and
expected return down to **4.80%**. Even though B is the riskier asset,
holding a little of it reduces risk compared with holding only A.

Next, [allow short sales in a four-asset portfolio](mean_variance.md)
or [measure each asset's share of risk](risk_budgeting.md). The pre-course
shows [what happens when the asset labels are out of order](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/00_tutorial.ipynb#portfolio-labels).

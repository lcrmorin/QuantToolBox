# Rebalancing, drift and trading costs

You split 100 equally between two assets. The first rises 20% while the
second falls 20%. You now hold 60 in asset A and 40 in asset B.
Is it worth trading back to equal weights?

<a id="change-one-closing-price-path"></a>

## What if prices reverse?

On 5 March, A trades at 120 and B at 80. To restore equal weights, sell
10 worth of A and invest the proceeds in B. The new holdings earn the
**next** return. Set trading fees to zero for now.

Compare two possibilities. Both prices could return to 100, or A could
keep rising while B keeps falling. Buy and hold finishes at 100 in either
case because the two price changes offset each other.

```python
import numpy as np
import pandas as pd
from quanttoolbox.backtest.reporting import generate_backtest

dates = pd.bdate_range("2025-03-03", periods=5)
paths = {
    "Reversal": np.array([[100, 100], [110, 90], [120, 80], [110, 90], [100, 100]]),
    "Continuation": np.array([[100, 100], [110, 90], [120, 80], [130, 70], [140, 60]]),
}
target = np.full((len(dates), 2), 0.5)
wealth = {}
for name, prices in paths.items():
    hold = generate_backtest(dates, target, prices, dates[:1])
    reset = generate_backtest(dates, target, prices, dates[[0, 2]])
    wealth[name] = hold.backtest, reset.backtest
    print(name, f"buy and hold {hold.backtest[-1]:.2f}, rebalance {reset.backtest[-1]:.2f}")
```

![After the same trade on 5 March, the portfolio ends at 104.17 if prices reverse and 95.83 if the trend continues. Buy and hold ends at 100 either way.](../assets/examples/trading-drift.png)

??? example "Compare both price paths and both strategies"

    ```python
    import matplotlib.pyplot as plt

    day = np.arange(len(dates))
    fig, axes = plt.subplots(2, 2, figsize=(9, 5), sharex=True, sharey="row",
                             layout="constrained")
    for col, (name, prices) in enumerate(paths.items()):
        top, lower = axes[:, col]
        top.set_title(name)
        top.plot(day, prices[:, 0], color="#2466a0", marker="o", label="Asset A")
        top.plot(day, prices[:, 1], color="#be5328", marker="o", label="Asset B")
        held, reset = wealth[name]
        lower.plot(day, held, color="#2466a0", ls="--", label="Buy and hold")
        lower.plot(day, reset, color="#007569", marker="o", label="Rebalance")
        lower.annotate(f"{reset[-1]:.2f}", (day[-1], reset[-1]),
                       xytext=(-10, 8 if reset[-1] > 100 else -8), textcoords="offset points", ha="right",
                       va="center", color="#00574e", weight="bold")
        lower.set(ylim=(94, 106), xticks=day, xticklabels=dates.strftime("%d %b"))
        for ax in (top, lower):
            ax.axvline(2, color="0.5", ls=":", lw=1.2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Price")
    axes[1, 0].set_ylabel("Wealth from 100")
    axes[0, 0].legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
    axes[1, 0].legend(loc="lower left", framealpha=1, edgecolor="none", ncols=2, fontsize=9)
    plt.show()
    ```

The reset leaves `50 / 120` shares of A and `50 / 80` shares of B.
If both prices return to 100, the extra shares of B lift wealth to
**104.17**. If A reaches 140 and B drops to 60, the same trade leaves
**95.83**. The dotted lines mark the trade date in both scenarios.

## How much of wealth goes to trading?

Now hold prices flat. Move from 50% to 75% in asset A, then back. Charge
50 basis points (0.5%) on each dollar bought or sold. The initial
allocation is free. The last close values existing holdings.

```python
flat = np.ones_like(target)
positions = target.copy()
positions[1:3] = [.75, .25]
schedule = dates[[0, 1, 3]]
gross = generate_backtest(dates, positions, flat, schedule)
net = generate_backtest(dates, positions, flat, schedule, tc_bid_ask=[.005, .005])
print("Fees", net.transaction_costs.round(4))
np.testing.assert_allclose(net.backtest, 100 - net.transaction_costs.cumsum())
```

![With flat prices wealth falls only on the two trading dates, with the amount paid shown below](../assets/examples/trading-fees.png)

??? example "Isolate the fee with flat prices"

    ```python
    import matplotlib.pyplot as plt

    day = np.arange(len(dates))
    ticks = dates.strftime("%d %b").tolist()
    ticks[0] += "\nAllocate"
    ticks[-1] += "\nValue"
    fig, (top, lower) = plt.subplots(2, 1, figsize=(7, 4), sharex=True, layout="constrained")
    top.step(day, gross.backtest, where="post", label="Before costs", color="#2466a0")
    top.step(day, net.backtest, where="post", label="After costs", lw=2, color="#007569")
    top.set_ylabel("Wealth")
    top.set_ylim(99.45, 100.05)
    top.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    lower.bar(day, net.transaction_costs, color="#be5328", width=0.45)
    lower.set(ylabel="Fee paid", xticks=day, xticklabels=ticks)
    for ax in (top, lower):
        ax.spines[["top", "right"]].set_visible(False)
    plt.show()
    ```

Turnover counts purchases and sales. A 25 percentage-point switch trades
about 50% of wealth. A quick estimate of each fee is `100 × 0.50 × 0.005`,
or 0.25. Funding each new position from wealth after fees gives two charges
of about 0.2494 and final wealth of **99.50**.

For timing, see [decision dates](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/00_tutorial.ipynb#decision-dates).
The [portfolio capstone](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/14_sustainable_portfolio_capstone.ipynb)
uses the same trading convention with a smaller fee of 15 basis points.

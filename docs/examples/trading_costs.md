# Rebalancing, drift and trading costs

You split 100 equally between two assets. The first rises 20% while the
second falls 20%. You now hold 60 in asset A and 40 in asset B.
Is it worth trading back to equal weights?

## Change one closing price path

Both prices start at 100. At the middle close, A trades at 120 and B at
80. If both finish back at 100, buying and holding leaves wealth at 100.
Rebalancing sells 10 of A to buy 10 of B. The closing trade changes the
holdings for the **next** return.

```python
import numpy as np
import pandas as pd
from quanttoolbox.backtest.reporting import generate_backtest

dates = pd.bdate_range("2025-03-03", periods=5)
prices = np.array([[100, 100], [110, 90], [120, 80], [110, 90], [100, 100]])
target = np.full(prices.shape, 0.5)
hold = generate_backtest(dates, target, prices, dates[:1])
reset = generate_backtest(dates, target, prices, dates[[0, 2]])
print(f"Buy and hold {hold.backtest[-1]:.2f}, rebalance {reset.backtest[-1]:.2f}")
np.testing.assert_allclose(reset.backtest[-1], 50*100/120 + 50*100/80)
```

![After the middle trade a reversal takes the rebalanced portfolio to 104.17, while buy and hold ends at 100](../assets/examples/trading-drift.png)

??? example "Follow both prices and both portfolios"

    ```python
    import matplotlib.pyplot as plt

    day = np.arange(len(dates))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    axes[0].plot(day, prices[:, 0], color="#2466a0", marker="o", label="Asset A")
    axes[0].plot(day, prices[:, 1], color="#be5328", marker="o", label="Asset B")
    axes[0].set_ylabel("Price")
    axes[1].plot(day, hold.backtest, color="#2466a0", marker="o", label="Buy and hold")
    axes[1].plot(day, reset.backtest, color="#007569", marker="o", label="Rebalance")
    axes[1].set_ylabel("Wealth from 100")
    for ax in axes:
        ax.axvline(2, color="0.5", ls=":", lw=1.2)
        ax.set_xticks(day, dates.strftime("%d %b"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower center", ncols=2, bbox_to_anchor=(0.5, 1), frameon=False)
    plt.show()
    ```

The reset leaves `50 / 120` shares of A and `50 / 80` shares of B.
The reversal gives **104.17**. If the prices instead continue to 140 and
60, those same holdings finish at **95.83**. Buy and hold still ends at 100.

## How much of wealth goes to trading?

Now hold prices flat. Move from 50% to 75% in asset A, then back. Charge
50 basis points (0.5%) on each dollar bought or sold. The initial
allocation is free. The last close values existing holdings.

```python
flat = np.ones_like(prices)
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

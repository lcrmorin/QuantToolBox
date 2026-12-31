# Which observation represents month end?

January 2025 ends on a Friday. Suppose the market is closed on the
31st and the 30th has a missing price. A monthly selection needs both a valid
session and an observed price. How far back does it go?

```python
from quanttoolbox.dates.rebalancing import generate_trading_dates, monthly_rebalancing

_, weekdays = generate_trading_dates(20250127, 20250131, business_days_only=True)
sessions = weekdays[:-1]
quotes = weekdays.delete(3)
cases = [
    ("All weekdays", weekdays, weekdays),
    ("Friday closed", sessions, weekdays),
    ("Also missing Thursday", sessions, quotes),
]
selected = []
for label, market, prices in cases:
    _, dates = monthly_rebalancing(prices, sessions=market)
    selected.append(dates[0])
    print(label, dates[0].date())
```

![In the three cases, the last usable January close moves from Friday to Thursday and then Wednesday](../assets/examples/available-close.png)

??? example "Show the last available close in each case"

    ```python
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for i, (_, market, prices) in enumerate(cases):
        available = market.intersection(prices)
        ax.scatter(available.day, [i]*len(available), color="#2466a0", s=40)
        ax.scatter(market.difference(prices).day, [i]*len(market.difference(prices)),
                   color="#be5328", marker="x", s=80)
        ax.scatter(selected[i].day, [i], facecolors="none", edgecolors="#007569", s=235, lw=2)
    ax.set(xticks=weekdays.day, xticklabels=weekdays.strftime("%a %d"),
           yticks=range(3), yticklabels=[c[0] for c in cases], ylim=(2.6, -.6),
           xlabel="January 2025", title="The ring marks the last usable close")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()
    ```

With every weekday available, the last close is **Friday 31 January**.
The holiday moves it to **Thursday 30 January**. When Thursday’s quote
is missing, the last usable close is **Wednesday 29 January**.
The cross marks that missing quote.

The function also selects the last available date in an incomplete final
month, so check the end of the sample before scheduling a trade.

<a id="check-the-date-format"></a>

If the prices came from a spreadsheet, [convert the dates](../api/dates.md#date-formats)
before matching them to trading sessions.

For the next step, see [when a trade begins earning returns](trading_costs.md).
The [technical pre-course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/00_tutorial.ipynb#decision-dates) shows how to date an input.

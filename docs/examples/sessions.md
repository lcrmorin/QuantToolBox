# Which observation represents month end?

January 2025 ends on a Friday. Suppose a fictional market closes on the 31st
and the 30th has a missing price. A monthly selection needs both a valid
session and an observed price. How far back does it go?

![In the three cases, the last usable January close moves from Friday to Thursday and then Wednesday](../assets/examples/available-close.png)

```python
import matplotlib.pyplot as plt
from quanttoolbox.dates.rebalancing import generate_trading_dates, monthly_rebalancing

_, weekdays = generate_trading_dates(20250127, 20250131, business_days_only=True)
sessions = weekdays[:-1]
quotes = weekdays.delete(3)
cases = [
    ("All weekdays", weekdays, weekdays),
    ("Friday closed", sessions, weekdays),
    ("Also missing Thursday", sessions, quotes),
]
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
selected = []
for i, (_, market, prices) in enumerate(cases):
    _, dates = monthly_rebalancing(prices, sessions=market)
    selected.append(dates[0].day)
    available = market.intersection(prices)
    ax.scatter(available.day, [i]*len(available), color="#2466a0", s=40)
    ax.scatter(market.difference(prices).day, [i]*len(market.difference(prices)),
               color="#be5328", marker="x", s=80)
    ax.scatter(dates.day, [i], facecolors="none", edgecolors="#007569", s=235, lw=2)
assert selected == [31, 30, 29]
ax.set(xticks=weekdays.day, xticklabels=weekdays.strftime("%a %d"),
       yticks=range(3), yticklabels=[c[0] for c in cases], ylim=(2.6, -.6),
       xlabel="January 2025", title="The ring marks the last usable close")
ax.spines[["top", "right"]].set_visible(False)
plt.show()
```

Blue dots are usable observations. The cross marks an open day without a quote.
A session calendar cannot fill a price gap. The function also selects the last
available date in an incomplete final month, so check the end of the sample
before scheduling a trade.

## Check the date format

The same closing date can arrive as an eight-digit integer or as a
spreadsheet serial number. Convert the inputs to calendar dates before
matching them to a session.

```python
from quanttoolbox.dates.convert import datetime_to_excel, parse_date_serial, to_yyyymmdd

encoded = [20250129, 20250130, 20250131]
dates = parse_date_serial(encoded)
serials = datetime_to_excel(dates)
print(serials, to_yyyymmdd(dates))
assert parse_date_serial(serials).equals(dates)
```

For the next step, see [when a trade begins earning returns](trading_costs.md).
The [technical pre-course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/00_tutorial.ipynb#decision-dates) shows how to date an input.

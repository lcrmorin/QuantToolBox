# `quanttoolbox.dates`

## `dates.convert`

<a id="date-formats"></a>

<a id="examples"></a>

### Spreadsheet serials and calendar dates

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

::: quanttoolbox.dates.convert

## `dates.rebalancing`

[Month ends and missing prices](../examples/sessions.md) illustrates how
the choice of eligible dates affects a backtest.

### Exchange sessions and missing observations

Install `quanttoolbox[calendars]` to use a named exchange through
`pandas_market_calendars`.
The provider supplies holiday rules through its
[`valid_days` interface](https://pandas-market-calendars.readthedocs.io/en/latest/usage.html#exchange-open-valid-business-days).
Good Friday fell on March 30 in 2018, just before a Saturday quarter end.

```python
import pandas as pd
from quanttoolbox.dates.rebalancing import (
    generate_trading_dates,
    quarterly_rebalancing,
)

encoded, sessions = generate_trading_dates(20180326, 20180331, calendar="NYSE")
print(encoded)  # [20180326 20180327 20180328 20180329]

# A weekday-only price table can contain a holiday row. Exclude it using
# exchange sessions before selecting the last available quarter-end date.
observations = pd.bdate_range("2018-03-26", "2018-03-30")
mask, rebalance_dates = quarterly_rebalancing(observations, calendar="NYSE")
print(rebalance_dates.strftime("%Y-%m-%d").tolist())  # ['2018-03-29']
```

To avoid a provider dependency, pass `sessions=` instead of `calendar=`.
Supply the full set of eligible dates for the interval. This example omits
the March 29 price even though the exchange was open.

```python
import pandas as pd
from quanttoolbox.dates.rebalancing import quarterly_rebalancing

valid_sessions = pd.DatetimeIndex(["2018-03-26", "2018-03-27", "2018-03-28", "2018-03-29"])
observations = pd.DatetimeIndex(["2018-03-30", "2018-03-26", "2018-03-28"])
mask, rebalance_dates = quarterly_rebalancing(observations, sessions=valid_sessions)
print(mask.tolist())  # [False, False, True], in the original input order
print(rebalance_dates.strftime("%Y-%m-%d").tolist())  # ['2018-03-28']
```

Selection rolls back to the latest eligible observation on or before the
target, including in an incomplete final period. March 28 is the last
eligible date with a quote. Duplicates retain their positions in the mask.
The selected dates are sorted and unique.

Without a calendar, `generate_trading_dates` returns all days by default
or weekdays with `business_days_only=True`. Month-end rebalancing rolls
back to a weekday. An explicit session list replaces this rule and can
include weekends.

Supply daily labels at midnight. A timezone is preserved without shifting
the displayed date, so a UTC label keeps its date for a New York exchange.
Early closes count as sessions. For reproducible backtests, save the session
list or pin the provider version.

::: quanttoolbox.dates.rebalancing

<a id="examples_1"></a>

### Choosing a schedule

??? example "Rebalancing dates and missing prices — backtest/backtest2.py"
    ```python
    --8<-- "examples/backtest/backtest2.py"
    ```

See [transaction costs and turnover](backtest.md#trading-costs) for the
effect of rebalancing on net performance.

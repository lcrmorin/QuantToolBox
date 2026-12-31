# `quanttoolbox.dates`

[Month ends and missing prices](../examples/sessions.md)

!!! info "Python alternatives"
    - `convert.py`: pandas has no built-in Excel-serial-date conversion — **keep** this wrapper.
    - `rebalancing.py`: named exchange calendars use the optional [`pandas_market_calendars`](https://github.com/rsheftel/pandas_market_calendars) provider. An explicit session index needs no extra dependency. Existing weekday defaults and nearest-on-or-before selection remain available.

## `dates.convert`

::: quanttoolbox.dates.convert

### Examples

??? example "Flat transaction cost under a realistic rebalancing schedule — backtest/backtest5.py"
    ```python
    --8<-- "examples/backtest/backtest5.py"
    ```

??? example "Maximum drawdown in relative mode — backtest/mdd1.py"
    ```python
    --8<-- "examples/backtest/mdd1.py"
    ```

??? example "Per-asset bid/ask transaction costs vs. turnover — backtest/backtest4.py"
    ```python
    --8<-- "examples/backtest/backtest4.py"
    ```

??? example "Three rebalancing schedules on a small backtest — backtest/backtest2.py"
    ```python
    --8<-- "examples/backtest/backtest2.py"
    ```

## `dates.rebalancing`

::: quanttoolbox.dates.rebalancing

### Exchange sessions and missing observations

Install `pip install "quanttoolbox[calendars]"` to use a named calendar.
The provider supplies holiday rules through its
[`valid_days` interface](https://pandas-market-calendars.readthedocs.io/en/latest/usage.html#exchange-open-valid-business-days).
For example, Good Friday fell on March 30 in 2018, just before a Saturday
quarter end:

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
The supplied index is the complete allowed set for the requested interval;
its labels may come from another provider or a curated exchange schedule:

```python
valid_sessions = pd.DatetimeIndex(["2018-03-26", "2018-03-27", "2018-03-28", "2018-03-29"])
observations = pd.DatetimeIndex(["2018-03-30", "2018-03-26", "2018-03-28"])
mask, rebalance_dates = quarterly_rebalancing(observations, sessions=valid_sessions)
print(mask.tolist())  # [False, False, True], in the original input order
print(rebalance_dates.strftime("%Y-%m-%d").tolist())  # ['2018-03-28']
```

The calendar does not invent the missing March 29 observation. Selection rolls
back to the latest eligible observation; it never moves forward. Duplicate
input labels retain their positions in the mask, while selected dates are
sorted and unique. The original last-partial-period behavior remains: a target
beyond the final observation snaps back to that observation.

Without either calendar option, trading-date generation still returns all days
or Monday–Friday when `business_days_only=True`; month-end rebalancing still
uses weekday rollback. With a calendar option, session membership replaces that
weekday rule, so a supplied seven-day market can include weekends.

These are **daily session labels**, not exchange-open timestamps. Labels must
be at midnight. A timezone is preserved without shifting the displayed date;
UTC calendar labels are therefore not converted into the preceding New York
date. Early-close dates count as sessions, but intraday hours and execution
timing are outside this interface. Pin the provider version or retain the
explicit session list when reproducing a historical backtest.

### Examples

??? example "Flat transaction cost under a realistic rebalancing schedule — backtest/backtest5.py"
    ```python
    --8<-- "examples/backtest/backtest5.py"
    ```

??? example "Maximum drawdown in relative mode — backtest/mdd1.py"
    ```python
    --8<-- "examples/backtest/mdd1.py"
    ```

??? example "Per-asset bid/ask transaction costs vs. turnover — backtest/backtest4.py"
    ```python
    --8<-- "examples/backtest/backtest4.py"
    ```

??? example "Three rebalancing schedules on a small backtest — backtest/backtest2.py"
    ```python
    --8<-- "examples/backtest/backtest2.py"
    ```

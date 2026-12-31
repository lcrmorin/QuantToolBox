# `quanttoolbox.backtest`

A trade at today's close changes the holdings that earn the next return.
`generate_backtest` tracks shares between rebalances and pays for trades
and fees from the same pre-trade wealth. The initial allocation is free
of costs. The last row values the holdings without another trade.
See [rebalancing, drift and trading costs](../examples/trading_costs.md).

## `backtest.returns`

Use rows for dates and columns for assets. `price_to_return` calculates
simple returns over the chosen lag. `return_to_price` builds a cumulative
index with a base of 100.

::: quanttoolbox.backtest.returns

<a id="examples"></a>

### Funded and unfunded holdings

??? example "Funded and excess-return backtests — backtest/unfunded1.py"
    ```python
    --8<-- "examples/backtest/unfunded1.py"
    ```

??? example "A funding round trip — backtest/unfunded2.py"
    ```python
    --8<-- "examples/backtest/unfunded2.py"
    ```

## `backtest.stats`

Measure drawdown from previous peaks or summarize performance and turnover
over a specified date range.

::: quanttoolbox.backtest.stats

<a id="examples_1"></a>

### Drawdown

??? example "Maximum drawdown and its dates — backtest/mdd1.py"
    ```python
    --8<-- "examples/backtest/mdd1.py"
    ```

## `backtest.reporting`

`generate_backtest` records requested and effective rebalances separately.
A missing price for an existing holding prevents valuation and trading on
that date. Shares are retained. The [schedule example](dates.md#choosing-a-schedule)
compares three ways to select trading dates.

::: quanttoolbox.backtest.reporting

<a id="examples_2"></a>

### Rebalancing without fees

??? example "Rebalancing by hand — backtest/backtest3.py"
    ```python
    --8<-- "examples/backtest/backtest3.py"
    ```

<a id="trading-costs"></a>

### Trading costs and turnover

Pass one rate per asset or two columns of bid and ask rates. Selling
incurs the bid rate and buying incurs the ask rate. Rates are fractions
in `[0, 1)`. When costs apply, the target weights allocate the remaining
wealth after fees.

??? example "Turnover and trading costs — backtest/backtest4.py"
    ```python
    --8<-- "examples/backtest/backtest4.py"
    ```

??? example "Compounding the cost of rebalancing — backtest/backtest5.py"
    ```python
    --8<-- "examples/backtest/backtest5.py"
    ```

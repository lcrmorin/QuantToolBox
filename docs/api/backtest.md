# `quanttoolbox.backtest`

!!! info "Python alternatives"
    This module provides vectorized backtests with explicit holdings and cost accounting. Frameworks such as [`vectorbt`](https://github.com/polakowo/vectorbt), `bt`, `backtrader`, and `zipline` provide broader workflows. Their data and execution models differ, so adopting one requires more than replacing a function call.

## `backtest.returns`

::: quanttoolbox.backtest.returns

### Examples

??? example "Flat transaction cost under a realistic rebalancing schedule — backtest/backtest5.py"
    ```python
    --8<-- "examples/backtest/backtest5.py"
    ```

??? example "Funded vs. unfunded backtest formulations cross-checked — backtest/unfunded1.py"
    ```python
    --8<-- "examples/backtest/unfunded1.py"
    ```

??? example "Maximum drawdown in relative mode — backtest/mdd1.py"
    ```python
    --8<-- "examples/backtest/mdd1.py"
    ```

??? example "Per-asset bid/ask transaction costs vs. turnover — backtest/backtest4.py"
    ```python
    --8<-- "examples/backtest/backtest4.py"
    ```

??? example "Small hand-traceable funded/unfunded round-trip (n=8) — backtest/unfunded2.py"
    ```python
    --8<-- "examples/backtest/unfunded2.py"
    ```

??? example "Three rebalancing schedules on a small backtest — backtest/backtest2.py"
    ```python
    --8<-- "examples/backtest/backtest2.py"
    ```

## `backtest.stats`

::: quanttoolbox.backtest.stats

### Examples

??? example "Maximum drawdown in relative mode — backtest/mdd1.py"
    ```python
    --8<-- "examples/backtest/mdd1.py"
    ```

??? example "Per-asset bid/ask transaction costs vs. turnover — backtest/backtest4.py"
    ```python
    --8<-- "examples/backtest/backtest4.py"
    ```

## `backtest.reporting`

::: quanttoolbox.backtest.reporting

### Examples

??? example "Flat transaction cost under a realistic rebalancing schedule — backtest/backtest5.py"
    ```python
    --8<-- "examples/backtest/backtest5.py"
    ```

??? example "Funded vs. unfunded backtest formulations cross-checked — backtest/unfunded1.py"
    ```python
    --8<-- "examples/backtest/unfunded1.py"
    ```

??? example "generate_backtest at four rebalancing frequencies — backtest/backtest3.py"
    ```python
    --8<-- "examples/backtest/backtest3.py"
    ```

??? example "Per-asset bid/ask transaction costs vs. turnover — backtest/backtest4.py"
    ```python
    --8<-- "examples/backtest/backtest4.py"
    ```

??? example "Small hand-traceable funded/unfunded round-trip (n=8) — backtest/unfunded2.py"
    ```python
    --8<-- "examples/backtest/unfunded2.py"
    ```

??? example "Three rebalancing schedules on a small backtest — backtest/backtest2.py"
    ```python
    --8<-- "examples/backtest/backtest2.py"
    ```

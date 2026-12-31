# `quanttoolbox.portfolio`

## `portfolio.risk_budgeting`

[Risk budgeting](../examples/risk_budgeting.md) allocates contributions
to total risk. Choose the risk measure and target shares separately from
the weight bounds. The module also supports linear constraints, Gaussian
value at risk and expected shortfall budgets, and return or volatility
targets.

::: quanttoolbox.portfolio.risk_budgeting

<a id="examples"></a>

### Target contributions and bounds

??? example "Capital weights versus risk budgets — rpb/test_erc2.py"
    ```python
    --8<-- "examples/rpb/test_erc2.py"
    ```

??? example "Unequal risk-contribution targets — rpb/test_erc3.py"
    ```python
    --8<-- "examples/rpb/test_erc3.py"
    ```

??? example "Risk budgets under allocation limits — rpb/test_box1.py"
    ```python
    --8<-- "examples/rpb/test_box1.py"
    ```

<a id="portfoliomean_variance-portfolioblack_litterman-portfoliotracking_error"></a>

## `portfolio.mean_variance`

`mvo_portfolio` minimizes half the portfolio variance minus `gamma`
times expected return, plus any penalties. With no penalties,
`gamma=0` gives the minimum-variance portfolio. See
[return weights and short selling](../examples/mean_variance.md).

Use `mvo_frontier` for a grid of return weights or `mvo_target_portfolio`
to seek a particular return or volatility. The [quadratic solver](optim.md)
handles constraints and repeated solves.

::: quanttoolbox.portfolio.mean_variance

<a id="examples_1"></a>

### Frontiers and penalties

??? example "Reading portfolio constraints — rpb/test_minvar2.py"
    ```python
    --8<-- "examples/rpb/test_minvar2.py"
    ```

??? example "Three ways to specify mean-variance portfolios — rpb/test_mvo2.py"
    ```python
    --8<-- "examples/rpb/test_mvo2.py"
    ```

??? example "Long-only and capped frontiers — rpb/test_mvo3.py"
    ```python
    --8<-- "examples/rpb/test_mvo3.py"
    ```

??? example "Budget constraints and portfolio penalties — rpb/test_lasso1.py"
    ```python
    --8<-- "examples/rpb/test_lasso1.py"
    ```

??? example "Static and reference-based regularization — rpb/test_lasso2.py"
    ```python
    --8<-- "examples/rpb/test_lasso2.py"
    ```

??? example "When an L1 penalty cannot help — rpb/test_lasso3.py"
    ```python
    --8<-- "examples/rpb/test_lasso3.py"
    ```

??? example "Choosing the regularization target — rpb/test_lasso5.py"
    ```python
    --8<-- "examples/rpb/test_lasso5.py"
    ```

## `portfolio.black_litterman`

<a id="implied-returns"></a>

### Recovering market-implied returns

For positive portfolio volatility and Sharpe ratio, `implied_risk_premia`
returns a variance penalty `phi = sharpe_ratio / volatility` and its
reciprocal `gamma = volatility / sharpe_ratio`. Pass `gamma` to
`mvo_portfolio` with the implied excess returns `pi`. With positive definite
covariance and only a full-investment constraint, this recovers the
original portfolio.

In `black_litterman_moments`, `gamma_matrix` is the prior covariance of
expected returns. Each row of `p` defines a forecast, `q` supplies the
forecast values and `omega` describes their uncertainty. See
[how confidence changes the combined forecast](../examples/black_litterman.md).

::: quanttoolbox.portfolio.black_litterman

<a id="forecast-weights"></a>

### Translating forecasts into portfolio weights

??? example "How views change portfolio weights — rpb/test_bl2.py"
    ```python
    --8<-- "examples/rpb/test_bl2.py"
    ```

??? example "Comparing views at matched volatility — rpb/test_bl3.py"
    ```python
    --8<-- "examples/rpb/test_bl3.py"
    ```

??? example "Prior uncertainty and portfolio risk — rpb/test_bl5.py"
    ```python
    --8<-- "examples/rpb/test_bl5.py"
    ```

## `portfolio.tracking_error`

`te_portfolio` measures risk relative to benchmark holdings. Its risk
term is half the variance of active returns. With no penalties,
`gamma=0` minimizes tracking error. Use `te_frontier` to vary the return
weight or `te_target_portfolio` to search for a target.

::: quanttoolbox.portfolio.tracking_error

### Benchmark-relative allocations

??? example "A tracking-error frontier — rpb/test_bl4.py"
    ```python
    --8<-- "examples/rpb/test_bl4.py"
    ```

??? example "Cross-checking a tracking-error solution — rpb/test_bl6.py"
    ```python
    --8<-- "examples/rpb/test_bl6.py"
    ```

## `portfolio.erc_mdp`

This module re-exports the [equal risk contribution](#portfoliorisk_budgeting)
and [maximum diversification](#portfoliomean_variance) functions.

::: quanttoolbox.portfolio.erc_mdp

## `portfolio.attribution`

Decompose portfolio risk relative to a reference portfolio.

::: quanttoolbox.portfolio.attribution

## `portfolio.carbon`

Find the greatest carbon-intensity reduction allowed by all portfolio constraints.

::: quanttoolbox.portfolio.carbon

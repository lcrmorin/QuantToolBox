# API Reference

## Find a function

| Task | Modules |
|---|---|
| Differentiate a function, interpolate data or solve constraints | [Numerical methods](maths.md), [matrices](linalg.md), [splines](spline.md), [optimization](optim.md) |
| Fit a model or describe dependence | [Statistics and regression](stats.md), [support vector machines](svm.md), [mixtures](mixtures.md), [copulas](copula.md) |
| Estimate a time series or select trading sessions | [Econometrics](econometrics.md), [dates](dates.md) |
| Allocate capital and measure performance after costs | [Portfolios](portfolio.md), [backtesting](backtest.md) |
| Price bonds, model defaults or evaluate a project | [Bonds](bond.md), [credit](credit.md), [sustainable finance](sustainable_finance.md) |
| Export a Matplotlib figure | [Visualization](viz.md#save-a-figure) |

See the [worked examples](../examples/index.md) for calculations with plots.
To choose a library or match results across packages, see
[Library alternatives](../library_alternatives.md) and
[Library interoperability](../library_interoperability.md).
The [source catalogue](../migration_map.md) maps original files to Python functions.

## Solver configuration

Pass a configuration object to change tolerances, iteration limits and
estimator options for a calculation.

::: quanttoolbox.config

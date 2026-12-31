# Examples

<a id="numerical-examples"></a>
<a id="choose-a-learning-path"></a>
<a id="standalone-catalogue"></a>
<a id="standalone-catalog"></a>

Each example runs on its own. Choose a task in statistical learning,
portfolio optimization, time series or finance. For the calculations
behind these tasks, go straight to [numerical methods](#numerical-methods).
You can also [browse the Python scripts](scripts.md) or
[set up the examples locally](#set-up-and-run).

For derivations and comparisons between methods, see the
[technical pre-course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/PRECOURSE.md).
The [HSF course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/INDEX.md)
uses these tools to study sustainable finance.

<a id="statistics"></a>
<a id="support-vector-machines"></a>

## Statistical learning

A prediction can be a number, a probability or a class label. Start with a
single predictor, then see how penalties and margins affect a fit. The last
two examples explore group membership and dependence between variables.

- [Linear and logistic regression](basics_regression.md) — How long will a delivery take, and how likely is it to be late?
- [Ridge, Lasso and elastic net](regression.md) — Which coefficients shrink, and which disappear?
- [Robust regression](robust_regression.md) — How much can one unusual response or predictor move a fitted line?
- [Support vector machines](svm.md) — Which observations shape the classification boundary and the regression line?
- [Gaussian mixtures](library_fits.md) — How does overlap affect the probability of belonging to each group?
- [Copulas and joint extremes](copulas.md) — If one variable falls in its bottom 5%, how likely is the other to do the same?

See also [robust and quantile regression](scripts.md#robust-and-quantile-regression),
[systems of equations](scripts.md#regression-systems) and
[principal components](scripts.md#density-estimation-and-principal-components).

<a id="portfolio-construction"></a>
<a id="a-feasible-carbon-reduction-target"></a>

## Portfolio optimization

What happens when you move money from one asset to another? Calculate
return and risk for a fixed mix first. Then let a solver choose the weights
and compare the effects of constraints and risk budgets. The final example
combines a forecast with market expectations before choosing new weights.

- [Portfolio return and risk](basics_portfolio.md) — How do the weights of two assets affect return and volatility?
- [Mean–variance optimization](mean_variance.md) — How do portfolio weights change when short sales are forbidden?
- [Constraints and tracking error](constraints.md) — Is a proposed limit feasible, and how much tracking error does it cost?
- [Risk budgeting](risk_budgeting.md) — Do equal weights give each asset the same share of risk?
- [Combining return forecasts](black_litterman.md) — How does Black–Litterman weigh a forecast against the returns implied by a market portfolio?

See also [turnover limits and regularization](scripts.md#turnover-and-regularization).

<a id="econometrics"></a>

## Time series

A rolling statistic summarizes recent observations. For an impulse response
or a DICE simulation, we specify how a shock or a time step changes the system.
In the VAR and Whittle examples, we estimate the model from observations
with gaps or noise.

- [Rolling volatility](basics_rolling.md) — Why does one loss affect three months of volatility estimates?
- <a id="ecological-and-atmospheric-calculations"></a>[Impulse responses](impulse_response.md) — How much of a one-time shock persists?
- [Time stepping](time_steps.md) — How does the simulated path change with annual or five-year updates?
- [Vector autoregression (VAR)](time_series.md) — Which rows can we use when a month is missing?
- [Whittle estimation](whittle.md) — Can we separate measurement noise from changes in the underlying level?

See also [Kalman filtering](scripts.md#kalman-filtering) and
[EWMA initialization and look-ahead bias](../library_interoperability.md#ewma-distinguish-historical-initialization-from-a-causal-estimate).

<a id="backtesting"></a>
<a id="one-project-several-appraisal-measures"></a>
<a id="finite-default-counts-and-rating-migrations"></a>

## Financial tools

Start with the value today of a single future payment. Apply the same
discounting idea to bonds and projects, then look at credit losses and
how trading dates and fees affect a backtest.

- [Bond pricing and duration](bond.md) — How do you price a bond and estimate its response to a yield change?
- [Net present value and IRR](appraisal.md) — How can the same investment have two internal rates of return?
- [Portfolio default risk](credit_counts.md) — How does correlation change the probability of ten or more defaults?
- [Trading calendars](sessions.md) — Which closing price represents month end when a quote is missing?
- [Backtesting and trading costs](trading_costs.md) — How much does rebalancing cost as weights drift?

See also [drawdowns, funding and rebalancing](scripts.md#financial-tools).

<a id="numerical-mathematics"></a>
<a id="matrix-operations"></a>
<a id="optimization"></a>
<a id="budget-first-annual-reduction-second"></a>

## Numerical methods

How much accuracy do you gain from a smaller step? Start with a slope
you can check by hand. Then estimate crossings and totals from samples,
solve a system of equations and impose constraints.

- [Finite differences](building_blocks.md) — When does a smaller step make a derivative less accurate?
- [Interpolation and root finding](interpolation.md) — How accurately can we locate a crossing between samples?
- [Sums and integrals](accumulation.md) — Why do eleven annual payments differ from ten years of continuous flow?
- [Linear systems and input–output models](climate_accounting.md) — How much gross output does a unit of final demand require?
- [Projections and penalties](projections.md) — How does a hard limit differ from a penalty?

See also [matrix operations](scripts.md#matrix-operations),
[linear constraints](scripts.md#constraints-and-projections) and
[time stepping](time_steps.md).

## Set up and run

The examples use the current `main` branch. Follow the [installation instructions](../index.md#installation)
or install the package from the root of a local checkout.

```sh
python -m pip install -e ".[viz,sklearn,calendars]"
```

Run the code blocks on each page in order in a fresh Python session.
To run a [standalone script](scripts.md), pass its path to Python.

```sh
python docs/examples/backtest/backtest3.py
```

<a id="save-a-figure"></a>

To keep a plot, see [how to save a figure in several formats](../api/viz.md#save-a-figure).

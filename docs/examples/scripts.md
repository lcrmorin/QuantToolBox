# Example scripts

Each Python file runs on its own. The [worked examples](index.md) explain the
methods with plots. See [setup](index.md#set-up-and-run) for installation and
[the API reference](../api/index.md) for function arguments.

The last column links to the [original MATLAB files](https://github.com/lcrmorin/hfs-archive).
Some scripts combine several sources.

## Statistical learning

Start by [fitting a line and estimating an event probability](basics_regression.md).

### Linear models and regularization

| Task | Python script | MATLAB source |
|---|---|---|
| Uncertainty estimates for regression | [cov1.py](stats/cov1.py) | [`Examples/stats/cov1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/cov1.m)<br>[`Examples/stats/ml_ols.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/ml_ols.m) |
| Selecting ridge shrinkage by coefficient norm | [ridge2.py](stats/ridge2.py) | [`Examples/stats/ridge2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/ridge2.m) |
| A lasso coefficient path | [lasso1.py](stats/lasso1.py) | [`Examples/stats/lasso1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/lasso1.m) |
| Lasso versus unpenalized least squares | [lasso2.py](stats/lasso2.py) | [`Examples/stats/lasso2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/lasso2.m) |
| Mixing L1 and L2 penalties | [elasticnet1.py](stats/elasticnet1.py) | [`Examples/stats/elasticnet1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/elasticnet1.m)<br>[`Examples/stats/elasticnet2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/elasticnet2.m) |

### Regression systems

These examples use the VARX solver with zero lags. The equations relate
variables observed at the same time. For models with lagged variables, see
[vector autoregression](#vector-autoregression).

| Task | Python script | MATLAB source |
|---|---|---|
| OLS as a zero-lag VAR | [varx3.py](ects/varx3.py) | [`Examples/ects/varx3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx3.m) |
| Seemingly unrelated regressions | [varx4a.py](ects/varx4a.py) | [`Examples/ects/varx4a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx4a.m) |
| Restrictions across a three-equation system | [varx4b.py](ects/varx4b.py) | [`Examples/ects/varx4b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx4b.m) |
| Structural and reduced-form systems | [varx5a.py](ects/varx5a.py) | [`Examples/ects/varx5a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx5a.m) |

### Robust and quantile regression

Start by [changing one observation](robust_regression.md) to compare least
squares, Huber and least absolute deviations.

| Task | Python script | MATLAB source |
|---|---|---|
| OLS, median, LAD, and Huber regression | [robust2.py](ects/robust2.py) | [`Examples/ects/robust2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/robust2.m) |
| Quantiles as asymmetric-loss minimizers | [quantile1.py](ects/quantile1.py) | [`Examples/ects/quantile1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/quantile1.m) |
| Monte Carlo comparison of OLS and LAD | [quantile2.py](ects/quantile2.py) | [`Examples/ects/quantile2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/quantile2.m) |
| Iterative and exact quantile regression | [robust3.py](ects/robust3.py) | [`Examples/ects/robust3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/robust3.m) |
| Conditional quantiles versus conditional means | [qreg1.py](stats/qreg1.py) | [`Examples/stats/qreg1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/qreg1.m) |
| Local polynomial quantile curves | [qreg2.py](stats/qreg2.py) | [`Examples/stats/qreg2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/qreg2.m) |

### Support vector machines

See how a [classification margin](svm.md#classification) and a
[regression tolerance band](svm.md#regression) affect the fitted line.

| Task | Python script | MATLAB source |
|---|---|---|
| The dual hard-margin classifier | [svm2.py](svm/svm2.py) | [`Examples/svm/svm2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm2.m) |
| Soft margins and hinge penalties | [svm3.py](svm/svm3.py) | [`Examples/svm/svm3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm3.m) |
| The dual soft-margin classifier | [svm4.py](svm/svm4.py) | [`Examples/svm/svm4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm4.m) |
| Hard and soft margin examples | [svm5.py](svm/svm5.py) | [`Examples/svm/svm5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm5.m) |
| Loss functions in SVM regression | [svm6.py](svm/svm6.py) | [`Examples/svm/svm6.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm6.m)<br>[`Examples/svm/theo6.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/theo6.m)<br>[`Examples/svm/theo7.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/theo7.m) |
| Dual formulations of regression losses | [svm7.py](svm/svm7.py) | [`Examples/svm/svm7.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm7.m) |
| A larger simulated regression comparison | [svm8.py](svm/svm8.py) | [`Examples/svm/svm8.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm8.m) |

### Density estimation and principal components

| Task | Python script | MATLAB source |
|---|---|---|
| Bandwidth and marginal density estimates | [kernel1.py](stats/kernel1.py) | [`Examples/stats/kernel1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/kernel1.m) |
| Explained variance with correlated variables | [pca1.py](stats/pca1.py) | [`Examples/stats/pca1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/pca1.m) |

### Likelihood and moment estimation

| Task | Python script | MATLAB source |
|---|---|---|
| Maximum likelihood and covariance estimators | [ml2.py](ects/ml2.py) | [`Examples/ects/ml2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml2.m) |
| A beta likelihood for bounded observations | [ml3.py](ects/ml3.py) | [`Examples/ects/ml3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml3.m) |
| Analytical derivatives in maximum likelihood | [ml4.py](ects/ml4.py) | [`Examples/ects/ml4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml4.m) |
| OLS, likelihood, and moment conditions | [gmm1.py](ects/gmm1.py) | [`Examples/ects/gmm1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/gmm1.m) |

## Portfolio optimization

Start by [calculating return and risk for two assets](basics_portfolio.md).

### Mean–variance portfolios and constraints

| Task | Python script | MATLAB source |
|---|---|---|
| Three ways to specify mean-variance portfolios | [test_mvo2.py](rpb/test_mvo2.py) | [`Examples/rpb/test_mvo2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_mvo2.m) |
| Reading portfolio constraints | [test_minvar2.py](rpb/test_minvar2.py) | [`Examples/rpb/test_minvar2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_minvar2.m) |
| Long-only and capped frontiers | [test_mvo3.py](rpb/test_mvo3.py) | [`Examples/rpb/test_mvo3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_mvo3.m) |
| Reusing a portfolio QP as the carbon cap changes | [reusable_qp.py](optim/reusable_qp.py) | New Python example |

### Turnover and regularization

| Task | Python script | MATLAB source |
|---|---|---|
| Penalty versus turnover budget | [prox_turnover1.py](optim/prox_turnover1.py) | [`Examples/optim/prox_turnover1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/prox_turnover1.m) |
| Budget constraints and portfolio penalties | [test_lasso1.py](rpb/test_lasso1.py) | [`Examples/rpb/test_lasso1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso1.m) |
| Static and reference-based regularization | [test_lasso2.py](rpb/test_lasso2.py) | [`Examples/rpb/test_lasso2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso2.m) |
| When an L1 penalty cannot help | [test_lasso3.py](rpb/test_lasso3.py) | [`Examples/rpb/test_lasso3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso3.m)<br>[`Examples/rpb/test_lasso4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso4.m) |
| Choosing the regularization target | [test_lasso5.py](rpb/test_lasso5.py) | [`Examples/rpb/test_lasso5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso5.m) |

### Risk budgeting

| Task | Python script | MATLAB source |
|---|---|---|
| Capital weights versus risk budgets | [test_erc2.py](rpb/test_erc2.py) | [`Examples/rpb/test_erc2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_erc2.m) |
| Unequal risk-contribution targets | [test_erc3.py](rpb/test_erc3.py) | [`Examples/rpb/test_erc3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_erc3.m) |
| Risk budgets under allocation limits | [test_box1.py](rpb/test_box1.py) | [`Examples/rpb/test_box1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_box1.m) |

<a id="blacklitterman-and-tracking-error"></a>

### Combining forecasts and controlling tracking error

Start with [how Black–Litterman combines forecasts with market-implied returns](black_litterman.md).

| Task | Python script | MATLAB source |
|---|---|---|
| How views change portfolio weights | [test_bl2.py](rpb/test_bl2.py) | [`Examples/rpb/test_bl2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl2.m) |
| Comparing views at matched volatility | [test_bl3.py](rpb/test_bl3.py) | [`Examples/rpb/test_bl3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl3.m) |
| A tracking-error frontier | [test_bl4.py](rpb/test_bl4.py) | [`Examples/rpb/test_bl4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl4.m) |
| Prior uncertainty and portfolio risk | [test_bl5.py](rpb/test_bl5.py) | [`Examples/rpb/test_bl5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl5.m) |
| Cross-checking a tracking-error solution | [test_bl6.py](rpb/test_bl6.py) | [`Examples/rpb/test_bl6.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl6.m) |

## Time series

Start by [calculating volatility in a three-month window](basics_rolling.md).

<a id="vector-autoregression-and-systems-of-equations"></a>

### Vector autoregression

| Task | Python script | MATLAB source |
|---|---|---|
| A first vector autoregression | [varx1a.py](ects/varx1a.py) | [`Examples/ects/varx1a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1a.m) |
| Selecting a VAR lag order | [varx1e.py](ects/varx1e.py) | [`Examples/ects/varx1e.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1e.m) |
| Testing predictive restrictions in a VAR | [varx1b.py](ects/varx1b.py) | [`Examples/ects/varx1b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1b.m) |
| Contemporaneous residual dependence | [varx1c.py](ects/varx1c.py) | [`Examples/ects/varx1c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1c.m) |
| A restricted VAR | [varx1d.py](ects/varx1d.py) | [`Examples/ects/varx1d.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1d.m) |
| Adding exogenous regressors to a VAR | [varx2a.py](ects/varx2a.py) | [`Examples/ects/varx2a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx2a.m) |
| Restricted VARX least squares | [varx2b.py](ects/varx2b.py) | [`Examples/ects/varx2b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx2b.m) |
| Restricted VARX likelihood | [varx2c.py](ects/varx2c.py) | [`Examples/ects/varx2c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx2c.m) |

### Spectral analysis and Whittle estimation

| Task | Python script | MATLAB source |
|---|---|---|
| FFT coefficients and spectral scaling | [pdgm1.py](maths/pdgm1.py) | [`Examples/maths/pdgm1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/pdgm1.m) |
| Periodogram frequency resolution | [pdgm2.py](maths/pdgm2.py) | [`Examples/maths/pdgm2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/pdgm2.m) |
| A spectral fit of a local-level model | [whittle1.py](ects/whittle1.py) | [`Examples/ects/whittle1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/whittle1.m) |
| Supplying a custom spectral density | [whittle2.py](ects/whittle2.py) | [`Examples/ects/whittle2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/whittle2.m) |

### Kalman filtering

| Task | Python script | MATLAB source |
|---|---|---|
| A first local-level filter | [panel1.py](ects/panel1.py) | [`Examples/ects/panel1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/panel1.m)<br>[`Examples/ects/kalman1a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman1a.m) |
| Likelihood sensitivity to initialization | [kalman1b.py](ects/kalman1b.py) | [`Examples/ects/kalman1b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman1b.m) |
| Time-domain and frequency-domain estimation | [kalman1c.py](ects/kalman1c.py) | [`Examples/ects/kalman1c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman1c.m) |
| Filtering a level and a slope | [kalman2a.py](ects/kalman2a.py) | [`Examples/ects/kalman2a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman2a.m) |
| Whittle estimation before trend filtering | [kalman2b.py](ects/kalman2b.py) | [`Examples/ects/kalman2b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman2b.m) |
| Likelihood estimation before trend filtering | [kalman2c.py](ects/kalman2c.py) | [`Examples/ects/kalman2c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman2c.m) |

### Multivariate and time-varying models

| Task | Python script | MATLAB source |
|---|---|---|
| A multivariate state-space model | [kalman3a.py](ects/kalman3a.py) | [`Examples/ects/kalman3a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3a.m) |
| Time-varying matrix representation | [kalman3b.py](ects/kalman3b.py) | [`Examples/ects/kalman3b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3b.m) |
| Uncertainty around filtered states | [kalman3c.py](ects/kalman3c.py) | [`Examples/ects/kalman3c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3c.m) |
| Identification before state-space estimation | [kalman3d.py](ects/kalman3d.py) | [`Examples/ects/kalman3d.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3d.m) |
| Regression coefficients as latent states | [kalman4a.py](ects/kalman4a.py) | [`Examples/ects/kalman4a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman4a.m) |
| Estimating coefficient process noise | [kalman4b.py](ects/kalman4b.py) | [`Examples/ects/kalman4b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman4b.m) |
| Estimating changing regression coefficients | [kalman1.py](stats/kalman1.py) | [`Examples/stats/kalman1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/kalman1.m) |
| Sensitivity to the initial state | [kalman2.py](stats/kalman2.py) | [`Examples/stats/kalman2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/kalman2.m) |

## Financial tools

For valuation and credit, see [bond pricing](bond.md),
[project appraisal](appraisal.md) and [portfolio default risk](credit_counts.md).

### Backtesting and performance

| Task | Python script | MATLAB source |
|---|---|---|
| Rebalancing dates and missing prices | [backtest2.py](backtest/backtest2.py) | [`Examples/backtest/backtest2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest2.m) |
| Rebalancing by hand | [backtest3.py](backtest/backtest3.py) | [`Examples/backtest/backtest3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest3.m) |
| Turnover and trading costs | [backtest4.py](backtest/backtest4.py) | [`Examples/backtest/backtest4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest4.m) |
| Compounding the cost of rebalancing | [backtest5.py](backtest/backtest5.py) | [`Examples/backtest/backtest5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest5.m) |
| Maximum drawdown and its dates | [mdd1.py](backtest/mdd1.py) | [`Examples/backtest/mdd1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/mdd1.m) |
| Funded and excess-return backtests | [unfunded1.py](backtest/unfunded1.py) | [`Examples/backtest/unfunded1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/unfunded1.m) |
| A funding round trip | [unfunded2.py](backtest/unfunded2.py) | [`Examples/backtest/unfunded2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/unfunded2.m) |

## Numerical methods

Start by [estimating the slope of a curve](building_blocks.md).

### Gradients and Hessians

| Task | Python script | MATLAB source |
|---|---|---|
| Finite differences for a coupled function | [grad2.py](maths/grad2.py) | [`Examples/maths/grad2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad2.m) |
| Differentiating a separable exponential | [grad3.py](maths/grad3.py) | [`Examples/maths/grad3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad3.m) |
| Checking a product-rule derivative | [grad4.py](maths/grad4.py) | [`Examples/maths/grad4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad4.m) |
| Equivalent formulas, equivalent gradients | [grad5.py](maths/grad5.py) | [`Examples/maths/grad5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad5.m) |
| Curvature and mixed derivatives | [hess2.py](maths/hess2.py) | [`Examples/maths/hess2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/hess2.m) |

### Matrix operations

| Task | Python script | MATLAB source |
|---|---|---|
| Vectorization matrix identities | [matrix2.py](matrix/matrix2.py) | [`Examples/matrix/matrix2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/matrix2.m)<br>[`Examples/matrix/matrix1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/matrix1.m) |
| Reshaping and symmetric reconstruction | [reshape1.py](matrix/reshape1.py) | [`Examples/matrix/reshape1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/reshape1.m)<br>[`Examples/matrix/vec1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/vec1.m)<br>[`Examples/matrix/vech1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/vech1.m) |

### Constraints and projections

See [linear equality constraints](../api/optim.md#linear-equality-constraints)
for an example that eliminates one variable.

| Task | Python script | MATLAB source |
|---|---|---|
| Equality constraints as free coordinates | [explicit2.py](optim/explicit2.py) | [`Examples/optim/explicit2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/explicit2.m) |
| Fixing selected coefficients at zero | [explicit3.py](optim/explicit3.py) | [`Examples/optim/explicit3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/explicit3.m) |
| Projection onto intersecting constraints | [proximal1.py](optim/proximal1.py) | [`Examples/optim/proximal1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/proximal1.m) |

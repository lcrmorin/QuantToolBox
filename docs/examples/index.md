# Examples

The guided pages include rendered plots and expandable code that creates them.
Read the charts first; expand the code to reproduce them, running blocks in page order.
Start with a guided example, then use the standalone scripts to investigate
one assumption at a time. The collection includes guided pages and runnable scripts.
The catalogue lists each Python file, its learning goal and the MATLAB source
files it draws on. The [source catalogue](../migration_map.md) also covers
package modules, combined examples and sources without a separate Python file.

[Mixture fitting and epsilon-insensitive regression](library_fits.md) illustrates the general-use fitting APIs.

## Set up and run

These examples follow the unreleased `main` branch. Use a current local checkout,
then install the package, plotting tools and optional estimator backend:

```sh
python -m pip install -e ".[viz,sklearn]"
python docs/examples/backtest/backtest3.py
```

To use the package without a checkout, see the
[source installation command](../index.md#installation). A documentation update
does not make the new APIs available in an older PyPI release.

Guided pages contain Python blocks meant to run **in order in one session**.
Each standalone script starts fresh and embeds its data or uses a fixed random
seed. Numerical results may differ slightly with solver and library versions.
A seed makes a demonstration reproducible; it does not validate the model.

To check every script and guided page in fresh processes, without opening plots:

```sh
python scripts/check_examples.py
```

To regenerate the guided pages’ figures directly from their displayed code:

```sh
python scripts/check_examples.py --render-plots --pattern "*.md" --report .artifacts/guided-examples-execution.json
```

Run these commands from the `QuantToolBox` repository root. The checker uses
this checkout's `src/` directory, starts a fresh process for each script or
guided page, and executes a page's Python blocks in reading order.

The report in `.artifacts/examples-execution.json` records output, warnings,
completion status, source hashes, dependency versions, and duration. Each run
replaces the selected report, including subset runs. To preserve an earlier
result, pass a different `--report` path. `--render-plots` also overwrites the
referenced figures in `docs/assets/examples/`; ordinary checks render figures
without saving them or opening windows.

A successful exit is an execution check, not independent validation of a model.
Read convergence flags and model diagnostics before interpreting estimates.

## Choose a learning path

| Path | Read first | Continue with |
| --- | --- | --- |
| Pricing and allocation | [Bonds](bond.md), then [mean-variance portfolios](mean_variance.md) | [Risk budgets](risk_budgeting.md), then [Black–Litterman](black_litterman.md) |
| Numerical foundations | [Building blocks](building_blocks.md) | Matrix identities, constraint conversion, and finite differences below |
| Statistical estimation | [Regression](regression.md) | Quantile regression, local-level Kalman models, then [Whittle estimation](whittle.md) |
| Classification | [SVM geometry](svm.md) | Dual hard margins, soft margins, then SVM regression |
| Backtesting | `backtest3.py` below | Funding round trip, rebalance schedules, then transaction costs |

Use decimal returns and weights unless an output explicitly says percent.
Keep return and covariance horizons consistent. For fitted models, distinguish
training fit, numerical convergence, and performance on unseen observations.

<a id="standalone-catalog"></a>

## Standalone catalogue

Each script explains the calculation and how to interpret its output. The
[API reference](../api/index.md) embeds the same scripts beside the relevant
functions. Source paths below are relative to the
[original code archive](https://github.com/lcrmorin/hfs-archive). Multiple source
files in a row indicate a combined example. “New Python example” means there is
no corresponding MATLAB script.

### Backtesting

| Python file | Learning goal | MATLAB source file |
| --- | --- | --- |
| [backtest2.py](backtest/backtest2.py) | Rebalancing dates and missing prices | [`Examples/backtest/backtest2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest2.m) |
| [backtest3.py](backtest/backtest3.py) | Rebalancing by hand | [`Examples/backtest/backtest3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest3.m) |
| [backtest4.py](backtest/backtest4.py) | Turnover and trading costs | [`Examples/backtest/backtest4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest4.m) |
| [backtest5.py](backtest/backtest5.py) | Compounding the cost of rebalancing | [`Examples/backtest/backtest5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest5.m) |
| [mdd1.py](backtest/mdd1.py) | Maximum drawdown and its dates | [`Examples/backtest/mdd1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/mdd1.m) |
| [unfunded1.py](backtest/unfunded1.py) | Funded and excess-return backtests | [`Examples/backtest/unfunded1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/unfunded1.m) |
| [unfunded2.py](backtest/unfunded2.py) | A funding round trip | [`Examples/backtest/unfunded2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/unfunded2.m) |

### Econometrics

| Python file | Learning goal | MATLAB source file |
| --- | --- | --- |
| [gmm1.py](ects/gmm1.py) | OLS, likelihood, and moment conditions | [`Examples/ects/gmm1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/gmm1.m) |
| [kalman1b.py](ects/kalman1b.py) | Likelihood sensitivity to initialization | [`Examples/ects/kalman1b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman1b.m) |
| [kalman1c.py](ects/kalman1c.py) | Time-domain and frequency-domain estimation | [`Examples/ects/kalman1c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman1c.m) |
| [kalman2a.py](ects/kalman2a.py) | Filtering a level and a slope | [`Examples/ects/kalman2a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman2a.m) |
| [kalman2b.py](ects/kalman2b.py) | Whittle estimation before trend filtering | [`Examples/ects/kalman2b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman2b.m) |
| [kalman2c.py](ects/kalman2c.py) | Likelihood estimation before trend filtering | [`Examples/ects/kalman2c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman2c.m) |
| [kalman3a.py](ects/kalman3a.py) | A multivariate state-space model | [`Examples/ects/kalman3a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3a.m) |
| [kalman3b.py](ects/kalman3b.py) | Time-varying matrix representation | [`Examples/ects/kalman3b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3b.m) |
| [kalman3c.py](ects/kalman3c.py) | Uncertainty around filtered states | [`Examples/ects/kalman3c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3c.m) |
| [kalman3d.py](ects/kalman3d.py) | Identification before state-space estimation | [`Examples/ects/kalman3d.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3d.m) |
| [kalman4a.py](ects/kalman4a.py) | Regression coefficients as latent states | [`Examples/ects/kalman4a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman4a.m) |
| [kalman4b.py](ects/kalman4b.py) | Estimating coefficient process noise | [`Examples/ects/kalman4b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman4b.m) |
| [ml2.py](ects/ml2.py) | Maximum likelihood and covariance estimators | [`Examples/ects/ml2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml2.m) |
| [ml3.py](ects/ml3.py) | A beta likelihood for bounded observations | [`Examples/ects/ml3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml3.m) |
| [ml4.py](ects/ml4.py) | Analytical derivatives in maximum likelihood | [`Examples/ects/ml4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml4.m) |
| [panel1.py](ects/panel1.py) | A first local-level filter | [`Examples/ects/panel1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/panel1.m) |
| [quantile1.py](ects/quantile1.py) | Quantiles as asymmetric-loss minimizers | [`Examples/ects/quantile1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/quantile1.m) |
| [quantile2.py](ects/quantile2.py) | Monte Carlo comparison of OLS and LAD | [`Examples/ects/quantile2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/quantile2.m) |
| [robust2.py](ects/robust2.py) | OLS, median, LAD, and Huber regression | [`Examples/ects/robust2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/robust2.m) |
| [robust3.py](ects/robust3.py) | Iterative and exact quantile regression | [`Examples/ects/robust3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/robust3.m) |
| [varx1a.py](ects/varx1a.py) | A first vector autoregression | [`Examples/ects/varx1a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1a.m) |
| [varx1b.py](ects/varx1b.py) | Testing predictive restrictions in a VAR | [`Examples/ects/varx1b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1b.m) |
| [varx1c.py](ects/varx1c.py) | Contemporaneous residual dependence | [`Examples/ects/varx1c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1c.m) |
| [varx1d.py](ects/varx1d.py) | A restricted VAR | [`Examples/ects/varx1d.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1d.m) |
| [varx1e.py](ects/varx1e.py) | Selecting a VAR lag order | [`Examples/ects/varx1e.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1e.m) |
| [varx2a.py](ects/varx2a.py) | Adding exogenous regressors to a VAR | [`Examples/ects/varx2a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx2a.m) |
| [varx2b.py](ects/varx2b.py) | Restricted VARX least squares | [`Examples/ects/varx2b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx2b.m) |
| [varx2c.py](ects/varx2c.py) | Restricted VARX likelihood | [`Examples/ects/varx2c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx2c.m) |
| [varx3.py](ects/varx3.py) | OLS as a zero-lag VAR | [`Examples/ects/varx3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx3.m) |
| [varx4a.py](ects/varx4a.py) | Seemingly unrelated regressions | [`Examples/ects/varx4a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx4a.m) |
| [varx4b.py](ects/varx4b.py) | Restrictions across a three-equation system | [`Examples/ects/varx4b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx4b.m) |
| [varx5a.py](ects/varx5a.py) | Structural and reduced-form systems | [`Examples/ects/varx5a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx5a.m) |
| [whittle1.py](ects/whittle1.py) | A spectral fit of a local-level model | [`Examples/ects/whittle1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/whittle1.m) |
| [whittle2.py](ects/whittle2.py) | Supplying a custom spectral density | [`Examples/ects/whittle2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/whittle2.m) |

### Numerical mathematics

| Python file | Learning goal | MATLAB source file |
| --- | --- | --- |
| [grad2.py](maths/grad2.py) | Finite differences for a coupled function | [`Examples/maths/grad2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad2.m) |
| [grad3.py](maths/grad3.py) | Differentiating a separable exponential | [`Examples/maths/grad3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad3.m) |
| [grad4.py](maths/grad4.py) | Checking a product-rule derivative | [`Examples/maths/grad4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad4.m) |
| [grad5.py](maths/grad5.py) | Equivalent formulas, equivalent gradients | [`Examples/maths/grad5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad5.m) |
| [hess2.py](maths/hess2.py) | Curvature and mixed derivatives | [`Examples/maths/hess2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/hess2.m) |
| [pdgm1.py](maths/pdgm1.py) | FFT coefficients and spectral scaling | [`Examples/maths/pdgm1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/pdgm1.m) |
| [pdgm2.py](maths/pdgm2.py) | Periodogram frequency resolution | [`Examples/maths/pdgm2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/pdgm2.m) |

### Matrix operations

| Python file | Learning goal | MATLAB source file |
| --- | --- | --- |
| [matrix2.py](matrix/matrix2.py) | Vectorization matrix identities | [`Examples/matrix/matrix2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/matrix2.m) |
| [reshape1.py](matrix/reshape1.py) | Reshaping and symmetric reconstruction | [`Examples/matrix/reshape1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/reshape1.m) |

### Optimization

| Python file | Learning goal | MATLAB source file |
| --- | --- | --- |
| [explicit2.py](optim/explicit2.py) | Equality constraints as free coordinates | [`Examples/optim/explicit2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/explicit2.m) |
| [explicit3.py](optim/explicit3.py) | Fixing selected coefficients at zero | [`Examples/optim/explicit3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/explicit3.m) |
| [prox_turnover1.py](optim/prox_turnover1.py) | Penalty versus turnover budget | [`Examples/optim/prox_turnover1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/prox_turnover1.m) |
| [proximal1.py](optim/proximal1.py) | Projection onto intersecting constraints | [`Examples/optim/proximal1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/proximal1.m) |
| [reusable_qp.py](optim/reusable_qp.py) | Reusing a portfolio QP as the carbon cap changes | New Python example |

### Portfolio construction

| Python file | Learning goal | MATLAB source file |
| --- | --- | --- |
| [test_bl2.py](rpb/test_bl2.py) | How views change portfolio weights | [`Examples/rpb/test_bl2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl2.m) |
| [test_bl3.py](rpb/test_bl3.py) | Comparing views at matched volatility | [`Examples/rpb/test_bl3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl3.m) |
| [test_bl4.py](rpb/test_bl4.py) | A tracking-error frontier | [`Examples/rpb/test_bl4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl4.m) |
| [test_bl5.py](rpb/test_bl5.py) | Prior uncertainty and portfolio risk | [`Examples/rpb/test_bl5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl5.m) |
| [test_bl6.py](rpb/test_bl6.py) | Cross-checking a tracking-error solution | [`Examples/rpb/test_bl6.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl6.m) |
| [test_box1.py](rpb/test_box1.py) | Risk budgets under allocation limits | [`Examples/rpb/test_box1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_box1.m) |
| [test_erc2.py](rpb/test_erc2.py) | Capital weights versus risk budgets | [`Examples/rpb/test_erc2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_erc2.m) |
| [test_erc3.py](rpb/test_erc3.py) | Unequal risk-contribution targets | [`Examples/rpb/test_erc3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_erc3.m) |
| [test_lasso1.py](rpb/test_lasso1.py) | Budget constraints and portfolio penalties | [`Examples/rpb/test_lasso1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso1.m) |
| [test_lasso2.py](rpb/test_lasso2.py) | Static and reference-based regularization | [`Examples/rpb/test_lasso2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso2.m) |
| [test_lasso3.py](rpb/test_lasso3.py) | When an L1 penalty cannot help | [`Examples/rpb/test_lasso3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso3.m)<br>[`Examples/rpb/test_lasso4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso4.m) |
| [test_lasso5.py](rpb/test_lasso5.py) | Choosing the regularization target | [`Examples/rpb/test_lasso5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso5.m) |
| [test_minvar2.py](rpb/test_minvar2.py) | Reading portfolio constraints | [`Examples/rpb/test_minvar2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_minvar2.m) |
| [test_mvo2.py](rpb/test_mvo2.py) | Three ways to specify mean-variance portfolios | [`Examples/rpb/test_mvo2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_mvo2.m) |
| [test_mvo3.py](rpb/test_mvo3.py) | Long-only and capped frontiers | [`Examples/rpb/test_mvo3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_mvo3.m) |

### Statistics

| Python file | Learning goal | MATLAB source file |
| --- | --- | --- |
| [cov1.py](stats/cov1.py) | Uncertainty estimates for regression | [`Examples/stats/cov1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/cov1.m) |
| [elasticnet1.py](stats/elasticnet1.py) | Mixing L1 and L2 penalties | [`Examples/stats/elasticnet1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/elasticnet1.m)<br>[`Examples/stats/elasticnet2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/elasticnet2.m) |
| [kalman1.py](stats/kalman1.py) | Estimating changing regression coefficients | [`Examples/stats/kalman1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/kalman1.m) |
| [kalman2.py](stats/kalman2.py) | Sensitivity to the initial state | [`Examples/stats/kalman2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/kalman2.m) |
| [kernel1.py](stats/kernel1.py) | Bandwidth and marginal density estimates | [`Examples/stats/kernel1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/kernel1.m) |
| [lasso1.py](stats/lasso1.py) | A lasso coefficient path | [`Examples/stats/lasso1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/lasso1.m) |
| [lasso2.py](stats/lasso2.py) | Lasso versus unpenalized least squares | [`Examples/stats/lasso2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/lasso2.m) |
| [pca1.py](stats/pca1.py) | Explained variance with correlated variables | [`Examples/stats/pca1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/pca1.m) |
| [qreg1.py](stats/qreg1.py) | Conditional quantiles versus conditional means | [`Examples/stats/qreg1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/qreg1.m) |
| [qreg2.py](stats/qreg2.py) | Local polynomial quantile curves | [`Examples/stats/qreg2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/qreg2.m) |
| [ridge2.py](stats/ridge2.py) | Selecting ridge shrinkage by coefficient norm | [`Examples/stats/ridge2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/ridge2.m) |

### Support vector machines

| Python file | Learning goal | MATLAB source file |
| --- | --- | --- |
| [svm2.py](svm/svm2.py) | The dual hard-margin classifier | [`Examples/svm/svm2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm2.m) |
| [svm3.py](svm/svm3.py) | Soft margins and hinge penalties | [`Examples/svm/svm3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm3.m) |
| [svm4.py](svm/svm4.py) | The dual soft-margin classifier | [`Examples/svm/svm4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm4.m) |
| [svm5.py](svm/svm5.py) | Hard and soft margin examples | [`Examples/svm/svm5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm5.m) |
| [svm6.py](svm/svm6.py) | Loss functions in SVM regression | [`Examples/svm/svm6.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm6.m) |
| [svm7.py](svm/svm7.py) | Dual formulations of regression losses | [`Examples/svm/svm7.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm7.m) |
| [svm8.py](svm/svm8.py) | A larger simulated regression comparison | [`Examples/svm/svm8.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm8.m) |

[Input-output and climate scenarios](climate_accounting.md) traces consumption footprints and compares mitigation paths.

[Reuse course calculations](course_functions.md): constrained carbon ceilings, inverse budgets, project appraisal, finite default counts and parameterized physical responses.

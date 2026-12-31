# Library alternatives

<a id="choosing-an-alternative"></a>
<a id="current-implementation-status"></a>
<a id="replacement-boundaries"></a>

Find the calculation you need, then check how QuantToolBox handles it
and when to call another library directly. Before comparing results,
match the data, objective, units, missing values and stopping rules.
Check which outputs you need when a fit fails or a solution is ambiguous.

The [API reference](api/index.md) describes the source checkout. An installed
release may expose fewer functions. The [interoperability recipes](library_interoperability.md)
show how to match inputs and compare predictions, forecasts and rolling estimates.

See [local setup](release_preparation.md#local-setup) for minimum versions.
Install the `sklearn` extra for scikit-learn fits and `calendars` for named
exchanges. The toolbox loads these libraries only when you request them.
The [benchmark runner](release_preparation.md#checks) uses the `benchmarks`
extra, including `qpsolvers`. Timings below apply to the stated workloads.

<a id="completed-technical-comparisons"></a>
<a id="teaching-comparisons"></a>

For worked comparisons with basic implementations, see the optional
[HSF lessons](https://github.com/lcrmorin/HSF-Notebooks/blob/main/COMPARISONS.md).

## Dates (`dates/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Spreadsheet dates | [`convert.py`](api/dates.md#date-formats) uses pandas for Excel serial dates from 1 March 1900 onward. | Check the workbook’s date origin before passing serial numbers to pandas. |
| Rebalancing dates | `rebalancing.py` selects observations from supplied sessions or an optional named exchange calendar. | Use [pandas-market-calendars](https://github.com/rsheftel/pandas_market_calendars) for exchange holidays. Explicit sessions need no extra dependency. Omitting both keeps the default date selection and rollback rules. |

## Stats (`stats/`)

### Distributions

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Normal, Student t, chi-square and F | `distributions.py` wraps `scipy.stats`. | Use SciPy directly for a distribution object or the toolbox for its existing argument order. |
| Beta, lognormal and inverse Gaussian | SciPy supplies `beta`, the normal CDF and log density in log coordinates, and `invgauss`. | The comparisons matched after mapping the lognormal parameters to `s=sigma, scale=exp(mu)` and the inverse Gaussian to `mu/lam, scale=lam`. |
| Bates distribution | `bates_cdf` and `bates_pdf` use `scipy.stats.irwinhall(n, scale=1/n)`. | A mean of uniforms rescales their sum. Tests cover support, shape and moments. |
| Poisson-binomial probabilities | `poisson_binomial_pmf` uses SciPy’s `poisson_binom`. | The FFT and direct recursion comparisons agreed. Like `irwinhall`, this function is available at the supported SciPy 1.15 minimum. |
| Order statistics | `order_statistic_cdf` uses `scipy.stats.binom.sf(i-1, n, F_x)`. | Use `order_statistic_ppf` for a quantile on a supplied sample grid. |
| Skew-normal | SciPy’s `skewnorm` supplies probabilities, quantiles, moments and sampling. | Map `eta, xi, omega` to `a, loc, scale`. The density, CDF and `mvsk` moment checks agreed. |
| Skew-t | The Azzalini skew-t CDF uses `bvt_cdf`. SciPy’s `jf_skew_t` implements the distinct Jones–Faddy family. | Randomized integration varied by about `1e-4`. In the measured quantile calculation, a tolerance of `1e-4` was about four times faster than `1e-8` with no observed loss of accuracy. |
| Multivariate normal and t | `multivariate.py` delegates CDF integration to SciPy’s Genz methods. `bvn_cdf` and `bvt_cdf` take `x, y, rho` and, for t, `nu`. `bvn_pdf` uses a broadcasting closed form. | Use SciPy for general covariance matrices. The multivariate t CDF varied by about `1e-4` across repeated quasi-Monte Carlo evaluations. |
| Ratio of normals | `normal_ratio_cdf` and `normal_ratio_pdf` implement Hinkley’s ratio of independent normal variables. | The SciPy distributions reviewed had no matching general ratio law. |
| Quadratic forms | `gqf1_*` and `gqf2_*` implement generalized quadratic-form distributions for Delta–Gamma VaR. | The libraries reviewed had no matching general implementation. |

### Moments and rolling windows

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Skewness and kurtosis | `moments.py` centers each column and calls SciPy with NaN omission and no bias correction. | Match Pearson kurtosis (`fisher=False`), which is three for a normal distribution. |
| Rolling volatility | pandas computes sample standard deviations. The adapter centers columns and rescales extreme values for stability. | Match the inclusive `n_lags + 1` window, missingness threshold and alignment of returns with prices. A window containing infinity gives an undefined result. |
| Rolling correlation | The toolbox centers paired observations. With `method=2` it computes returns inside each window using valid pairs. | A direct pandas calculation changed when a large constant was added. Check centering and which rows form the returns before comparing. |
| Portfolio concentration and covariance | `active_share`, `herfindahl_index`, `asynchronous_cov` and `weekly_cov` use the toolbox’s weight and sampling conventions. | Match the benchmark weights or observation dates. The alternatives reviewed had no direct equivalents for this set. |

### Regression and response curves

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Ordinary least squares | `regression/ols.py` uses NumPy minimum-norm least squares, drops incomplete rows and adds no intercept. It uses residual degrees of freedom and flags unavailable inference under rank deficiency. | statsmodels `OLS` offers broader diagnostics. The comparisons covered coefficients, covariance and collinear designs. For weights or restrictions, see [econometrics](#econometrics-econometrics). |
| Ridge | `ridge` reuses one SVD across penalties and reports effective degrees of freedom. Zero penalty gives the minimum-norm solution. `ridge_tau_targeted` targets an L2 budget. | Use scikit-learn `Ridge` for sparse designs or `RidgeCV` to select a penalty by cross-validation. |
| Lasso | `lasso_fit` uses scikit-learn with `alpha=lambda_/n` for positive penalties, with no automatic intercept or scaling. Zero uses least squares. | For pipelines use `Lasso` or `LassoCV`. For iteration histories use `lasso_ccd` or `lasso_admm`. A hard L1 budget calls for `lasso_tau_constrained`. |
| Lasso paths | `lasso_regularization_path` defaults to `"ccd"`. | Select `backend="sklearn"` to solve distinct positive penalties together. The adapter restores order and duplicates and uses least squares at zero. |
| ElasticNet | `elastic_net_fit` maps `lambda_/n` to scikit-learn’s `alpha` and the toolbox’s `alpha` to `l1_ratio`. | Match the intercept and scaling to the Lasso convention. Zero penalty uses least squares and pure ridge uses the shared SVD. `elastic_net_ccd` exposes the iterations. |
| Kernel estimation | `regression/kernel.py` supplies density, conditional mean, quantile and payoff estimates. Matched bandwidths gave agreement in the comparisons. | Use statsmodels `KernelReg` for cross-validated bandwidths and local constant or linear regression. **Open question** — which specialized outputs and bandwidth rules can a common implementation preserve? |
| Quantile regression | `quantile_regression` uses SciPy HiGHS and returns the positive and negative residual slacks `u` and `v`. | Use statsmodels `QuantReg` for inference or scikit-learn `QuantileRegressor` for pipelines. Match penalties, intercepts and tie handling, especially with rank-deficient designs. |
| Robust regression | `regression/robust.py` sets the Huber cutoff in response units. Smooth scores use HC1 covariance. LAD and quantile M-estimates omit inference. | statsmodels `RLM` estimates scale and offers Huber, Tukey, Andrew’s wave and Hampel losses. Median `QuantReg` fits LAD. **Open question** — can a shared implementation preserve the scale and covariance conventions? |
| Dose–response curves | `dose_response.py` implements log-logistic, log-normal, Weibull and hormetic curves. | R’s `drc` offers comparable models. Check the curve parameterization for each family. |

## Econometrics (`econometrics/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Weighted and restricted least squares | `ols_estimation` solves a square-root-weighted NumPy system. It excludes rows with zero weight or missing data and requires full rank in the free parameters. | statsmodels `WLS` provides an inference comparison. Pass `restriction=(RR, r)` to the toolbox for `theta = RR @ gamma + r`, where `gamma` contains the free parameters. |
| GMM and maximum likelihood | `gmm_estimation` and `ml_estimation` use SciPy optimization with the same affine restriction. | Consider statsmodels `GMM` or `GenericLikelihoodModel` and [linearmodels](https://github.com/bashtage/linearmodels) for GMM and instrumental variables. Match weighting, restricted parameters and covariance estimates. |
| VAR and VARX | `varx_estimate` fits the toolbox model directly. It accepts `restriction=(RR, r)` on stacked coefficients. `varx_estimate_cml` iterates the concentrated likelihood. | Use [statsmodels VAR](library_interoperability.md#ordinary-var-use-statsmodels-directly) for ordinary forecasts, lag selection, impulse responses and variance decomposition. Comparisons covered orders 0, 1, 2 and 4, deterministic terms, missing rows and covariance normalization. Restricted fits and packed results need separate handling. |
| Kalman filtering | `kalman_filter` predicts before updating. For singular innovations it evaluates the density on its support and rejects observations outside that support. | Use statsmodels `MLEModel` for smoothing, parameter fitting or diffuse initialization. **Open question** — can another filter match the state timing and singular likelihoods? |
| Whittle estimation | `whittle.py` fits spectral densities to a periodogram with SciPy BFGS. Check [convergence](api/econometrics.md#whittle-convergence) before interpreting the result. | The econometrics packages reviewed had no matching Whittle fit. Compare a time-domain likelihood on the same series when available. |
| Unit-root tests | `tests.py` calls statsmodels `adfuller`. | [arch](https://github.com/bashtage/arch) also offers Phillips–Perron, DFGLS, KPSS and Zivot–Andrews tests. |

## Optimization (`optim/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Norms, turnover and constraints | `proximal.py` and `projection.py` combine linear and box constraints with Dykstra projections, checking feasibility and convergence of the corrections. | [pyproximal](https://github.com/PyLops/pyproximal) offers overlapping norm operators for inverse problems. Check the full intersection of portfolio constraints when comparing results. |
| Transformed L1 objective | `solve_l1_linear_program` uses SciPy HiGHS with an exact epigraph formulation, linear constraints and bounds. | Compare with SLSQP using `minimize_l1_objective`. Inspect feasibility and solver success before comparing objectives. |
| One quadratic program | `solve_qp` builds a CVXPY problem with optional ridge, Lasso and turnover terms. | For a single calculation use the wrapper. A direct OSQP call requires a separate formulation of absolute-value terms. |
| Repeated quadratic programs | `ReusableQP` reuses a parameterized CVXPY problem in mean-variance and tracking-error frontiers and target searches. Only the linear term, right-hand sides and existing finite bound values may vary. | In batches of ten linear objectives on long-only portfolios of 10, 50 and 100 assets, covariance, budget, intensity cap and bounds stayed fixed. Cached CVXPY was **2.3–4.4 times faster** and OSQP via `qpsolvers` **1.9–6.3 times faster** than rebuilding each problem. These timings cover only those batches. |
| Bracketed roots | The toolbox retains `bisection` and `bisection2` after the eight-case comparison. Failed elements return `NaN`. `bisection2` passes state through calls and evaluates successful states at the final roots. Ignore failed state entries. | Use `brentq` or `bisect` for scalar roots. For pure array functions, [SciPy `elementwise.find_root`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.elementwise.find_root.html) returns per-element status. Use `np.where(result.success, result.x, np.nan)` to mask failed roots. It has no matching state return. |

The root comparison used an absolute bracket tolerance of `1e-10`. It covered
broadcasting, endpoint roots, invalid brackets, nonfinite endpoint and interior
values, an isolated nonfinite point, iteration exhaustion and reversed bounds.
An isolated gap can affect only one algorithm if the other never evaluates
there. Neither solver guarantees a root across a discontinuity. SciPy showed
no speedup for batches of 1, 100 and 10,000 cheap quadratic roots. For an
expensive pure function, compare evaluation counts on your own workload.

## Portfolio (`portfolio/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Portfolio weights and forecasts | Mean-variance and tracking-error optimization share a QP interface with ridge and Lasso penalties. `black_litterman.py` combines forecasts with prior returns. | Matched standard portfolios agreed. [PyPortfolioOpt](https://github.com/robertmartin8/PyPortfolioOpt) also offers mean-variance and Black–Litterman models, CVaR and discrete allocation. Match the return and uncertainty conventions. |
| Risk budgets | `risk_budgeting.py` supports box and linear constraints, Gaussian VaR and expected shortfall budgets, and return or volatility targets. | [riskparityportfolio](https://github.com/mirca/riskparityportfolio) covers basic parity. [skfolio](https://skfolio.org/generated/skfolio.optimization.RiskBudgeting.html) supports bounds and custom constraints. Bounds can make the objectives differ even with the same risk budgets. Match objectives, risk measures and failure handling before interpreting differences. |

## Mixtures (`mixtures/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Gaussian mixture fitting | `gaussian_mixture_fit` uses scikit-learn `GaussianMixture` with two components, multiple initializations and covariance regularization. It orders components by their first mean coordinate. | Choose `estimate_em_mixture` for explicit EM or fixed weights. It checks parameter changes, while scikit-learn checks the lower bound per observation. |
| Mixture risk | `gaussian_mixture.py` computes moments, VaR, expected shortfall, risk contributions and risk budgets from fitted parameters. | A fitted density gives the inputs for these separate portfolio calculations. |
| Jump diffusion | `jump_diffusion.py` calculates risk measures conditional on the specified jump model. | The alternatives reviewed had no matching set of jump-diffusion risk measures. |

## SVM (`svm/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Linear classification | `svm_classification` uses scikit-learn `SVC` for a soft margin with hinge loss. The primal and SVC fits agreed to at least three decimal places in the recorded comparison. | Match `C` to the summed loss and scale features explicitly. Use the named primal or dual formulations for hard margins, different losses or explicit QP constraints. |
| Support vector regression | `svm_regression` uses scikit-learn `SVR` for epsilon-insensitive loss and returns per-row slacks and signed dual coefficients. | At `epsilon=0` the loss becomes absolute error. Use the explicit primal or dual functions for least-squares SVM, or scikit-learn directly for nonlinear kernels. |

## Spline (`spline/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Natural interpolation and smoothing | `fit_smoothing_spline` uses SciPy `CubicSpline` at `p=1` and `make_smoothing_spline` for interior weights with at least five knots. It normalizes weights, handles smaller systems and fits a line at `p=0`. | Natural interpolation matched SciPy to machine precision. For smoothing, `lam=(1-p)/p` after weight normalization. `UnivariateSpline` uses a residual bound `s` instead. The toolbox preserves its coefficient object, linear extrapolation, derivatives, integration and inversion. |

## Maths (`maths/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Numerical derivatives | `numerical_diff.py` uses fixed, magnitude-scaled steps for gradients, Jacobians and Hessians. | Use [numdifftools](https://github.com/pbrod/numdifftools) for adaptive steps and Richardson extrapolation. Compare accuracy and evaluation cost at the parameter scales of the likelihood or Whittle fit. |
| Exponential smoothing | `compute_ewma` uses decay rates, `dt` and raw second moments. By default the initial variance uses the full history. | For a causal estimate supply `initial_volatility` known before the first return. To compare with pandas `ewm`, match initialization, scaling and the weight `alpha = lambda * dt`. |
| Geometric Brownian motion | `simulation.py` uses Cholesky factors and cumulative sums for simulated paths. | Consider QuantLib for a larger pricing model. |
| Riccati and Lyapunov equations | `simulation.py` calls `scipy.linalg`. | Use SciPy directly for its matrix equation interfaces. Check sign and transpose conventions. |

## Backtest (`backtest/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Holdings, returns and costs | `returns.py`, `stats.py` and `reporting.py` track holdings, trades and fees explicitly. | [vectorbt](https://github.com/polakowo/vectorbt), `bt`, `backtrader` and `zipline` offer broader frameworks. For large workloads consider Numba-based vectorbt. Match execution dates, price alignment, turnover and cost accounting first. |

## Linear algebra (`linalg/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Special matrices and packing | `special_matrices.py` calls `statsmodels.tsa.tsatools` for commutation, duplication and elimination matrices. | Select `vech(..., method=2)` for column-wise packing. The default `vech` and `xpnd` use row order. The toolbox’s reshape helpers retain their recycling convention. |

## Bond & sustainable finance (`bond/`, `sustainable_finance/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Bond pricing | `bond_price`, `bond_ytm` and `coupon_yield` work with explicit payment schedules and flat yields. | Use [QuantLib-Python](https://github.com/lballabio/QuantLib-SWIG) for day counts, calendars and callable or amortizing structures. |
| Sector risk | [Bond quadratic forms](api/bond.md#sector-risk) and `risk.py` cover modified duration, duration times spread and an optional active-share term. `bond_portfolio_metrics` aggregates the exposures. | Match the benchmark and sector aggregation. The surveyed tools offered no equivalent combination. |
| Project appraisal | `project_appraisal` discounts cash flows and uses NumPy polynomial roots for IRR candidates. | Check `irr_status` and `irr_candidates` when sign changes could produce [multiple IRRs](examples/appraisal.md). A single rate would hide the ambiguity. |
| Carbon budgets | `carbon.py` integrates linear, exponential, compound-decline, piecewise-linear and GDP-adjusted paths in closed form. | For numerical integration, match the path between sample dates and distinguish annual amounts from continuous rates. |
| Input-output accounting | `eeio.py` computes footprints, intensity tiers and tax incidence. | Match sector orientation and scalar, vector or scenario pass-through inputs. Workbook loading stays outside the calculation. |
| ESG portfolios | `esg_beta_star`, `esg_minimum_variance` and `pedersen_portfolio` implement Roncalli’s implied-ESG-beta tilt and the Pedersen–Fitzgibbons–Pomorski (2021) frontier. | Check the tilt and objective before comparing with a general portfolio solver. |
| Climate paths | `dice.py` supplies configurable DICE-2013R calibration and time scaling. `climate.py` uses fixed historical parameters and initial conditions. Both simulate supplied output and abatement paths. | Check the calibration, starting year and update interval. Consider an integrated DICE implementation such as [pyDICE](https://github.com/mattwoodruff/pyDICE) when the task includes economic optimization. |
| Biodiversity | `ecology.py` implements species-area, endemics-area and abundance relationships and Hurlbert’s rarefaction. | [scikit-bio](https://github.com/scikit-bio/scikit-bio) and R’s `vegan` are useful for general diversity and rarefaction comparisons. Match the sampling model. |
| Grid resolution | `compute_horizontal_resolution` converts angular spacing into cell resolution in kilometres. | Match latitude and the spherical Earth assumption when comparing with geospatial tools. |
| Welfare | `cobb_douglas_welfare` evaluates demand and compensating and equivalent variation in closed form. | To check demand independently, maximize utility under the same budget. The `*_numerical` fields also use closed-form expressions. |
| Entropy | `entropy.py` computes marginal and joint entropies, mutual information and Markov-chain changes over time. | `scipy.stats.entropy` covers marginal entropy. Check the logarithm base and normalization. |
| Rating transitions | `estimate_markov_generator` implements the Israel–Rosenthal–Wei (2001) generator repair. | The reviewed tools had no equivalent repair for a rating transition matrix. |

## Credit models (`credit/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Option prices | `structural.py` uses one cost-of-carry parameter `b` for equity, futures and FX options, also within jump models. | [py_vollib](https://github.com/vollib/py_vollib) and `mibian` offer Greeks and implied volatility. Match the carry convention. |
| Structural default models | `structural.py` implements Merton, extended Merton, Black–Cox, jump, climate-transition and Reinders models. | The reviewed QuantLib credit routines price from hazard curves. A structural calculation starts from assets, liabilities and a default rule. |
| Generator-based survival | `reduced_form.py` uses a matrix exponential for survival, density and hazard from a continuous-time generator. | The survival libraries reviewed had no matching generator interface. |
| Piecewise-constant hazards | `reduced_form.py` evaluates, inverts and simulates a supplied hazard curve. | Use [lifelines](https://github.com/CamDavidsonPilon/lifelines) or scikit-survival to estimate models from observed events with possible censoring. |

## Copula (`copula/`)

| Task | QuantToolBox | Alternatives and trade-offs |
|---|---|---|
| Clayton, Frank and Gumbel | `families.py` allows a different `theta` per observation. | The statsmodels copula classes use an instance parameter. CDF, density and Kendall’s tau agreed at float64 precision for matched inputs. |
| Gaussian copula | `gaussian_copula_cdf` and `gaussian_copula_pdf` reuse normal distribution helpers. | Comparisons with statsmodels `GaussianCopula` agreed in two and three dimensions. |
| Student t copula | `student_copula_cdf` uses SciPy’s multivariate t probabilities. Its density was checked against statsmodels. | In statsmodels 0.14.6, `StudentTCopula.cdf()` raises `NotImplementedError`. |
| Bounds and independence | `families.py` uses minimum, maximum and product formulas for Fréchet–Hoeffding bounds and independence. | These calculations need no fitted copula. |
| Other families | `families.py` includes AMH, Gumbel–Barnett, Galambos, Hüsler–Reiss, Plackett, FGM, cubic, logistic-Gumbel, Marshall–Olkin, Sloane and nested Gumbel. | statsmodels, [Copulas](https://github.com/sdv-dev/Copulas) and [pyvinecopulib](https://github.com/vinecopulib/pyvinecopulib) differed in family coverage. Check parameter support and density availability for each family. |
| Dependence measures | `spearman_rho_numeric` integrates a supplied copula CDF. `dependence.py` also includes Clayton and Gumbel rho, Debye and dilogarithm functions. | A named-family measure may suffice for a fixed family. Use the integral for a custom CDF. |
| Conditional simulation | `simulate_from_conditional_cdf` uses bisection to solve `conditional_cdf(u1, u2) = v2` for `u2`. | Use this callback interface for supplied draws and a custom conditional CDF. |
| Gaussian and Student t simulation | `simulate_gaussian_copula` and `simulate_student_copula` accept `corr`, `n_samples` and `random_state`. | statsmodels also offers Cholesky-based sampling via `GaussianCopula.rvs` and `StudentTCopula.rvs`. |

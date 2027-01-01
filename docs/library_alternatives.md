# Library alternatives

<a id="choosing-an-alternative"></a>
<a id="current-implementation-status"></a>
<a id="replacement-boundaries"></a>

For an ordinary fit, forecast or optimization, start with the library that
solves the problem directly. Choose QuantToolBox when you need a particular
convention, want to see the algorithm at work, or need a model that the
standard call cannot express.

| What do you need? | Where to start | Example |
|---|---|---|
| A standard calculation | Call the library directly. | Use statsmodels `VAR` for lag selection, forecasts and impulse responses. |
| A standard calculation with toolbox conventions | Use a toolbox function that calls the library. | `lasso_fit` divides the penalty by the sample size before calling scikit-learn. |
| A demonstration | Run the explicit algorithm on a small example and compare the result with a reference fit. | `lasso_ccd` records the coefficients before each sweep. |
| A specialized calculation | Keep the model in QuantToolBox and use library solvers for its numerical steps. | `varx_estimate` can impose restrictions across equations and preserve gaps in a time series. |

Browse [statistical learning](#statistical-learning), [portfolio optimization](#portfolio-optimization),
[time series](#time-series), [financial tools](#financial-tools) or
[numerical methods](#numerical-methods). The [implementation candidates](#implementation-candidates)
at the end identify where a new comparison would be useful.

NumPy, SciPy, pandas, statsmodels and CVXPY come with QuantToolBox.
Install [the optional extras](examples/index.md#set-up-and-run) for
scikit-learn (`sklearn`), exchange calendars (`calendars`) or Matplotlib
(`viz`). See the [API reference](api/index.md) for arguments and return
values and the [interoperability recipes](library_interoperability.md)
for runnable comparisons.

<a id="completed-technical-comparisons"></a>
<a id="teaching-comparisons"></a>
<a id="stats-stats"></a>
<a id="regression-and-response-curves"></a>

## Statistical learning

### One regression, three ways to fit it

Take two observations, `x = [1, 2]` and `y = [2, 4]`. Fit a straight
line through the origin. Least squares gives a slope of **2**. With a
Lasso penalty of 1 on the absolute slope, the objective becomes
`0.5 * ((2 - b)**2 + (4 - 2*b)**2) + abs(b)`.

| Way to fit the line | Setting | Slope |
|---|---|---|
| [scikit-learn Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html) | `alpha=0.5, fit_intercept=False` | 1.8 |
| QuantToolBox `lasso_fit` | `lambda_=1` | 1.8 |
| Explicit coordinate descent in `lasso_ccd` | `lambda_=1` | 1.8 |

Why halve the penalty? Scikit-learn divides the squared error by the
number of observations. Divide the penalty by the same number to keep
the minimum in the same place. If the slope **must be at most 1 in
absolute value**, the answer changes to **1**. `lasso_tau_constrained`
searches for the penalty that meets this budget. Check the achieved norm
against your tolerance.

Use [a pipeline](library_interoperability.md#a-training-pipeline-and-a-toolbox-fit)
for preprocessing and cross-validation. To study how coefficients shrink,
compare [the fitted paths](examples/regression.md) with the
[linear models lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/00a_linear_models.ipynb).
With duplicate predictors, compare predictions and objective values because
several coefficient vectors can fit equally well.

### Linear models and restrictions

| Task | Standard starting point | When QuantToolBox helps |
|---|---|---|
| [Mean response or event probability](examples/basics_regression.md) | NumPy `lstsq`, statsmodels `OLS` or `Logit`. Include an intercept explicitly when needed. | `ols` drops incomplete rows, uses a minimum-norm fit and flags unavailable inference when the design loses rank. The logistic example calls `Logit` directly. |
| Weighted least squares | statsmodels `WLS` for a fit with diagnostics. | `ols_estimation` removes zero-weight and incomplete rows, then solves a square-root-weighted system with full rank in the free parameters. |
| Restricted estimation | Use statsmodels or [linearmodels](https://github.com/bashtage/linearmodels) for a supported model and its covariance estimates. | [Least squares, GMM and maximum likelihood](api/econometrics.md#restricted-estimation) share the map `theta = RR @ gamma + r`. Estimate only the free parameters `gamma`. |
| Ridge | scikit-learn `Ridge(alpha=lambda_, fit_intercept=False)` or `RidgeCV`. | `ridge` reuses a single SVD over a grid and reports effective degrees of freedom. `ridge_tau_targeted` selects the nearest **squared** norm on that grid, which may exceed the target. |
| Lasso paths | `lasso_path` or `LassoCV`. | `lasso_regularization_path` with `backend="sklearn"` restores input order and repeated penalties. Zero uses least squares. The default `"ccd"` runs a fixed number of sweeps. `lasso_admm` exposes another iteration scheme. |
| Elastic net | scikit-learn `ElasticNet` with `alpha=lambda_/n` and `l1_ratio` equal to the toolbox `alpha`. Match scaling and intercepts. | `elastic_net_fit` uses scikit-learn for mixed penalties, least squares at zero and the ridge solver for pure L2. `elastic_net_ccd` shows the iterations. |
| Principal components | scikit-learn `PCA` for observations in a pipeline. | `pca` accepts a correlation matrix and reports contributions. It treats **any square input** as a matrix of correlations. For rectangular data it standardizes with sample standard deviations and divides the cross-product by `n`. |

For [score transformations](api/stats.md#statsscoring), use SciPy `rankdata`
and `zscore` for the basic steps. `qscore` divides ranks by `n+1` and
`bz_score` maps a population z-score through the normal CDF and a beta quantile.

### Robust fits, quantiles and smooth curves

| Task | Standard starting point | What changes the result |
|---|---|---|
| [Robust regression](examples/robust_regression.md) | statsmodels `RLM` for a scale estimate and a choice of losses. | The toolbox Huber cutoff is in response units. Smooth scores use HC1 covariance. The LAD and quantile M-estimates omit inference. |
| Conditional quantiles | statsmodels `QuantReg` for inference or scikit-learn `QuantileRegressor(alpha=0, fit_intercept=False)` for an unpenalized model with the supplied design. | `quantile_regression` uses SciPy HiGHS and returns positive and negative slacks. With weights, `u - v = w * (y - X @ beta)`. Compare weighted loss when the optimum is tied. |
| Density and local means | SciPy `gaussian_kde` or statsmodels [`KernelReg`](https://www.statsmodels.org/stable/generated/statsmodels.nonparametric.kernel_regression.KernelReg.html) for local constant and linear fits. | Match the absolute bandwidth first. The toolbox rule uses `1.364 * sample_std * n**(-0.2)`. Keep the per-column density and CDF, higher polynomial orders, local quantiles and payoff grids where needed. |
| Dose–response curves | SciPy `curve_fit` for a specified curve or R’s `drc` for fitted dose–response models. | The toolbox evaluates log-logistic, log-normal, Weibull and hormetic curves. Match the parameterization and endpoints. |

<a id="svm-svm"></a>
<a id="mixtures-mixtures"></a>

### Support vectors and Gaussian mixtures

For [classification and regression](examples/svm.md), start with scikit-learn
`SVC` or `SVR`. The toolbox calls their linear versions in `svm_classification`
and `svm_regression`. Supply both labels `-1` and `+1` for classification.
Regression returns signed dual coefficients and per-observation slacks.
Setting `epsilon=0` gives absolute loss. The explicit primal and dual
solvers use `epsilon=None` for least squares. Use those solvers to
[study the constraints](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/svm_regression.ipynb)
or inspect a hard margin in classification. For predictions alone, the
least-squares version with positive `c` has a simple reference fit in
`Ridge(alpha=1/(2*c), fit_intercept=True)`.

Use scikit-learn `GaussianMixture` to vary the number of components or
covariance structure. [`gaussian_mixture_fit`](examples/library_fits.md)
fits two full-covariance components with that estimator, orders them by
the first mean coordinate and reports total log likelihood.
`estimate_em_mixture` exposes expectation–maximization (EM) and can
hold the mixing weights fixed. The [probability lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/probability_models.ipynb)
shows why a single observation can change groups even when the mixing
weights stay fixed. The [mixture and jump models](api/mixtures.md)
also calculate portfolio value at risk, expected shortfall, contributions
and risk budgets.

<a id="portfolio-portfolio"></a>

## Portfolio optimization

### Which portfolio are you asking for?

Start with [return and volatility](examples/basics_portfolio.md) for fixed
weights. NumPy gives both with a dot product and a quadratic form. Once
the weights are unknown, write down the objective before choosing a solver.
For concentration, `herfindahl_index` reports the sum of squared weights,
its reciprocal and an optional benchmark ratio. It uses weights as supplied. For attribution,
[`beta_pi_alpha`](api/portfolio.md#portfolioattribution) separates the excess
return explained by market exposure from the residual.

| Task | Standard starting point | What to match |
|---|---|---|
| [Mean–variance allocation](examples/mean_variance.md) | [PyPortfolioOpt](https://github.com/robertmartin8/PyPortfolioOpt) or CVXPY. | `mvo_portfolio` minimizes half the variance minus `gamma` times return before penalties. For positive `gamma` use quadratic utility with `risk_aversion=1/gamma`. At zero, minimize variance. |
| [Combining return forecasts](examples/black_litterman.md) | A Black–Litterman model in PyPortfolioOpt. | `black_litterman_moments` returns uncertainty about the **mean**. Subtract the original asset covariance from PyPortfolioOpt’s posterior return covariance before comparing. Match the prior and the uncertainty of the views. |
| [Risk budgets](examples/risk_budgeting.md) | [skfolio](https://skfolio.org/generated/skfolio.optimization.RiskBudgeting.html) or [riskparityportfolio](https://github.com/mirca/riskparityportfolio). | Inverse volatility is a useful equal-risk reference with diagonal covariance. When a cap binds, the two solvers can target different objectives. Compare realized contributions. The toolbox also supports linear constraints, Gaussian VaR and expected shortfall budgets, and return or volatility targets. |
| Maximum diversification | SciPy `minimize` for a custom nonlinear objective. | `mdp_portfolio` uses SLSQP to maximize the ratio of weighted asset volatilities to portfolio volatility. |
| [Tracking error and limits](examples/constraints.md) | CVXPY for a custom objective or SciPy `linprog` for a linear one. | `te_portfolio` measures risk relative to benchmark weights. `maximum_ci_reduction` uses HiGHS and checks feasibility. Explicit equalities replace its default budget row. A negative reduction means the constraints force higher intensity than the benchmark. |

### One solve or a whole frontier?

- **One quadratic program.** `solve_qp` builds a CVXPY model with optional
  ridge, Lasso and turnover terms. For a box constraint, `qp_bc_ccd` lets
  you follow coordinate descent. For one equality, `qp_hyperplane` shows
  the role of the multiplier.
- **Repeated solves.** [`ReusableQP`](api/optim.md) reuses the compiled
  problem when only the linear objective, right-hand sides or existing
  finite bounds change. Rebuild when the covariance or constraint matrix
  changes. Reusing the model and warm-starting the solver are separate choices.
- **Absolute deviations.** `solve_l1_linear_program` introduces auxiliary
  variables and calls HiGHS. `minimize_l1_objective` gives a direct SLSQP
  comparison. Check feasibility before comparing the two objectives.
- **Projection onto several constraints.** [Dykstra’s algorithm](examples/projections.md)
  checks feasibility, stationarity of the corrections and a scaled primal–dual
  gap. `projection_box_l2` reports success with `1`. `proximal_linear_constraints`
  and `proximal_turnover` use `0`. Discard a result with `-1`. The constraints
  may still be feasible.

In the [portfolio comparison](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/portfolio_optimization.ipynb),
look at the objective and the binding constraints alongside the weights.
The [solver benchmark](release_preparation.md#checks) varied ten linear
objectives for each of 10, 50 and 100 assets, holding covariance, budget,
intensity cap and bounds fixed. Reusing CVXPY was 2.3–4.4 times as fast
as rebuilding. OSQP through `qpsolvers` was 1.9–6.3 times as fast on
those batches. These figures say little about a single solve.

### How far are the weights from the benchmark?

For weights `w` and benchmark `b`, `active_share` computes half the sum
of **absolute** deviations. The corresponding penalty in the
[bond quadratic form](api/bond.md#sector-risk) uses half the sum of
**squared** deviations, alongside carry, sector modified duration and
duration times spread. `solve_mixed_norm_te_portfolio` uses L1 terms for
weights and sector exposures. Each objective prices a large deviation
differently.

A feasible allocation can fall short of the maximum. In the
[four-asset example](api/stats.md#how-much-active-share-can-the-weights-reach),
`active_share_greedy` reaches 60%. Under the same bounds,
`active_share_upper_bound` uses [SciPy `milp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html)
to find and verify a portfolio with 65% active share.

<a id="econometrics-econometrics"></a>
<a id="moments-and-rolling-windows"></a>

## Time series

### What was known on each date?

Start with pandas `rolling` and `ewm`. Before comparing two series,
pick one date and list the observations that entered each calculation.

| Task | When to use the toolbox | Comparison |
|---|---|---|
| [Rolling volatility](examples/basics_rolling.md) | The adapter centers and rescales data for stability and uses pandas sample standard deviations. | Match the inclusive `n_lags + 1` window, missing-data threshold and return dates. An infinite observation makes the estimate undefined. |
| [Rolling correlation](library_interoperability.md#rolling-statistics-match-windows-and-missing-pairs) | The toolbox centers paired observations. With `method=2` it constructs returns within the window from valid pairs. | Computing returns first can select different rows. Try adding a large constant to both level series to test numerical stability. |
| [Exponential smoothing](library_interoperability.md#ewma-distinguish-historical-initialization-from-a-causal-estimate) | `compute_ewma` uses raw second moments and `alpha = lambda * dt`. | The default initial variance uses the full history. For a backtest, supply `initial_volatility` known before the first return. Match it before comparing momentum or volatility targets. |
| Covariance | `weekly_cov` and `asynchronous_cov` specify how to sample prices observed on different dates. | Compare with pandas after matching observation dates and the treatment of missing quotations. |

### Forecasts, latent states and spectra

Use [statsmodels VAR](library_interoperability.md#ordinary-var-use-statsmodels-directly)
for ordinary forecasts, lag selection, impulse responses and variance
decomposition. For [restricted VARX](examples/time_series.md), supply any
intercept explicitly and apply restrictions to the stacked coefficients.
`varx_estimate_cml` fits the concentrated likelihood.

Suppose February is missing between January and March. With `missing="drop"`,
January can become March’s first lag. With `missing="preserve"` and a
February row containing NaNs, a one-lag equation that needs February’s
response loses the March observation. This choice changes the sample even
when both least-squares solvers are exact.

| Task | Standard starting point | When QuantToolBox helps |
|---|---|---|
| Unit roots | statsmodels `adfuller` or [arch](https://github.com/bashtage/arch) for other tests. | `adf_test` calls `adfuller` for each fixed lag with no constant, a constant, and a constant plus trend. Automatic lag selection is off. |
| Kalman filtering | statsmodels `MLEModel` for parameter fitting, smoothing or diffuse initialization. | `kalman_filter` predicts before updating. For singular innovations it evaluates likelihood on the support and rejects observations outside it. Compare each step in the [filtering lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/time_series_models.ipynb). |
| [Whittle estimation](examples/whittle.md) | SciPy `signal.periodogram` for the spectrum. | The toolbox fits a parametric spectrum with SciPy BFGS. Its raw periodogram uses all FFT bins, no detrending and optional division by `2π`. Check [convergence](api/econometrics.md#whittle-convergence) and compare with a time-domain likelihood where available. |
| [Impulse responses](examples/impulse_response.md) and [time steps](examples/time_steps.md) | SciPy integration or matrix exponentials for a specified dynamical system. | Keep the response to a pulse and its integrated effect separate. Match permanent pools, initial state and step length. DICE simulations take supplied output and abatement paths. |

<a id="bond-sustainable-finance-bond-sustainable_finance"></a>

## Financial tools

### Prices and cash flows

For equally spaced payments, use NumPy Financial for net present value
and a conventional [internal rate of return](https://numpy.org/numpy-financial/latest/_api_stubs/numpy_financial.irr.html).
Place the initial investment at time zero. With several changes of sign,
[the same project can have two IRRs](examples/appraisal.md).
`project_appraisal` finds candidate rates using NumPy polynomial roots.
Inspect `irr_candidates` and `irr_status`, which distinguishes a unique
rate, multiple rates, no admissible rate and an indeterminate answer.

For [bonds with explicit cash flows and a flat yield](examples/bond.md),
`bond_price`, `bond_ytm`, `coupon_yield`, `bond_duration` and `bond_convexity`
use the supplied schedule. Choose [QuantLib](https://github.com/lballabio/QuantLib-SWIG)
when day counts, settlement, calendar rules or embedded options drive the
price. To compare yields, first reproduce the same discounted payments.

<a id="credit-models-credit"></a>

### Credit and default counts

| Question | Standard starting point | What the toolbox adds |
|---|---|---|
| How many borrowers default? | SciPy `binom` for independent borrowers with a common probability or [`poisson_binom`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson_binom.html) for unequal probabilities. | [`finite_default_pmf`](examples/credit_counts.md) integrates conditional binomials over a common factor. A finite count and the limiting Vasicek default rate have different distributions. Check the [factor direction](api/credit.md#factor-sign) before comparing transitions. |
| When does a rating change? | `scipy.linalg.expm` for a generator and horizon. | `transition_curves` and `group_migration` organize transitions. `expected_hitting_time` gives infinity unless the target is reached almost surely. `estimate_markov_generator` repairs invalid generator entries. |
| Is the hazard known? | [lifelines](https://github.com/CamDavidsonPilon/lifelines) or scikit-survival to estimate models from event and censoring data. | [Reduced-form calculations](api/credit.md) take a generator or piecewise-constant hazard as input. They evaluate survival and density, and invert or simulate the supplied hazard schedule. |
| What triggers default? | A standard option pricer for a vanilla claim. | `black_scholes` takes cost of carry explicitly. The structural models specify assets, liabilities and a default rule, including Merton, extended Merton, Black–Cox, jump, climate-transition and Reinders variants. |

<a id="dates-dates"></a>
<a id="backtest-backtest"></a>

### Trading dates and execution

Use pandas for [spreadsheet dates](api/dates.md#date-formats), after
checking the workbook origin. The toolbox supports Excel serials from
1 March 1900. For [exchange sessions](examples/sessions.md), supply
an explicit list or use `pandas_market_calendars` through the `calendars`
extra. Without a calendar, `generate_trading_dates` includes all days by
default and month-end selection rolls back to a weekday. A session still
needs an eligible observation.

Pandas suffices for returns on a fixed series. Consider
[vectorbt](https://github.com/polakowo/vectorbt) or backtrader for a
broader trading simulation. In [`generate_backtest`](examples/trading_costs.md)
the initial allocation is free. Closing trades earn the next return.
Fees come from the portfolio and target weights apply after fees.
A missing quote on a holding prevents valuation and trading while shares
carry forward. Compare trades, holdings and cash before comparing performance.

### Sustainable finance and ecology

The [sustainable finance API](api/sustainable_finance.md) supplies the
following calculations. The [HSF course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/INDEX.md)
develops their economic interpretation.

- **Flows and footprints.** Compare [closed-form carbon budgets](examples/accumulation.md)
  with SciPy quadrature on the same continuous path. For [input–output models](examples/climate_accounting.md),
  use a linear solve and match sector orientation, intensity tiers and tax pass-through.
- **Portfolios and welfare.** Compare ESG tilts and the Pedersen frontier with
  the same objective in CVXPY. Check Cobb–Douglas demand against a constrained
  utility maximum. The welfare result’s `*_numerical` fields also use closed
  forms. Blended finance and `weitzman_example` specify their own scenarios.
- **Climate and ecology.** Match the parameters and starting year of the
  configurable DICE-2013R calibration or the fixed climate model. Check ice–albedo dynamics against the same
  time grid. Compare species-area, endemics-area, abundance, Hurlbert rarefaction
  and Chao2 calculations with [scikit-bio](https://github.com/scikit-bio/scikit-bio)
  or R’s `vegan` where the sampling assumptions agree. For grid resolution,
  match latitude and Earth radius.

<a id="maths-maths"></a>

## Numerical methods

<a id="spline-spline"></a>

### Interpolation, roots and derivatives

For [natural cubic interpolation](examples/interpolation.md), start with
SciPy `CubicSpline` with `bc_type="natural"`. The [spline adapter](api/spline.md)
uses this at `p=1`. For `0 < p < 1` and at least five knots it calls
`make_smoothing_spline` with mean-one weights and `lam=(1-p)/p`.
A residual allowance `s` in another interface has different units.
Two knots or `p=0` give a line. Three or four knots use a small explicit
smoothing system. Keep the toolbox coefficient layout, linear tails and
inversion when those matter. For cumulative area the toolbox uses a continuous
[`PPoly.antiderivative`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PPoly.antiderivative.html).
For a short interval it integrates the polynomial directly. See the
[spline comparison](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/numerical_methods.ipynb).

<a id="optimization-optim"></a>

For a **scalar root**, use SciPy `brentq` or `bisect`. For a **batch of
independent roots** of a monotone function, use
[`elementwise.find_root`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.elementwise.find_root.html)
and mask failures with `np.where(result.success, result.x, np.nan)`.
The toolbox `bisection` returns NaN for failed elements. `bisection2`
also carries state through evaluations and evaluates successful states
at the final roots. Ignore the state of failed entries.

At absolute bracket tolerance `1e-10`, the comparison covered broadcasting,
endpoint roots, invalid and reversed brackets, nonfinite endpoint and
interior values, an isolated gap and iteration exhaustion. A solver may
step over an isolated gap. A sign change across a discontinuity cannot
guarantee a root. SciPy showed no speedup for 1, 100 or 10,000 cheap
quadratic roots in that comparison. For expensive functions, count
evaluations on the actual problem.

For [derivatives](examples/building_blocks.md), try
[`scipy.differentiate`](https://docs.scipy.org/doc/scipy/reference/differentiate.html)
or [numdifftools](https://github.com/pbrod/numdifftools) for adaptive steps.
The toolbox gradient, Jacobian and Hessian illustrate fixed steps scaled by
coordinate magnitude. The econometrics routines also have fixed absolute
steps. Check both the derivative error and how it affects standard errors.

<a id="linear-algebra-linalg"></a>

### Matrices, simulation and plots

Use NumPy for solves, Cholesky factors and cumulative sums in geometric
Brownian motion. SciPy solves the Riccati and Lyapunov equations. Check
the sign and transpose conventions. For [special matrices](api/linalg.md),
the toolbox calls statsmodels `tsa.tsatools` for commutation, duplication
and elimination. Pair the latter two with `vech` and `xpnd` using
`method=2` for column order. Both default to row order. The toolbox
reshape helpers also support recycling entries.

For linear constraints, SciPy `null_space` gives a basis for free directions.
`reduce_to_full_row_rank` retains the first independent rows and their indices.
Check that the original equalities are consistent before dropping any rows.

For a single plot, use Matplotlib’s `savefig`. To export the same figure
in several formats and resolutions, use [`save_graphic`](api/viz.md).

### Distributions

| Calculation | Standard library | Toolbox convention or extension |
|---|---|---|
| Common laws and moments | SciPy `norm`, `t`, `chi2`, `f`, `beta` and `skewnorm`. | For skew-normal map `eta, xi, omega` to `a, loc, scale`. Column skewness and kurtosis omit NaNs without bias correction. Pearson kurtosis uses `fisher=False`. |
| [Positive variables](library_interoperability.md#positive-distributions-keep-parameter-conventions) | SciPy `lognorm(s=sigma, scale=exp(mu))` and `invgauss(mu/lam, scale=lam)`. | The toolbox evaluates lognormal probabilities in log coordinates and uses SciPy for the inverse Gaussian. Distinguish the mean from the shape parameter. |
| Uniform averages and order statistics | SciPy `irwinhall(n, scale=1/n)` and `binom.sf(i-1, n, F_x)`. | The Bates and order-statistic CDFs already use these calls. `order_statistic_ppf` uses a supplied sample grid. |
| Independent Bernoulli sums | SciPy `poisson_binom`, available at the supported SciPy 1.15 minimum. | `poisson_binomial_pmf` returns counts and probabilities. For `[0.2, 0.5, 0.8]` the probabilities of 0 through 3 successes are `[0.08, 0.42, 0.42, 0.08]`. Compare enumeration, recursion and the discrete Fourier transform on this small case. |
| Multivariate probabilities | SciPy multivariate normal and t for general covariance matrices. | `bvn_cdf` and `bvt_cdf` take two thresholds and a correlation. Allow for numerical integration variability. `bvn_pdf` broadcasts the closed form. |
| Asymmetry and ratios | SciPy `jf_skew_t` implements the Jones–Faddy family. | The toolbox uses the Azzalini skew-t, with its own CDF and quantiles. `normal_ratio_cdf` and `normal_ratio_pdf` implement Hinkley’s ratio of independent normals. |
| Quadratic forms | SciPy `ncx2` for a scaled noncentral chi-square. | `gqf1_*` uses a truncated series for positive weights. `gqf2_*` uses a moment-matched approximation. Check tail accuracy for Delta–Gamma risk. |
| Entropy | SciPy `entropy` for a normalized marginal. | `shannon_entropy` uses `xlogy` and returns marginal and joint entropies and mutual information. The Markov version follows their evolution across horizons. |

<a id="copula-copula"></a>

### Copulas and dependence

Start with statsmodels for a fixed Clayton, Frank, Gumbel, Gaussian or
Student t model. Compare [joint extremes](examples/copulas.md) at the same
Kendall’s tau. These [toolbox functions](api/copula.md) cover additional
cases and show how the samplers work.

- **Varying parameters.** Clayton, Frank and Gumbel accept a parameter
  per observation.
- **Sampling.** For Gaussian and Student t draws, statsmodels offers
  `rvs`. The explicit toolbox samplers show the Cholesky step.
- **Probabilities.** `student_copula_cdf` uses SciPy multivariate t
  integration. `StudentTCopula.cdf` raised `NotImplementedError` in the
  statsmodels 0.14.5 and 0.15.0 installations checked here. Density and
  sampling are separate operations.
- **Other families and bounds.** Compare the family, dimension and available
  operations with [pyvinecopulib](https://github.com/vinecopulib/pyvinecopulib)
  or [Copulas](https://github.com/sdv-dev/Copulas). The toolbox includes
  AMH, Gumbel–Barnett, Galambos, Hüsler–Reiss, Plackett, FGM, cubic,
  logistic-Gumbel, Marshall–Olkin, Sloane and nested Gumbel. Some offer
  only a CDF. Independence uses a product. The Fréchet lower bound is
  a copula only in two dimensions.
- **Custom dependence.** `spearman_rho_numeric` integrates a supplied
  bivariate CDF. `simulate_from_conditional_cdf` inverts a conditional CDF
  for uniform draws generated from a seed. Compare the simulation with the
  [probability models lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/probability_models.ipynb).
- **Empirical quantiles.** The toolbox calls `np.interp` on an `i/n`
  grid. With eight reference values, the largest value receives one eighth
  of the probability. NumPy’s default quantile places the last knot at 1.
- **Special functions.** Both Frank rank correlations vanish at independence.
  Near zero the toolbox evaluates series expansions. For the integral
  from `x` to 1 of `log(t)/(1-t)`, `dilog_function` reverses the limits
  of [`scipy.special.spence`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.spence.html)
  by taking its negative.

<a id="correctness-fixes"></a>

**Using version 0.4.0?** The source checkout includes corrections to the
active-share maximum, spline integration, EM membership probabilities,
Frank independence, empirical quantiles at one and the dilogarithm at one.
Use the [companion setup](https://github.com/lcrmorin/HSF-Notebooks/blob/main/README.md#setup)
to run the lessons with those corrections.

<a id="upstream-follow-up-2026-12-20"></a>

## Implementation candidates

For a library substitution, compare the same inputs, objective,
outputs and failure cases on the [supported dependency versions](release_preparation.md#local-setup).
Adopt it when it improves accuracy, reduces maintenance or measurably
lowers cost. The following comparisons are proposals.

### Smaller changes using existing dependencies

<a id="teaching-comparisons-to-add"></a>

| Candidate | Implementation and evidence to collect |
|---|---|
| Quantile regression | Build sparse identity blocks with `scipy.sparse` for HiGHS. Measure peak memory and compare weighted loss, residual slacks and feasibility on tied and full-rank designs. |
| Linear systems | Replace explicit inverses in `qp_hyperplane`, conditional normal regression, Black–Litterman and the ESG portfolio functions with solves for multiple right-hand sides. Check multipliers, posterior covariance, weights and singular inputs. |
| Ranks | Use `scipy.stats.rankdata(data, axis=0)` in `dependogram`. Keep average ties, missing-value handling and the `n+1` divisor. |
| Equality constraints | Compare incremental rank tests with pivoted QR in SciPy. Verify consistency using the right-hand side and preserve the selected row indices when order matters. |
| Principal components | Add an explicit choice between observations and a correlation matrix. Retain the current automatic behavior for existing calls. Test square data, scaling, repeated eigenvalues and principal subspaces. |
| Coefficient budgets | Compare the Lasso search and ridge grid with explicit L1 and L2 constraints in CVXPY. Report achieved norms and feasibility when a strict limit matters. |
| Mixed-norm portfolios | Share the transformed-L1 program where the sector constraints allow it. Retain feasibility diagnostics and measure the cost of the second SLSQP solve before making it optional. |
| Derivatives | Compare `scipy.differentiate` with both finite-difference implementations on a likelihood and a Whittle fit. Include callback shapes, function evaluations, gradients and standard errors. |

### Three decisions before switching estimators

1. **Kernel regression.** Limit the first comparison to local constant and
   linear means with the same bandwidth. For `x=[0,1,2,3]`, `y=[1,3,2,6]`
   and `h=1`, predictions at `[0,1.5,3]` agreed within `1e-15`. With all
   predictors equal to 1, the toolbox raises `LinAlgError` for a local
   line. `KernelReg` returns 3 at 1 and 1.5 at 2 despite the unidentified
   slope. Decide how to handle singular designs before delegating these fits.
2. **Robust regression.** Compare `RLM` and the toolbox under a change of
   response units. Match the Huber cutoff, scale, coefficients and HC1
   covariance. Preserve the cases where inference is unavailable.
3. **Kalman filtering.** Match `MLEModel` initialization and the first
   prediction. Compare innovations, filtered states and log likelihood
   at every date, including singular observations on and off the support.

### Specialist extensions and upstream contributions

Several of these methods already exist in QuantToolBox. For a contribution
to another library, first identify a user who needs the feature and a case
that the receiving library cannot handle.

| Area | Next implementation or comparison |
|---|---|
| Copulas | Test a numerical Student t CDF against SciPy with controlled integration error. Evaluate additional families, per-row parameters, conditional inversion and Spearman integration separately. Derive and verify the [nested Gumbel density](matlab_bugs_found.md#gumbel) against the CDF and margins before exposing it. |
| Distributions | Check equal-weight quadratic forms against `ncx2` and unequal-weight tails against an independent reference. Validate the Azzalini skew-t and normal ratio separately, including symmetric and Cauchy limits. |
| Whittle estimation | Compare weighted and restricted fits with an autoregressive benchmark. Check gradients, frequency scaling and confidence interval coverage. |
| Restricted estimators | Test affine GLS, GMM, likelihood and VARX one model at a time. Compare free and full parameter estimates, covariance and rank failures before sharing an interface. |
| Risk budgets | Identify a concrete constraint or risk measure that the candidate library cannot express. Compare objectives and realized risk contributions when limits bind. |
| Bonds and credit | Match schedules, compounding, yield and duration with QuantLib. For generator repair and survival, verify row sums, absorbing states and default probabilities over several horizons. |
| Market data and execution | Compare exchange-session rollback, asynchronous covariance, active share and fee accounting on the same small portfolio with a missing quote and a holiday. Share a helper only where the conventions agree. |

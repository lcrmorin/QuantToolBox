# Python library alternatives: what to keep, what to switch

**Current replacement tracker — 2026-12-22.** Status below describes the unreleased `main` branch. Install the
[source version](index.md#installation) for these additions; PyPI 0.3.0
does not include them. “Compared” is not “implemented”; named teaching
algorithms retain their documented algorithm and iterate history. Validation for
the preceding statistics batch is recorded in the [standard-statistics audit](https://github.com/lcrmorin/QuantToolBox/blob/main/reports/standard-statistics-2026-12-21/summary.md).
The previous [integration audit](https://github.com/lcrmorin/QuantToolBox/blob/main/reports/integration-2026-12-21/summary.md) remains available.
The preceding implementation and comparison evidence remains under
`reports/replacements-2026-12-20/` and `reports/followup-2026-12-20/`.

## Current implementation status

| Area | State | Current behavior and boundary |
|---|---|---|
| Distribution wrappers | Existing delegation | SciPy handles normal/t/chi-square/F/MVN, beta, skew-normal, Poisson-binomial and order-statistic CDF calculations. Bates uses scaled SciPy Irwin–Hall; inverse Gaussian uses `invgauss`. Lognormal uses normal CDF/log-density kernels in log coordinates. Bivariate normal PDF retains its broadcast closed form. |
| Dependency compatibility | Updated on main | Floors: NumPy 1.26, SciPy 1.15, pandas 2.2.2, statsmodels 0.14.5, CVXPY 1.6; optional sklearn 1.4.2. `qpsolvers` is a benchmark extra, not a runtime dependency. Library-backed Lasso/SVM require the optional `sklearn` extra. |
| Lasso | Implemented on main | `lasso_fit` uses sklearn with `alpha=lambda_/n`; no implicit intercept or standardization. The sklearn path solves distinct positive penalties together and restores caller order/duplicates; zero penalties use least squares. The default stays `"ccd"` for compatibility. |
| Teaching regression | Retained | `lasso_ccd`, `lasso_admm`, `elastic_net_ccd`, and the L1-budget solver retain their own algorithms. The regularization pre-course lesson demonstrates iteration histories, compares the general fit and includes a library-based worked example. General ElasticNet fitting has a separate library adapter; norm-budget interfaces remain local. |
| Linear soft-hinge SVM | Implemented on main | `svm_classification` uses sklearn SVC. Explicit primal/dual APIs remain for hard margins, squared hinge, regression and teaching. The classification pre-course lesson explains margins, slacks and dual support; no SVR replacement is claimed. |
| Repeated QP | Implemented on main | `ReusableQP` reuses fixed structure. Mean-variance and tracking-error frontiers and target searches use it internally; one-shot calls remain available. A structure change needs a new object. |
| Special matrices | Delegated on main | Commutation, duplication and elimination use statsmodels. Column-wise `vech(..., method=2)` is explicit; default row-wise `vech`/`xpnd` and the other matrix helpers remain local. |
| Ordinary VAR | Compared; retained | Direct statsmodels recipes now cover orders 0/1/2/4, deterministic terms, missing-row alignment and covariance conventions. The custom VARX result and restrictions remain local; no second backend is introduced. |
| OLS / weighted-restricted OLS | Compared; retained | Stable NumPy least-squares fitting remains; statsmodels is an independent inference comparison. Missing data, weights, affine restrictions and rank-deficient diagnostics are retained. |
| Spline package | Compared; retained | The package preserves its spline coefficient object, p/weight normalization, linear extrapolation, derivatives, integration and inversion. No blanket CubicSpline replacement. |
| Notebook splines | Updated on main | The two heuristic `UnivariateSpline` helpers use csaps p semantics. Existing csaps lessons, natural interpolation in 11de and package inverse splines in 13ef keep their distinct purposes. |
| Small notebook helpers | Delegated on main | Ordinary coefficient fits use `lstsq`; 05e dose-response curves and 11abc row-wise `xpnd` call the package. Applied lessons also use SciPy normal distributions (12ij), Bates densities (16a), the Poisson-binomial PMF and stable lognormal density (16d), and the package L1 portfolio solver (16f). Independent technique explanations remain in the pre-course. The local appraisal lesson now rejects ambiguous multiple IRRs; the explicit DICE course engine is listed below. |
| EEIO accounting | Implemented on main; unreleased | Shared footprints, intensity tiers and tax-incidence calculations serve the three input-output lessons. Scalar/vector/scenario pass-through shapes are explicit. Workbook-specific loading remains in the course. |
| Constrained transformed-L1 LP | Implemented on main; unreleased | `solve_l1_linear_program` uses SciPy HiGHS for the exact epigraph formulation, with arbitrary linear constraints and bounds. It complements the SLSQP comparison and serves the net-zero lesson. |
| DICE course calibration | Implemented on main; unreleased | `sustainable_finance.dice` names the configurable course calibration and consistent time scaling. Historical `climate.py` calls keep their existing behavior. DICE remains in the main course. |
| Course presentation | Simplified on main | Drawing helpers and long input tables stay in course files. Optional references preserve the detailed teaching material. Existing welfare and grid-resolution APIs are reused. |
| Vector roots | Compared; retained | Failure masks, NaN results and stateful callbacks differ from SciPy elementwise roots. The measured cheap-root workload gave no reason to switch. |
| Exchange calendars | Existing optional delegation | Named calendars use pandas-market-calendars; date snapping/default behavior remains local. Explicit sessions need no calendar extra. |
| Quantile regression / ADF / Riccati / Lyapunov | Existing delegation | SciPy HiGHS, statsmodels `adfuller`, and SciPy linear algebra already provide the numerical engines. Their surrounding toolbox result conventions remain. |
| Rolling volatility | Delegated on main | pandas supplies sample standard deviation; the adapter preserves inclusive windows, missingness thresholds, infinity handling and price-return alignment. Columns are shifted and extreme scales normalized for numerical stability. |
| Sample skewness / kurtosis | Delegated on main | SciPy supplies biased standardized moments after centering, with per-column NaN omission and raw Pearson kurtosis. |
| Rolling correlation / EWMA | Compared; retained | Direct pandas correlation failed a large-offset invariance check; centered local calculations and within-window returns remain. Legacy EWMA uses full-history initial variance and raw second moments; a causal recipe is shown separately. |
| Ridge | Integrated stable solver | A shared SVD supports fixed-penalty and norm-budget fits, including rank-deficient designs; effective-df outputs remain local. |
| ElasticNet | Integrated library fit | `elastic_net_fit` delegates routine fitting with explicit penalty/mixing conventions; named CCD remains for teaching. |
| Robust / kernel / mixtures / Kalman | Survey only | Standard alternatives exist; loss, weighting, filtering and result contracts require separate comparisons. |
| Copulas / Whittle / portfolio / credit / sustainable finance | Retained | Reuse of numerical primitives is not a wholesale model replacement. Upstream candidates, research studies and NumPy Financial proposals remain separate workstreams. |

See [Library interoperability](library_interoperability.md) for executable recipes
and exact input/output conventions. Backend substitutions are judged on those
contracts; a library name alone does not establish equivalence.

## Reading the earlier alternatives survey

The module tables below record directions for evaluation. Their **Verdict** is a
proposal, not an implementation status or a measured performance guarantee.
Use the table above for what actually changed. Claims about missing features in
other libraries must be checked against a specific version before an upstream
proposal. Earlier numerical evidence and unfinished comparisons are preserved.


The survey compares each module with an established Python library and records
whether to retain it, delegate it, or use both for distinct purposes. The last
column identifies possible upstream work where a specific capability is missing.

The verdicts describe evaluation directions:

- **COMPARE**: check interfaces, accuracy and workload behavior.
- **KEEP**: retain a specific model, convention or capability.
- **SWITCH**: consider delegation after those checks; implementation is recorded
  in the current-status table above.
- **HYBRID**: use the library for standard cases and retain specialized behavior.

Upstream proposals mainly concern **KEEP** and **HYBRID** cases. A different
calling convention alone does not establish a missing library capability.

---

## Dates (`dates/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `convert.py` | `pandas` (already the base) | **KEEP** | The Excel serial-date wrapper preserves the toolbox conversion convention. | A small utility; an upstream proposal would need a broader pandas use case. |
| `rebalancing.py` | [`pandas_market_calendars`](https://github.com/rsheftel/pandas_market_calendars) | **HYBRID implemented** | Optional exchange calendars and explicit sessions filter dates while preserving default date selection. | Keep nearest-available-date selection locally unless an upstream consumer needs it. Compatibility checks are in the follow-up report. |

---

## Stats (`stats/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `distributions.py` — simple wrappers (normal/t/chi2/F/MVN) | `scipy.stats` (already the backend) | **KEEP** | Thin SciPy wrappers preserve existing calling conventions. | No additional SciPy capability is proposed. |
| `distributions.py` — GQF1/GQF2 | *(none)* | **KEEP** | Generalized quadratic-form distributions support Delta–Gamma VaR. The survey found no matching implementation. | No suitable host library was identified. Discuss scope and demand before a distribution proposal or separate package. |
| `distributions.py` — beta/lognormal/inverse-Gaussian wrappers | `scipy.stats.{beta,lognorm,invgauss}` (already the backend, or algebraically equivalent under reparameterization) | **KEEP** (as call-site convenience) | The recorded comparisons agree with SciPy under the corresponding shape and scale conventions. Wrappers handle that reparameterization for callers. | No additional distribution capability is proposed. |
| `distributions.py` — `bates_cdf`/`bates_pdf` | `scipy.stats.irwinhall(n, scale=1/n)` | **SWITCH implemented** | A mean of uniform variables is a scaled Irwin–Hall distribution, available in the supported SciPy 1.15 minimum. Support, shape and moment checks cover the adapter. | Closed as a missing-feature proposal: SciPy already supplies the distribution. |
| `distributions.py` — `poisson_binomial_pmf` | `scipy.stats.poisson_binom` (available since SciPy 1.15) | **SWITCH** | The recorded comparisons agree with the FFT and direct-recursion implementations. SciPy supplies the calculation. | SciPy already provides this distribution. |
| `distributions.py` — `order_statistic_cdf`/`order_statistic_ppf` | `scipy.stats.binom.sf` (for the CDF formula) | **HYBRID** | The CDF uses `scipy.stats.binom.sf(i-1, n, F_x)`, avoiding explicit binomial coefficients. The quantile helper retains its search over a supplied sample grid. | The CDF already exists in SciPy; the grid-search quantile convention is too specific for a general proposal. |
| `distributions.py` — `normal_ratio_cdf`/`normal_ratio_pdf` (Hinkley's ratio distribution) | *(none)* | **KEEP** | The survey found no matching SciPy distribution for the ratio of two independent normal variables. | No suitable host was identified for this risk-model diagnostic. |
| `distributions.py` — skew-normal (`skew_normal_{cdf,ppf,pdf,moments,rvs}`) | `scipy.stats.skewnorm` (already the backend) | **SWITCH** | The recorded PDF, CDF and `moments="mvsk"` comparisons agree after mapping `eta`, `xi`, and `omega` to `a`, `loc`, and `scale`. SciPy replaces the separate integration and quantile routines. | SciPy already provides the distribution. |
| `distributions.py` — skew-t (`skew_t_{cdf,ppf,pdf,moments,rvs}`) | `scipy.stats.jf_skew_t` (Jones & Faddy's skew-t — checked and confirmed **not** the same family) | **KEEP** | Azzalini’s skew-t differs from the two-shape-parameter Jones–Faddy family checked in SciPy. Its CDF uses `bvt_cdf`. The recorded QMC noise was about 1e-4; changing the quantile tolerance from 1e-8 to 1e-4 avoided unnecessary iterations, with an approximately fourfold speedup in that comparison. See the function docstring. | A possible SciPy feature request. Distinguish the distribution family and naming from `jf_skew_t` before proposing an API. |
| `multivariate.py` — `bvn_cdf`/`bvn_pdf`/`bvt_cdf` | `scipy.stats.multivariate_normal`/`multivariate_t` (already the backend) | **KEEP** (as a call-site convenience) | CDF wrappers preserve the bivariate `(x, y, rho[, nu])` signature. `bvn_pdf` remains a local closed form. | A calling-convention wrapper, not an additional distribution capability. |
| `multivariate.py` — the 8 low-level `genz/` quasi-Monte-Carlo integrators (`qsimvn`, `qsimvt`, `qsilatmvnv`, `qsimvnauto`, `mvnrcnv`, ...) | `scipy.stats.multivariate_normal.cdf`/`multivariate_t.cdf` | **SWITCH** | SciPy supplies multivariate normal and t probabilities using Genz-family integration methods. The recorded t-CDF comparison showed randomized-QMC variation of about 1e-4. The toolbox does not maintain separate low-level integrators. | SciPy already provides the required probability calculations. |
| `moments.py` — rolling statistics | `pandas.DataFrame.rolling().corr()`/`.std()` | **Partial delegation** | Volatility delegates with compatibility and numerical checks. Correlation stays local after the high-offset counterexample; `method=2` also computes returns within each paired-valid window. | A different window convention alone does not establish a missing upstream feature. |
| `moments.py` — `active_share`, `herfindahl_index`, `asynchronous_cov`, `weekly_cov` | *(none)* | **KEEP** | These portfolio measures had no matching general-purpose alternative in the survey. | `active_share` may fit a performance-analytics package such as `empyrical` or `pyfolio-reloaded`; assess the other measures separately. |
| `regression/ols.py` | `statsmodels.OLS`/`WLS` | **HYBRID** | Stable minimum-norm fitting uses residual degrees of freedom for covariance and marks unavailable inference in rank-deficient fits. Independent statsmodels comparisons cover coefficients, covariance and collinear designs. | Statsmodels offers simple linear restrictions through Gaussian `GLM.fit_constrained`. Document interoperability with `econometrics.ols_estimation` before proposing an estimator. |
| `regression/ridge.py` | `sklearn.linear_model.Ridge`/`RidgeCV` | **HYBRID** | Sklearn supports standard ridge fitting, including large and sparse problems. Retain `ridge_tau_targeted` for its L2-norm budget parameterization. | An L2-budget interface could be discussed with scikit-learn-contrib; it is separate from penalty-based ridge. |
| `regression/lasso.py` | `sklearn.linear_model.Lasso`/`ElasticNet`/`LassoCV` | **SWITCH** (for the penalized-form solvers) | Sklearn supplies compiled coordinate descent through `lasso_fit`. Named CCD and ADMM functions retain their algorithms and iteration histories for teaching. Retain `lasso_tau_constrained` for the L1-budget formulation. | No proposal for the delegated fit. An L1-budget interface could be discussed with scikit-learn-contrib. |
| `regression/kernel.py` | `statsmodels.nonparametric.KernelReg` | **HYBRID** | Statsmodels offers cross-validated bandwidth selection and local-constant or local-linear fits. Retain the local implementation where an existing analysis requires its exact bandwidth convention. | No additional kernel-regression capability was identified for an upstream proposal. |
| `regression/quantile.py` | `statsmodels.regression.quantile_regression.QuantReg`, or `sklearn.linear_model.QuantileRegressor` (newer sklearn) | **SWITCH** | Candidates for general quantile fitting. Compare rank-deficient designs, ties and output conventions before replacing the current HiGHS formulation; retain it when callers need the slack variables `u` and `v`. | The slack-variable output is an implementation convention, not a separate estimator proposal. |
| `regression/robust.py` | `statsmodels.robust.robust_linear_model.RLM` | **HYBRID** | RLM provides several IRLS losses, including Huber, Tukey biweight, Andrew’s wave and Hampel. Use it for general M-estimation; retain the local LAD and quantile M-estimators for their specific losses. `QuantReg(q=0.5)` supplies a separate LAD route. | Discuss any missing LAD or quantile M-estimation interface with statsmodels before proposing a change. |
| `dose_response.py` (log-logistic/log-normal/Weibull/hormetic curves) | *(none)* | **KEEP** | The survey found no matching Python dose-response module. R’s `drc` is the closest comparison. | No Python host was identified; establish demand before a separate package or upstream proposal. |

---

## Econometrics (`econometrics/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `estimation.py` (GMM/ML) | `statsmodels.sandbox.regression.gmm.GMM`, `statsmodels.base.model.GenericLikelihoodModel`, or the [`linearmodels`](https://github.com/bashtage/linearmodels) package (more modern GMM/IV support) | **HYBRID** | Standard GMM and maximum-likelihood frameworks are available. Retain the explicit affine restriction `theta = RR @ gamma + r` until an equivalent interface is established. | Assess the restriction interface together with the regression proposal; a host-library API discussion is needed. |
| `var.py` | `statsmodels.tsa.api.VAR` | **SWITCH** for the unrestricted case | Statsmodels supplies lag selection, impulse responses, forecast-error variance decomposition and forecasting. Retain restricted VARX, whose stacked-coefficient restrictions need a separate comparison. | Arbitrary coefficient restrictions were absent from the surveyed VAR API. Confirm the current interface and discuss requirements before a proposal. |
| `kalman.py` | `statsmodels.tsa.statespace.MLEModel`/`kalman_filter` | **SWITCH** for anything beyond simple filtering | Statsmodels provides smoothing, parameter fitting, diffuse initialization and a compiled state-space implementation. The local filter remains useful for simple filtering and teaching. | The survey identified no additional capability to contribute to the broader framework. |
| `whittle.py` | *(none found)* | **KEEP** | The survey found no matching Whittle estimator in the checked general econometrics packages. | Discuss a statsmodels estimator or `arch` function. The callback, weighting and restriction interfaces need host-library agreement and statistical validation. |
| `tests.py` (ADF) | `statsmodels.tsa.stattools.adfuller` (already used) | **SWITCH** (already done) | ADF already uses statsmodels. For additional unit-root tests, the [`arch`](https://github.com/bashtage/arch) package includes Phillips–Perron, DFGLS, KPSS and Zivot–Andrews. | The ADF implementation is already delegated. |

---

## Optimization (`optim/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `proximal.py`, `projection.py` | [`pyproximal`](https://github.com/PyLops/pyproximal) covers some overlapping norm/constraint proximal operators | **KEEP** | The surveyed alternatives did not cover the same combination of turnover constraints and Dykstra projections onto linear and box constraints. `pyproximal` has overlapping operators for inverse problems. | An upstream proposal needs a concrete operator mapping and consumer. Do not create a separate package without that requirement. |
| `quadprog.py` (`solve_qp`) | Cached `cvxpy.Problem` or direct `osqp` for a fixed problem structure | **HYBRID assessed** | The recorded fixed-matrix comparisons used 10, 50 and 100 assets. Cached CVXPY was 2.3–4.4 times faster and direct OSQP 1.9–6.3 times faster than rebuilding the problem. These measurements apply to those workloads; see the current-status table for the subsequent reusable-QP implementation. | Existing libraries provide the modeling and solving primitives. The reusable toolbox interface remains local engineering unless a specific upstream need is demonstrated. |
| `bisection.py` | `scipy.optimize.brentq`, `bisect`, and [`elementwise.find_root`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.elementwise.find_root.html) | **COMPARE** | SciPy supports broadcast arrays and per-element status. The completed eight-case comparison covers versions, tolerances, failures and stateful callbacks. Retain the local API: an adapter needs explicit success masking and state handling, and these cheap-root batches showed no speed gain. | Broadcasting alone is not a missing feature. Identify a remaining consumer need before an upstream proposal. |

---

## Portfolio (`portfolio/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `mean_variance.py`, `black_litterman.py`, `tracking_error.py` | [`PyPortfolioOpt`](https://github.com/robertmartin8/PyPortfolioOpt) | **HYBRID** | PyPortfolioOpt covers standard mean-variance and Black–Litterman construction, CVaR and discrete allocation. Retain local functions where analyses need the shared QP interface, ridge/lasso penalties or existing parameter conventions. | Compare `mvo_target_portfolio` with `efficient_risk` and `efficient_return` before proposing an addition. Benchmark-relative target matching in `te_target_portfolio` needs a separate capability check. |
| `risk_budgeting.py` | [`skfolio RiskBudgeting`](https://skfolio.org/generated/skfolio.optimization.RiskBudgeting.html), `riskparityportfolio` | **COMPARE** | The reviewed skfolio documentation covers budgets, bounds, linear/custom constraints and several risk measures. Match objectives, risk measures and failure handling before replacing local conventions. | Generic constrained risk parity is already covered. Start with analytic ERC and constrained/infeasible comparisons; this assessment did not establish numerical parity. |

---

## Mixtures (`mixtures/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `gaussian_mixture.py` — `estimate_em_mixture` | `sklearn.mixture.GaussianMixture` | **HYBRID** | Sklearn provides covariance regularization, multiple initializations and convergence diagnostics for mixture fitting. Retain the downstream VaR/ES, risk-contribution, risk-budgeting and mixture-summary calculations. | No proposal for the fitting step. No suitable host was identified for the separate mixture-risk calculations. |
| `jump_diffusion.py` | *(none)* | **KEEP** | The survey found no matching general-purpose implementation of these jump-diffusion risk measures. | No suitable host was identified; keep this candidate deferred. |

---

## SVM (`svm/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `svm.py` | `sklearn.svm.SVC`/`SVR` | **SWITCH** for standalone use | Sklearn provides compiled standalone SVM estimators. The recorded comparison agreed to at least three decimal places. Retain explicit formulations for teaching and for composing margin constraints within a larger QP. The current-status table specifies which classifier is delegated. | No separate SVM estimator proposal. Composing margin constraints inside a larger optimization problem requires a different interface from a standalone fitted estimator. |

---

## Spline (`spline/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `spline.py` | `scipy.interpolate.CubicSpline` (pure interpolation), `scipy.interpolate.UnivariateSpline`/`make_smoothing_spline` (smoothing) | **SWITCH** for general use | The recorded `p=1` interpolation case matched CubicSpline to machine precision. Smoothing parameters are not interchangeable: `p` is an interpolation/smoothing weight, while `s` bounds squared residuals. Retain the package contract where those conventions and its other spline operations are required. | No new general interpolation capability is proposed. A different smoothing convention alone does not establish an upstream need. |

---

## Maths (`maths/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `numerical_diff.py` | [`numdifftools`](https://github.com/pbrod/numdifftools) | **HYBRID** | Adaptive steps and Richardson extrapolation make `numdifftools` a candidate for derivative checks. Retain the magnitude-scaled step convention used by the local likelihood and Whittle estimators until accuracy and dependency tradeoffs are compared. | No general differentiation feature is missing; the fixed-step convention serves the local estimators. |
| `simulation.py` — `compute_ewma` | `pandas.DataFrame.ewm()` | **HYBRID** | Pandas uses `alpha`, `span` or `halflife`; `compute_ewma` uses a rate `lambda_` and timestep `dt`. Compare parameter mapping, initialization and existing consumers before replacing it. | This is a convention mapping, not a new pandas estimator. |
| `simulation.py` — GBM simulators, Riccati/Lyapunov | `scipy.linalg` (already the backend for Riccati/Lyapunov) | **KEEP** | Riccati and Lyapunov calculations already delegate to SciPy. The GBM simulator remains a small Cholesky-and-cumulative-sum utility; QuantLib addresses a broader modeling scope. | No separate upstream proposal for these basic calculations. |

---

## Backtest (`backtest/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `returns.py`, `stats.py`, `reporting.py` | [`vectorbt`](https://github.com/polakowo/vectorbt), `bt`, `backtrader`, `zipline` | **KEEP** | These alternatives are full backtesting frameworks with different data and execution models. Consider Numba-based vectorbt for large workloads, but it is not a direct replacement for the toolbox’s return, holdings and reporting contracts. | No specific framework capability gap was identified. |

---

## Linear algebra (`linalg/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `special_matrices.py` | `statsmodels.tsa.tsatools` | **HYBRID implemented** | Commutation, duplication and elimination use statsmodels. Row-wise packing, recycling reshape helpers and other small utilities retain their conventions. | Reuse the existing constructors; no new upstream feature is needed. |

---

## Bond & sustainable finance (`bond/`, `sustainable_finance/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `bond/pricing.py` — `bond_price`, `bond_ytm`, `coupon_yield` | [`QuantLib-Python`](https://github.com/lballabio/QuantLib-SWIG) | **HYBRID** | QuantLib covers day counts, calendars and callable or amortizing bonds. Keep the lightweight cash-flow pricing and yield functions for explicit schedules with flat discounting; use a fuller model when those conventions matter. | No additional bond-pricing capability is proposed. |
| `bond/pricing.py` — `bond_portfolio_quadratic_form(_vs_benchmark)`, `sustainable_finance/risk.py` | *(none found)* | **KEEP** | The survey found no matching public utility for these sector-level modified-duration and DTS quadratic risk forms, including the optional active-share term. | Document the `(Q, R, c)` construction locally before proposing a broader interface. |
| `sustainable_finance/carbon.py` — cumulative-emissions ("carbon budget") integrals | *(none found)* | **KEEP** | Closed-form budgets integrate linear, compound-decline, piecewise-linear and GDP-adjusted emissions paths. The survey found no matching public utility. | A small contribution may be possible, but the pathway conventions and a suitable host must be agreed first. |
| `sustainable_finance/esg.py` — `esg_beta_star`, `esg_minimum_variance`, `pedersen_portfolio` | *(none found)* | **KEEP** | The survey found no equivalent for Roncalli’s implied-ESG-beta tilt or the Pedersen–Fitzgibbons–Pomorski (2021) frontier construction. | Assess demand for these named models before proposing a package or integration. |
| `sustainable_finance/climate.py` — DICE carbon-cycle/temperature model | [`pydice`](https://github.com/mattwoodruff/pyDICE) and similar community DICE ports | **HYBRID** | Community DICE implementations include the economic optimization loop. This module instead supplies climate state transitions and forward simulation for specified GDP and mitigation paths. | A full DICE optimizer is outside this package’s scope. No specific upstream need was identified for the smaller physical model. |
| `sustainable_finance/ecology.py` — species-area/abundance, Hurlbert's rarefaction | [`scikit-bio`](https://github.com/scikit-bio/scikit-bio), `vegan` (R, no direct Python port) | **HYBRID** | Scikit-bio covers general diversity metrics and some rarefaction. Retain the specific species-area and endemics-area formulas; compare general diversity calculations with scikit-bio first. | A documented interoperability example is more appropriate until a specific missing function is identified. |
| `sustainable_finance/entropy.py` — `shannon_entropy`, `shannon_entropy_markov_chain` | `scipy.stats.entropy` | **HYBRID** | SciPy supplies marginal entropy. The local module also computes joint entropy, mutual information and Markov-chain changes over time. | No proposal for marginal entropy. Keep the book-specific decomposition and time-horizon conventions local. |
| `sustainable_finance/entropy.py` — `estimate_markov_generator` | *(none found)* | **KEEP** | The survey found no public utility for the Israel–Rosenthal–Wei (2001) generator-repair method used for rating transitions. | A focused contribution may fit a credit or Markov-model library, but no host was identified. |

---

## Credit models (`credit/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `credit/structural.py` — `black_scholes` | [`py_vollib`](https://github.com/vollib/py_vollib), `mibian` | **HYBRID** | The alternatives cover Greeks and implied volatility. Retain the single cost-of-carry `b` interface where it simplifies equity, futures or FX calculations, including the jump-model loop. | No additional pricing model is proposed; the distinction is the interface. |
| `credit/structural.py` — `pd_merton_model`, `b0_extended_merton_model`/`e0_extended_merton_model`/`pd_extended_merton_model`, `pd_black_cox_model`, `merton_jump_model`, `merton_jump_climate_model`, `reinders_credit_model` | *(none found)* | **KEEP** | These functions implement named structural models: Merton, Black–Cox, the extended Merton model and climate-transition variants. The survey found no general library exposing this set; the reviewed QuantLib credit functions focus on pricing from hazard curves. | A structural-credit project could be a closer fit than a general derivatives library, but no host was identified. |
| `credit/reduced_form.py` — `survival_markov_generator`, `density_markov_generator`, `hazard_markov_generator` | *(none found)* | **KEEP** | Matrix exponentiation converts a continuous-time generator into survival, density and hazard functions. The surveyed survival libraries did not expose the same generator interface. | A focused credit or Markov-model contribution may be possible; no host was identified. |
| `credit/reduced_form.py` — `survival_exponential`, `cdf_exponential`, `pdf_exponential`, `inv_exponential`, `rnd_exponential` | [`lifelines`](https://github.com/CamDavidsonPilon/lifelines), `scikit-survival` | **HYBRID** | Lifelines and scikit-survival estimate survival models from observed, possibly censored events. The toolbox instead simulates and inverts a specified piecewise-constant hazard curve. Choose according to whether the hazard is supplied or estimated. | The supplied-hazard interface has a different purpose; no upstream proposal is identified. |

---

## Copula (`copula/`)

| Module | Alternative | Verdict | Why | Upstream potential |
|---|---|---|---|---|
| `copula/families.py` — `clayton_cdf`/`pdf`, `frank_cdf`/`pdf`, `gumbel_cdf`/`pdf` | `statsmodels.distributions.copula.api` (`ClaytonCopula`, `FrankCopula`, `GumbelCopula`; already a dependency) | **HYBRID** | The recorded CDF, PDF and Kendall-tau comparisons agreed at float64 precision. The local functions allow a different `theta` for each observation, whereas the surveyed statsmodels classes use an instance parameter. | A vectorized-parameter interface is a possible request; confirm the current API and a consumer before proposing it. |
| `copula/families.py` — `gaussian_copula_cdf`/`pdf` | `statsmodels.distributions.copula.api.GaussianCopula` | **HYBRID**, internally reuses `stats/multivariate.py`'s `bvn_cdf`/`bvn_pdf` (bivariate) and `stats/distributions.py`'s `mvn_cdf` (n-dim) | The recorded bivariate and three-dimensional comparisons agreed with statsmodels. The Gaussian copula reuses the package’s existing normal-distribution helpers. | This reuse reduces internal duplication; it is not an upstream feature gap. |
| `copula/families.py` — `student_copula_cdf`/`pdf` | `statsmodels.distributions.copula.api.StudentTCopula` | **KEEP** (statsmodels gap), reuses `stats/multivariate.py`'s `bvt_cdf` internally | In statsmodels 0.14.6, `StudentTCopula.cdf()` raises `NotImplementedError`. The toolbox evaluates the CDF numerically through SciPy’s multivariate-t functions; its PDF was also checked against statsmodels. | A numerical `StudentTCopula.cdf` is a scoped candidate. Check current upstream development before implementing it. |
| `copula/families.py` — Fréchet-Hoeffding bounds, independence copula | *(none needed — trivial closed forms)* | **KEEP** | The bounds and independence copula use direct minimum, maximum and product formulas. | No additional library capability is needed. |
| `copula/families.py` — AMH, Gumbel-Barnett, Galambos, Husler-Reiss, Plackett, FGM, Cubic, logistic-Gumbel, Marshall-Olkin, Sloane, nested Gumbel | *(none found)* | **KEEP** | The survey did not find this complete set of 13 families in statsmodels, [`copulas`](https://github.com/sdv-dev/Copulas) or [`pyvinecopulib`](https://github.com/vinecopulib/pyvinecopulib). | Assess each family and current coverage separately, then discuss which additions a copula library would accept. |
| `copula/dependence.py` — `spearman_rho_numeric`, `clayton_rho`/`gumbel_rho`, Debye/dilog special functions | *(none found)* | **KEEP** | `spearman_rho_numeric` integrates an arbitrary copula CDF rather than requiring a named family. The survey found no similarly direct general interface. | A small copula-library utility may be possible if its numerical fallback fits the host API. |
| `copula/simulate.py` — `simulate_from_conditional_cdf` | *(none found — general copula libraries expose named-family sampling, not this generic API)* | **KEEP**, built on this package's own `optim/bisection.py` | Given draws `u1` and `v2`, invert `conditional_cdf(u1, u2) = v2` by bisection. The surveyed libraries provided named-family samplers rather than this generic callback interface. | The engine may be reusable, but its `BisectionConfig` and vectorized failure behavior need an agreed host interface. |
| `copula/simulate.py` — `simulate_gaussian_copula`/`simulate_student_copula` | `statsmodels.distributions.copula.api.{GaussianCopula,StudentTCopula}.rvs()` | **HYBRID** | Statsmodels also supplies Cholesky-based Gaussian and Student-t sampling. The local functions retain a consistent NumPy interface using `corr`, `n_samples` and `random_state`. | No additional sampler is proposed; the choice preserves calling-convention consistency. |

---

## Replacement boundaries

General-use Lasso, ElasticNet and linear soft-hinge classification have explicit library
adapters. Functions named for CCD, ADMM, primal or dual algorithms stay available
for dedicated teaching notebooks and their existing callers. The optional sklearn
extra is imported only when a caller selects a library-backed fit.

The special-matrix delegation reduces duplicate constructors without
changing VARX estimation. A second ordinary-VAR adapter would currently add a
parallel result-conversion path while leaving restricted estimation in place;
the expanded comparisons are provided as direct-library recipes instead.
Kalman and robust/kernel estimators remain separate future decisions.

## Current upstream priorities

The follow-up assessment narrows the earlier capability-gap claims.
Special matrices already exist in statsmodels; generic constrained risk budgeting
already exists in skfolio; simple restricted Gaussian regression already has a
statsmodels path. These are compatibility/documentation opportunities first.

The confirmed release-level omission is numerical `StudentTCopula.cdf`
in statsmodels 0.14.6. A weighted/restricted Whittle callback interface remains a
scoped estimator discussion, with statistical validation still required. Each of
the five assessed families has a local proposal scope, acceptance criteria and
primary sources in `reports/followup-2026-12-20/upstream.md`. Check current
upstream development work before opening any issue or PR. GQF and other niche
candidates remain individually deferred rather than becoming new packages by default.

## Upstream follow-up — 2026-12-20

This list covers separate upstream dependencies, not features shipped by
QuantToolBox. The module-by-module survey above is a historical assessment;
its other capability-gap claims need a fresh check before any proposal.
The SciPy elementwise-root correction above was checked against current primary
documentation. Follow the [package work plan](migration_map.md#current-package-work-plan-2026-12-20)
for local fixes and release gates.

Public GitHub metadata checked on this date showed no QuantToolBox pull requests
and no open issues. The four NumPy Financial proposals below are open and
unmerged; only #158 is non-draft. No formal reviews or inline review comments
were returned for them. #158 has a public discussion and an author reply;
the other three returned no discussion comments. This is a dated snapshot,
not an ongoing monitoring task. No reply was posted in this planning pass.

### Existing public proposals and replies

| ID | Priority / state | Evidence / feature gate | Next concrete action | Dependency / acceptance |
|---|---|---|---|---|
| U-158 | P1 / open; follow-up unverified | [NumPy Financial #158](https://github.com/numpy/numpy-financial/pull/158), head `2fb0f61908ed68e9af092aa0e1fef477ce47a9e8`: accepted `rate` roots above -100%. | Check whether the promised `rate(10, 400, -1000, 0)` regression exists at both default and tight tolerances; add it in the upstream workspace if absent before preparing a reply. | [Author reply](https://github.com/numpy/numpy-financial/pull/158#issuecomment-6571809547) promises high-precision comparison; the contributor agreed. This is not maintainer approval. Retain scaled cash-flow residuals and heuristic-bracketing limitations. |
| U-162 | P2 / draft | [#162](https://github.com/numpy/numpy-financial/pull/162), head `bd5658f403a41e01f562126cd5afc976541840f5`: near-zero nonzero-rate `nper` precision. PR describes 138 tests, including 28 added cases. | Reconcile the current branch with the Decimal references and prepare a review-ready scope summary. | Upstream decision; preserve zero-rate, interest-only and invalid-domain behavior. Undefined/infinite-solution policy is a separate issue. |
| U-163 | P2 / draft; API decision pending | [#163](https://github.com/numpy/numpy-financial/pull/163), head `cfd4657459e1504b49b7245b1b6ff0cc9372d06b`: `effective_annual_rate`, `nominal_annual_rate`, `compound_value`; PR describes 150 tests and 3 examples. | Resolve naming/domain conventions before expanding scope; keep each prepared helper and its tests identifiable. | Maintainer API feedback; Decimal, inverse-conversion and recurrence checks. Scheduled compounding has no intervening cash flows and is not complete Excel compatibility. |
| U-164 | P2 / draft; docs gate open | [#164](https://github.com/numpy/numpy-financial/pull/164), head `0e37d646fbdc53a9dd8a29ab538225699918027a`: PMT portfolio/scenario documentation and benchmarks; existing broadcasting behavior. | Build its documentation and retain each prepared loan-count/scenario benchmark; compare scalar equivalence, runtime and memory when benchmark execution is authorized. | Upstream docs environment; PR reports a 3×3 example and `1e-12` scalar/broadcast smoke agreement, but no documentation build. Account for overlap with #160. |

The validation counts in these rows are reported in the PR descriptions, not
new runs here. PR refs do not include one another's features automatically.
Loan/compounding research should pin the needed proposal ref and keep its
experiment artifacts separate from toolbox and upstream package changes.

### Other candidates and reuse decisions

| ID | Priority / state | Next concrete action | Dependency / comparison |
|---|---|---|---|
| U-01 | Complete / on main | Maintain the statsmodels delegation and documented column-wise packing contract. | Independent matrix identities, rectangular/empty shapes and VAR tests; no generic new-feature proposal. |
| U-02 | P2 / compared: retain API | Keep current root behavior; require an explicit success-mask/state adapter before reuse. | Eight functional cases plus stateful checks; SciPy elementwise API raises the dependency floor and showed no speed gain on these cheap-root batches. |
| U-03 | P2 / scoped proposal, not submitted | Use the local weighted/restricted Whittle discussion scope and acceptance checklist. | Independent weighted constant-spectrum optimum; AR/coverage studies remain prerequisites for an upstream estimator. |
| U-04 | P2 / assessed: interoperability first | Compare a concrete consumer objective with existing skfolio/PyPortfolioOpt capabilities before proposing a solver. | Bounds/constraints/risk measures already overlap; no unrun cross-library numerical parity claim. |
| U-05 | P2 / scoped proposal, not submitted | Prioritize the numerical Student-t CDF release-level gap; check current upstream development before a patch. | Direct statsmodels 0.14.6 probe and PDF oracle; other families/dependence/inversion helpers remain separate scopes. |
| U-06 | P3 / ideas only; Bates closed | Retain GQF, Azzalini skew-t and normal-ratio ideas separately; require demand and a library home. Bates delegates to existing SciPy. | Independent distribution identities, tail/quantile accuracy and a current ecosystem check before any proposal. |
| U-07 | P2 / assessed; narrower interfaces open | Start simple affine Gaussian regression with the validated statsmodels interoperability recipe. | Coefficients/covariance/restriction residuals agree; GMM/ML/VARX and norm-budget interfaces still need separate requirements. |
| U-08 | P2 / comparisons complete | Prefer mature standard-model APIs where their contracts fit; retain specialized constraints, state and extrapolation behavior. | Actual OLS/lasso/VAR/SVM/spline comparisons; OLS correctness and lasso/spline prose corrected; no blanket replacement. |
| U-09 | P3 / deferred | Reassess active-share/illiquid-return measures, generator repair/survival helpers and calendar snapping only when a consumer requests them. | Package P-16; reference calculations and a compatible host library. |
| U-10 | P3 / retained locally | Keep carbon-budget/risk-form/ESG-tilt/ecology and niche structural-credit utilities as documented patterns pending a concrete external requirement. | HSF consumer validation; no automatic split into new projects. |
| U-11 | P3 / negative match | Do not pursue standalone upstream work for thin distribution wrappers, basic GBM, generic backtest reporting, duplicate samplers or general causal/competition pipelines. | Reopen only for a demonstrated capability gap; upstream NumPy Financial is a separate scope. |

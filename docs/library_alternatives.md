# Library alternatives

Use established libraries where their contracts match the calculation. This guide
covers the source checkout; released versions can expose fewer APIs. See the
[API reference](api/index.md) and [interoperability recipes](library_interoperability.md)
for current interfaces, conventions and examples.

<a id="completed-technical-comparisons"></a>

## Teaching comparisons

The [nine optional lessons](https://github.com/lcrmorin/HSF-Notebooks/blob/main/COMPARISONS.md)
cover the fourteen comparison areas in grouped parts, each with a basic implementation,
a library comparison and a conclusion.
They use explicitly matched inputs and retain counterexamples where contracts differ.

| Area | Decision |
|---|---|
| Gaussian mixtures | General two-component fit delegates to sklearn; explicit EM and fixed weights remain. |
| Robust regression | Retain fixed-unit losses and covariance; use RLM directly for its scale/inference workflow. |
| Kernel methods | Matched bandwidths agree; use native library workflows while retaining specialized outputs. |
| Support-vector regression | General linear epsilon-SVR delegates to sklearn; least-squares and explicit QPs remain. |
| Vector autoregression | Use statsmodels directly for ordinary VAR; retain restricted VARX. |
| Restricted estimation | Retain the shared restriction contract; provide OLS, GMM and ML interoperability recipes. |
| Kalman filtering | Use statsmodels for full state-space work; retain explicit timing/singular-support conventions. |
| Quantile regression | Keep the existing HiGHS engine and slack outputs; use sklearn for pipelines. |
| Cubic splines | Delegate standard fitting to SciPy, preserving coefficient/extrapolation and small-knot contracts. |
| Root finding | SciPy helps pure expensive functions; preserve state-threading and failure masks. |
| Numerical differentiation | Use adaptive derivatives as diagnostics; retain lightweight fixed-step routines. |
| Rolling statistics | Keep specialized rolling returns and legacy initialization; show centered and causal recipes. |
| Portfolio libraries | Matched standard portfolios agree; bounded risk-budget formulations are demonstrably different. |
| Repeated optimization | Keep reusable QPs; direct OSQP remains a measured, narrower recipe. |

## Current implementation status

| Area | State | Current behavior and boundary |
|---|---|---|
| Distribution wrappers | Existing delegation | SciPy handles normal/t/chi-square/F/MVN, beta, skew-normal, Poisson-binomial and order-statistic CDF calculations. Bates uses scaled SciPy Irwin–Hall; inverse Gaussian uses `invgauss`. Lognormal uses normal CDF/log-density kernels in log coordinates. Bivariate normal PDF retains its broadcast closed form. |
| Dependency compatibility | Current | Floors: NumPy 1.26, SciPy 1.15, pandas 2.2.2, statsmodels 0.14.5, CVXPY 1.6; optional sklearn 1.4.2. `qpsolvers` is a benchmark extra, not a runtime dependency. Library-backed Lasso/SVM require the optional `sklearn` extra. |
| Lasso | Available in source | `lasso_fit` uses sklearn with `alpha=lambda_/n`; no implicit intercept or standardization. The sklearn path solves distinct positive penalties together and restores caller order/duplicates; zero penalties use least squares. The default stays `"ccd"` for compatibility. |
| Teaching regression | Retained | `lasso_ccd`, `lasso_admm`, `elastic_net_ccd`, and the L1-budget solver retain their own algorithms. The regularization pre-course lesson demonstrates iteration histories, compares the general fit and includes a library-based worked example. General ElasticNet fitting has a separate library adapter; norm-budget interfaces remain local. |
| Linear soft-hinge SVM | Available in source | `svm_classification` uses sklearn SVC. Explicit primal/dual APIs remain for hard margins, squared hinge, regression and teaching. The classification pre-course lesson explains margins, slacks and dual support; no SVR replacement is claimed. |
| Repeated QP | Available in source | `ReusableQP` reuses fixed structure. Mean-variance and tracking-error frontiers and target searches use it internally; one-shot calls remain available. A structure change needs a new object. |
| Special matrices | Delegated | Commutation, duplication and elimination use statsmodels. Column-wise `vech(..., method=2)` is explicit; default row-wise `vech`/`xpnd` and the other matrix helpers remain local. |
| Ordinary VAR | Compared; retained | Direct statsmodels recipes now cover orders 0/1/2/4, deterministic terms, missing-row alignment and covariance conventions. The custom VARX result and restrictions remain local; no second backend is introduced. |
| OLS / weighted-restricted OLS | Compared; retained | Stable NumPy least-squares fitting remains; statsmodels is an independent inference comparison. Missing data, weights, affine restrictions and rank-deficient diagnostics are retained. |
| Spline package | Fitting delegated; wrapper retained | The package preserves its spline coefficient object, p/weight normalization, linear extrapolation, derivatives, integration and inversion. Natural interpolation and smoothing now delegate to SciPy; small-knot and linear endpoint cases remain explicit. |
| Notebook splines | Current | The two heuristic `UnivariateSpline` helpers use csaps p semantics. Existing csaps lessons, natural interpolation in 11de and package inverse splines in 13ef keep their distinct purposes. |
| Small notebook helpers | Delegated | Ordinary coefficient fits use `lstsq`; 05e dose-response curves and 11abc row-wise `xpnd` call the package. Applied lessons also use SciPy normal distributions (12ij), Bates densities (16a), the Poisson-binomial PMF and stable lognormal density (16d), and the package L1 portfolio solver (16f). Independent technique explanations remain in the pre-course. The package appraisal API reports ambiguous multiple IRRs; the explicit DICE course engine is listed below. |
| EEIO accounting | Available in source | Shared footprints, intensity tiers and tax-incidence calculations serve the input-output lessons. Scalar/vector/scenario pass-through shapes are explicit. Workbook-specific loading remains in the course. |
| Constrained transformed-L1 LP | Available in source | `solve_l1_linear_program` uses SciPy HiGHS for the exact epigraph formulation, with arbitrary linear constraints and bounds. It complements the SLSQP comparison and serves the net-zero lesson. |
| DICE course calibration | Available in source | `sustainable_finance.dice` names the configurable course calibration and consistent time scaling. Historical `climate.py` calls keep their existing behavior. DICE remains in the main course. |
| Course presentation | Current | Drawing helpers and long input tables stay in course files. Optional references preserve the detailed teaching material. Existing welfare and grid-resolution APIs are reused. |
| Vector roots | Compared; retained | Failure masks, NaN results and stateful callbacks differ from SciPy elementwise roots. The measured cheap-root workload gave no reason to switch. |
| Exchange calendars | Existing optional delegation | Named calendars use pandas-market-calendars; date snapping/default behavior remains local. Explicit sessions need no calendar extra. |
| Quantile regression / ADF / Riccati / Lyapunov | Existing delegation | SciPy HiGHS, statsmodels `adfuller`, and SciPy linear algebra already provide the numerical engines. Their surrounding toolbox result conventions remain. |
| Rolling volatility | Delegated | pandas supplies sample standard deviation; the adapter preserves inclusive windows, missingness thresholds, infinity handling and price-return alignment. Columns are shifted and extreme scales normalized for numerical stability. |
| Sample skewness / kurtosis | Delegated | SciPy supplies biased standardized moments after centering, with per-column NaN omission and raw Pearson kurtosis. |
| Rolling correlation / EWMA | Compared; retained | Direct pandas correlation failed a large-offset invariance check; centered local calculations and within-window returns remain. Legacy EWMA uses full-history initial variance and raw second moments; a causal recipe is shown separately. |
| Ridge | Integrated stable solver | A shared SVD supports fixed-penalty and norm-budget fits, including rank-deficient designs; effective-df outputs remain local. |
| ElasticNet | Integrated library fit | `elastic_net_fit` delegates routine fitting with explicit penalty/mixing conventions; named CCD remains for teaching. |
| Robust / kernel / mixtures / Kalman | Compared in technical lessons | General mixture fitting delegates to sklearn. Robust scale/inference, kernel bandwidth/output and filter timing/singular-support contracts remain distinct; native library recipes show the standard cases. |
| Copulas / Whittle / portfolio / credit / sustainable finance | Retained | Reuse of numerical primitives is not a wholesale model replacement. Upstream proposals and research are separate from the package. |

See [Library interoperability](library_interoperability.md) for executable recipes
and exact input/output conventions. Backend substitutions are judged on those
contracts; a library name alone does not establish equivalence.

## Choosing an alternative

The module tables describe alternatives and the contracts to compare. They are
not a list of mandatory replacements. **KEEP** retains a specialized contract;
**COMPARE** and **SWITCH** require compatibility checks first; **HYBRID** uses a
library for standard cases while retaining specialized behavior. The current
implementation table above identifies the engine actually used.

## Dates (`dates/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `convert.py` | `pandas` (already the base) | **KEEP** | The Excel serial-date wrapper preserves the toolbox conversion convention. |
| `rebalancing.py` | [`pandas_market_calendars`](https://github.com/rsheftel/pandas_market_calendars) | **HYBRID implemented** | Optional exchange calendars and explicit sessions filter dates while preserving default date selection. |

---

## Stats (`stats/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `distributions.py` — simple wrappers (normal/t/chi2/F/MVN) | `scipy.stats` (already the backend) | **KEEP** | Thin SciPy wrappers preserve existing calling conventions. |
| `distributions.py` — GQF1/GQF2 | *(none)* | **KEEP** | Generalized quadratic-form distributions support Delta–Gamma VaR. The survey found no matching implementation. |
| `distributions.py` — beta/lognormal/inverse-Gaussian wrappers | `scipy.stats.{beta,lognorm,invgauss}` (already the backend, or algebraically equivalent under reparameterization) | **KEEP** (as call-site convenience) | The recorded comparisons agree with SciPy under the corresponding shape and scale conventions. Wrappers handle that reparameterization for callers. |
| `distributions.py` — `bates_cdf`/`bates_pdf` | `scipy.stats.irwinhall(n, scale=1/n)` | **SWITCH implemented** | A mean of uniform variables is a scaled Irwin–Hall distribution, available in the supported SciPy 1.15 minimum. Support, shape and moment checks cover the adapter. |
| `distributions.py` — `poisson_binomial_pmf` | `scipy.stats.poisson_binom` (available since SciPy 1.15) | **SWITCH** | The recorded comparisons agree with the FFT and direct-recursion implementations. SciPy supplies the calculation. |
| `distributions.py` — `order_statistic_cdf`/`order_statistic_ppf` | `scipy.stats.binom.sf` (for the CDF formula) | **HYBRID** | The CDF uses `scipy.stats.binom.sf(i-1, n, F_x)`, avoiding explicit binomial coefficients. The quantile helper retains its search over a supplied sample grid. |
| `distributions.py` — `normal_ratio_cdf`/`normal_ratio_pdf` (Hinkley's ratio distribution) | *(none)* | **KEEP** | The survey found no matching SciPy distribution for the ratio of two independent normal variables. |
| `distributions.py` — skew-normal (`skew_normal_{cdf,ppf,pdf,moments,rvs}`) | `scipy.stats.skewnorm` (already the backend) | **SWITCH** | The recorded PDF, CDF and `moments="mvsk"` comparisons agree after mapping `eta`, `xi`, and `omega` to `a`, `loc`, and `scale`. SciPy replaces the separate integration and quantile routines. |
| `distributions.py` — skew-t (`skew_t_{cdf,ppf,pdf,moments,rvs}`) | `scipy.stats.jf_skew_t` (Jones & Faddy's skew-t — checked and confirmed **not** the same family) | **KEEP** | Azzalini’s skew-t differs from the two-shape-parameter Jones–Faddy family checked in SciPy. Its CDF uses `bvt_cdf`. The recorded QMC noise was about 1e-4; changing the quantile tolerance from 1e-8 to 1e-4 avoided unnecessary iterations, with an approximately fourfold speedup in that comparison. See the function docstring. |
| `multivariate.py` — `bvn_cdf`/`bvn_pdf`/`bvt_cdf` | `scipy.stats.multivariate_normal`/`multivariate_t` (already the backend) | **KEEP** (as a call-site convenience) | CDF wrappers preserve the bivariate `(x, y, rho[, nu])` signature. `bvn_pdf` remains a local closed form. |
| `multivariate.py` — the 8 low-level `genz/` quasi-Monte-Carlo integrators (`qsimvn`, `qsimvt`, `qsilatmvnv`, `qsimvnauto`, `mvnrcnv`, ...) | `scipy.stats.multivariate_normal.cdf`/`multivariate_t.cdf` | **SWITCH** | SciPy supplies multivariate normal and t probabilities using Genz-family integration methods. The recorded t-CDF comparison showed randomized-QMC variation of about 1e-4. The toolbox does not maintain separate low-level integrators. |
| `moments.py` — rolling statistics | `pandas.DataFrame.rolling().corr()`/`.std()` | **Partial delegation** | Volatility delegates with compatibility and numerical checks. Correlation stays local after the high-offset counterexample; `method=2` also computes returns within each paired-valid window. |
| `moments.py` — `active_share`, `herfindahl_index`, `asynchronous_cov`, `weekly_cov` | *(none)* | **KEEP** | These portfolio measures had no matching general-purpose alternative in the survey. |
| `regression/ols.py` | `statsmodels.OLS`/`WLS` | **HYBRID** | Stable minimum-norm fitting uses residual degrees of freedom for covariance and marks unavailable inference in rank-deficient fits. Independent statsmodels comparisons cover coefficients, covariance and collinear designs. |
| `regression/ridge.py` | `sklearn.linear_model.Ridge`/`RidgeCV` | **HYBRID** | Sklearn supports standard ridge fitting, including large and sparse problems. Retain `ridge_tau_targeted` for its L2-norm budget parameterization. |
| `regression/lasso.py` | `sklearn.linear_model.Lasso`/`ElasticNet`/`LassoCV` | **SWITCH** (for the penalized-form solvers) | Sklearn supplies compiled coordinate descent through `lasso_fit`. Named CCD and ADMM functions retain their algorithms and iteration histories for teaching. Retain `lasso_tau_constrained` for the L1-budget formulation. |
| `regression/kernel.py` | `statsmodels.nonparametric.KernelReg` | **HYBRID** | Statsmodels offers cross-validated bandwidth selection and local-constant or local-linear fits. Retain the local implementation where an existing analysis requires its exact bandwidth convention. |
| `regression/quantile.py` | `statsmodels.regression.quantile_regression.QuantReg`, or `sklearn.linear_model.QuantileRegressor` (newer sklearn) | **SWITCH** | Candidates for general quantile fitting. Compare rank-deficient designs, ties and output conventions before replacing the current HiGHS formulation; retain it when callers need the slack variables `u` and `v`. |
| `regression/robust.py` | `statsmodels.robust.robust_linear_model.RLM` | **HYBRID** | RLM provides several IRLS losses, including Huber, Tukey biweight, Andrew’s wave and Hampel. Use it for general M-estimation; retain the local LAD and quantile M-estimators for their specific losses. `QuantReg(q=0.5)` supplies a separate LAD route. |
| `dose_response.py` (log-logistic/log-normal/Weibull/hormetic curves) | *(none)* | **KEEP** | The survey found no matching Python dose-response module. R’s `drc` is the closest comparison. |

---

## Econometrics (`econometrics/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `estimation.py` (GMM/ML) | `statsmodels.sandbox.regression.gmm.GMM`, `statsmodels.base.model.GenericLikelihoodModel`, or the [`linearmodels`](https://github.com/bashtage/linearmodels) package (more modern GMM/IV support) | **HYBRID** | Standard GMM and maximum-likelihood frameworks are available. Retain the explicit affine restriction `theta = RR @ gamma + r` until an equivalent interface is established. |
| `var.py` | `statsmodels.tsa.api.VAR` | **SWITCH** for the unrestricted case | Statsmodels supplies lag selection, impulse responses, forecast-error variance decomposition and forecasting. Retain restricted VARX, whose stacked-coefficient restrictions need a separate comparison. |
| `kalman.py` | `statsmodels.tsa.statespace.MLEModel`/`kalman_filter` | **SWITCH** for anything beyond simple filtering | Statsmodels provides smoothing, parameter fitting, diffuse initialization and a compiled state-space implementation. The local filter remains useful for simple filtering and teaching. |
| `whittle.py` | *(none found)* | **KEEP** | The survey found no matching Whittle estimator in the checked general econometrics packages. |
| `tests.py` (ADF) | `statsmodels.tsa.stattools.adfuller` (already used) | **SWITCH** (already done) | ADF already uses statsmodels. For additional unit-root tests, the [`arch`](https://github.com/bashtage/arch) package includes Phillips–Perron, DFGLS, KPSS and Zivot–Andrews. |

---

## Optimization (`optim/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `proximal.py`, `projection.py` | [`pyproximal`](https://github.com/PyLops/pyproximal) covers some overlapping norm/constraint proximal operators | **KEEP** | The surveyed alternatives did not cover the same combination of turnover constraints and Dykstra projections onto linear and box constraints. `pyproximal` has overlapping operators for inverse problems. |
| `quadprog.py` (`solve_qp`) | Cached `cvxpy.Problem` or direct `osqp` for a fixed problem structure | **HYBRID assessed** | The recorded fixed-matrix comparisons used 10, 50 and 100 assets. Cached CVXPY was 2.3–4.4 times faster and direct OSQP 1.9–6.3 times faster than rebuilding the problem. These measurements apply to those workloads; see the current-status table for the subsequent reusable-QP implementation. |
| `bisection.py` | `scipy.optimize.brentq`, `bisect`, and [`elementwise.find_root`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.elementwise.find_root.html) | **COMPARE** | SciPy supports broadcast arrays and per-element status. The completed eight-case comparison covers versions, tolerances, failures and stateful callbacks. Retain the local API: an adapter needs explicit success masking and state handling, and these cheap-root batches showed no speed gain. |

---

## Portfolio (`portfolio/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `mean_variance.py`, `black_litterman.py`, `tracking_error.py` | [`PyPortfolioOpt`](https://github.com/robertmartin8/PyPortfolioOpt) | **HYBRID** | PyPortfolioOpt covers standard mean-variance and Black–Litterman construction, CVaR and discrete allocation. Retain local functions where analyses need the shared QP interface, ridge/lasso penalties or existing parameter conventions. |
| `risk_budgeting.py` | [`skfolio RiskBudgeting`](https://skfolio.org/generated/skfolio.optimization.RiskBudgeting.html), `riskparityportfolio` | **COMPARE** | The reviewed skfolio documentation covers budgets, bounds, linear/custom constraints and several risk measures. Match objectives, risk measures and failure handling before replacing local conventions. |

---

## Mixtures (`mixtures/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `gaussian_mixture.py` — `estimate_em_mixture` | `sklearn.mixture.GaussianMixture` | **HYBRID** | Sklearn provides covariance regularization, multiple initializations and convergence diagnostics for mixture fitting. Retain the downstream VaR/ES, risk-contribution, risk-budgeting and mixture-summary calculations. |
| `jump_diffusion.py` | *(none)* | **KEEP** | The survey found no matching general-purpose implementation of these jump-diffusion risk measures. |

---

## SVM (`svm/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `svm.py` | `sklearn.svm.SVC`/`SVR` | **SWITCH** for standalone use | Sklearn provides compiled standalone SVM estimators. The recorded comparison agreed to at least three decimal places. Retain explicit formulations for teaching and for composing margin constraints within a larger QP. The current-status table specifies which classifier is delegated. |

---

## Spline (`spline/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `spline.py` | `scipy.interpolate.CubicSpline` (pure interpolation), `scipy.interpolate.UnivariateSpline`/`make_smoothing_spline` (smoothing) | **SWITCH** for general use | The recorded `p=1` interpolation case matched CubicSpline to machine precision. Smoothing parameters are not interchangeable: `p` is an interpolation/smoothing weight, while `s` bounds squared residuals. Retain the package contract where those conventions and its other spline operations are required. |

---

## Maths (`maths/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `numerical_diff.py` | [`numdifftools`](https://github.com/pbrod/numdifftools) | **HYBRID** | Adaptive steps and Richardson extrapolation make `numdifftools` a candidate for derivative checks. Retain the magnitude-scaled step convention used by the local likelihood and Whittle estimators until accuracy and dependency tradeoffs are compared. |
| `simulation.py` — `compute_ewma` | `pandas.DataFrame.ewm()` | **HYBRID** | Pandas uses `alpha`, `span` or `halflife`; `compute_ewma` uses a rate `lambda_` and timestep `dt`. Compare parameter mapping, initialization and existing consumers before replacing it. |
| `simulation.py` — GBM simulators, Riccati/Lyapunov | `scipy.linalg` (already the backend for Riccati/Lyapunov) | **KEEP** | Riccati and Lyapunov calculations already delegate to SciPy. The GBM simulator remains a small Cholesky-and-cumulative-sum utility; QuantLib addresses a broader modeling scope. |

---

## Backtest (`backtest/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `returns.py`, `stats.py`, `reporting.py` | [`vectorbt`](https://github.com/polakowo/vectorbt), `bt`, `backtrader`, `zipline` | **KEEP** | These alternatives are full backtesting frameworks with different data and execution models. Consider Numba-based vectorbt for large workloads, but it is not a direct replacement for the toolbox’s return, holdings and reporting contracts. |

---

## Linear algebra (`linalg/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `special_matrices.py` | `statsmodels.tsa.tsatools` | **HYBRID implemented** | Commutation, duplication and elimination use statsmodels. Row-wise packing, recycling reshape helpers and other small utilities retain their conventions. |

---

## Bond & sustainable finance (`bond/`, `sustainable_finance/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `bond/pricing.py` — `bond_price`, `bond_ytm`, `coupon_yield` | [`QuantLib-Python`](https://github.com/lballabio/QuantLib-SWIG) | **HYBRID** | QuantLib covers day counts, calendars and callable or amortizing bonds. Keep the lightweight cash-flow pricing and yield functions for explicit schedules with flat discounting; use a fuller model when those conventions matter. |
| `bond/pricing.py` — `bond_portfolio_quadratic_form(_vs_benchmark)`, `sustainable_finance/risk.py` | *(none found)* | **KEEP** | The survey found no matching public utility for these sector-level modified-duration and DTS quadratic risk forms, including the optional active-share term. |
| `sustainable_finance/carbon.py` — cumulative-emissions ("carbon budget") integrals | *(none found)* | **KEEP** | Closed-form budgets integrate linear, compound-decline, piecewise-linear and GDP-adjusted emissions paths. The survey found no matching public utility. |
| `sustainable_finance/esg.py` — `esg_beta_star`, `esg_minimum_variance`, `pedersen_portfolio` | *(none found)* | **KEEP** | The survey found no equivalent for Roncalli’s implied-ESG-beta tilt or the Pedersen–Fitzgibbons–Pomorski (2021) frontier construction. |
| `sustainable_finance/climate.py` — DICE carbon-cycle/temperature model | [`pydice`](https://github.com/mattwoodruff/pyDICE) and similar community DICE ports | **HYBRID** | Community DICE implementations include the economic optimization loop. This module instead supplies climate state transitions and forward simulation for specified GDP and mitigation paths. |
| `sustainable_finance/ecology.py` — species-area/abundance, Hurlbert's rarefaction | [`scikit-bio`](https://github.com/scikit-bio/scikit-bio), `vegan` (R, no direct Python port) | **HYBRID** | Scikit-bio covers general diversity metrics and some rarefaction. Retain the specific species-area and endemics-area formulas; compare general diversity calculations with scikit-bio first. |
| `sustainable_finance/entropy.py` — `shannon_entropy`, `shannon_entropy_markov_chain` | `scipy.stats.entropy` | **HYBRID** | SciPy supplies marginal entropy. The local module also computes joint entropy, mutual information and Markov-chain changes over time. |
| `sustainable_finance/entropy.py` — `estimate_markov_generator` | *(none found)* | **KEEP** | The survey found no public utility for the Israel–Rosenthal–Wei (2001) generator-repair method used for rating transitions. |

---

## Credit models (`credit/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `credit/structural.py` — `black_scholes` | [`py_vollib`](https://github.com/vollib/py_vollib), `mibian` | **HYBRID** | The alternatives cover Greeks and implied volatility. Retain the single cost-of-carry `b` interface where it simplifies equity, futures or FX calculations, including the jump-model loop. |
| `credit/structural.py` — `pd_merton_model`, `b0_extended_merton_model`/`e0_extended_merton_model`/`pd_extended_merton_model`, `pd_black_cox_model`, `merton_jump_model`, `merton_jump_climate_model`, `reinders_credit_model` | *(none found)* | **KEEP** | These functions implement named structural models: Merton, Black–Cox, the extended Merton model and climate-transition variants. The survey found no general library exposing this set; the reviewed QuantLib credit functions focus on pricing from hazard curves. |
| `credit/reduced_form.py` — `survival_markov_generator`, `density_markov_generator`, `hazard_markov_generator` | *(none found)* | **KEEP** | Matrix exponentiation converts a continuous-time generator into survival, density and hazard functions. The surveyed survival libraries did not expose the same generator interface. |
| `credit/reduced_form.py` — `survival_exponential`, `cdf_exponential`, `pdf_exponential`, `inv_exponential`, `rnd_exponential` | [`lifelines`](https://github.com/CamDavidsonPilon/lifelines), `scikit-survival` | **HYBRID** | Lifelines and scikit-survival estimate survival models from observed, possibly censored events. The toolbox instead simulates and inverts a specified piecewise-constant hazard curve. Choose according to whether the hazard is supplied or estimated. |

---

## Copula (`copula/`)

| Module | Alternative | Verdict | Why |
|---|---|---|---|
| `copula/families.py` — `clayton_cdf`/`pdf`, `frank_cdf`/`pdf`, `gumbel_cdf`/`pdf` | `statsmodels.distributions.copula.api` (`ClaytonCopula`, `FrankCopula`, `GumbelCopula`; already a dependency) | **HYBRID** | The recorded CDF, PDF and Kendall-tau comparisons agreed at float64 precision. The local functions allow a different `theta` for each observation, whereas the surveyed statsmodels classes use an instance parameter. |
| `copula/families.py` — `gaussian_copula_cdf`/`pdf` | `statsmodels.distributions.copula.api.GaussianCopula` | **HYBRID**, internally reuses `stats/multivariate.py`'s `bvn_cdf`/`bvn_pdf` (bivariate) and `stats/distributions.py`'s `mvn_cdf` (n-dim) | The recorded bivariate and three-dimensional comparisons agreed with statsmodels. The Gaussian copula reuses the package’s existing normal-distribution helpers. |
| `copula/families.py` — `student_copula_cdf`/`pdf` | `statsmodels.distributions.copula.api.StudentTCopula` | **KEEP** (statsmodels gap), reuses `stats/multivariate.py`'s `bvt_cdf` internally | In statsmodels 0.14.6, `StudentTCopula.cdf()` raises `NotImplementedError`. The toolbox evaluates the CDF numerically through SciPy’s multivariate-t functions; its PDF was also checked against statsmodels. |
| `copula/families.py` — Fréchet-Hoeffding bounds, independence copula | *(none needed — trivial closed forms)* | **KEEP** | The bounds and independence copula use direct minimum, maximum and product formulas. |
| `copula/families.py` — AMH, Gumbel-Barnett, Galambos, Husler-Reiss, Plackett, FGM, Cubic, logistic-Gumbel, Marshall-Olkin, Sloane, nested Gumbel | *(none found)* | **KEEP** | The survey did not find this complete set of 13 families in statsmodels, [`copulas`](https://github.com/sdv-dev/Copulas) or [`pyvinecopulib`](https://github.com/vinecopulib/pyvinecopulib). |
| `copula/dependence.py` — `spearman_rho_numeric`, `clayton_rho`/`gumbel_rho`, Debye/dilog special functions | *(none found)* | **KEEP** | `spearman_rho_numeric` integrates an arbitrary copula CDF rather than requiring a named family. The survey found no similarly direct general interface. |
| `copula/simulate.py` — `simulate_from_conditional_cdf` | *(none found — general copula libraries expose named-family sampling, not this generic API)* | **KEEP**, built on this package's own `optim/bisection.py` | Given draws `u1` and `v2`, invert `conditional_cdf(u1, u2) = v2` by bisection. The surveyed libraries provided named-family samplers rather than this generic callback interface. |
| `copula/simulate.py` — `simulate_gaussian_copula`/`simulate_student_copula` | `statsmodels.distributions.copula.api.{GaussianCopula,StudentTCopula}.rvs()` | **HYBRID** | Statsmodels also supplies Cholesky-based Gaussian and Student-t sampling. The local functions retain a consistent NumPy interface using `corr`, `n_samples` and `random_state`. |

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

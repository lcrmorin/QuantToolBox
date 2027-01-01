# Changelog

All notable changes to this project are documented here. Versions follow
[Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.

## Unreleased

### Numerical corrections

- `active_share_upper_bound` verifies the maximum under position bounds with
  a mixed-integer solver. `active_share_greedy` exposes the heuristic for teaching.
- Spline integrals accumulate across knots, preserve the sign of reversed
  limits and include linear extrapolation outside the knot range.
- `estimate_em_mixture` computes membership probabilities and likelihood in
  log space using the final parameters, including at the iteration limit.
- Frank rank correlations have stable limits at independence. The Debye
  function at zero is 1 for positive orders.
- The empirical quantile transform accepts both endpoints on the existing
  `i/n` grid and rejects inputs outside the probability range.
- `dilog_function` uses the negative of SciPy’s Spence function, including
  the removable singularity at one.

## [0.4.0] - 2027-01-01

### Upgrading from 0.3.0

- Python 3.10 and NumPy 1.26 remain the minimum versions. The new dependency
  minimums are SciPy 1.15, pandas 2.2.2, statsmodels 0.14.5 and CVXPY 1.6.
  The optional `sklearn` extra requires scikit-learn 1.4.2 or later.
  Install `benchmarks` if you relied on the bundled `qpsolvers` dependency.
- Recheck historical backtests and model uncertainty. Holdings now drift
  between rebalances and costs come out of portfolio wealth. Changes to
  OLS degrees of freedom, robust HC1 and GMM covariance can change standard
  errors even when fitted values agree.
- Check failure handling in portfolio and bond workflows. Infeasible
  portfolios can be reported explicitly with missing weights. Yield
  inversion raises `ValueError` on invalid inputs and `RuntimeError` on
  solver failure.
- The default `gamma_bracket` in `mvo_target_portfolio` and
  `te_target_portfolio` now spans zero to `gamma_max`. Pass
  `gamma_bracket=(0.0, 10.0)` to retain the previous search interval.
- For a historical decision, supply an `initial_volatility` known at that
  date to `compute_ewma`. Its default still uses the full sample. To keep
  gaps in a VARX calendar, use `missing="preserve"`. The default remains
  `missing="drop"`.

### Dependency compatibility

- Rebalancing and trading dates use pandas' supported weekday accessor.
  Weekday numbering and holiday selection are unchanged.
- `adf_test` reads named statsmodels results when available and continues
  to support the tuple returned by statsmodels 0.14. The fixed lag grid,
  test statistics, p-values and critical values keep the same layout.

### Numerical examples and conventions

- Bond pricing and yield inversion still default to continuous compounding.
  Use `compounding="annual"` for annual rates. The numeric methods 1
  (continuous) and 2 (annual) remain available for pricing.
- `carbon_budget_compound_reduction` still integrates continuously by default.
  Set `discrete=True` to sum annual emissions including both endpoint years.
- Clarify the return weight in portfolio optimization and its reciprocal in
  reverse optimization. Show numerical examples for dated observations, tail
  probabilities, constraint feasibility and alternative accumulation conventions.

### Numerical reliability and dated data

- Handle zero reduction rates, degenerate norm projections, collinear Lasso
  features, SVM fits without a free support vector and invalid copula levels.
- Allow a known initial volatility in EWMA and calendar-preserving lags in VARX.
  The original conventions remain available for reproducing historical results.
- Expose named DICE trajectory columns and illustrate the timing of portfolio
  rebalancing and trading costs.

### Reusable course functions

- Add public portfolio constraint diagnostics and checked LP weights, sharing the
  existing tracking-error solver checks, plus constrained carbon-reduction ceilings.
- Add inverse carbon budgets, handling bracket endpoints and unattainable targets;
  stabilize compound budgets at zero net growth and enforce integer discrete years.
- Add finite homogeneous default-count probabilities, conditional rating transitions
  and generator-based migration curves and derivatives.
- Add project appraisal with explicit absent/multiple IRR outcomes, incidence-based
  Chao2 richness, and parameterized atmospheric response/forcing integrals.
- Keep explicit teaching implementations in six companion lessons and compare
  them with the package before using the public APIs in the applications.

### Technical comparisons and library fitting

- Add `gaussian_mixture_fit` for sklearn-backed two-component Gaussian mixtures,
  with reproducible starts, sorted component labels and explicit convergence
  failures. Existing EM and fixed-weight estimation remain available.
- Add `svm_regression` for linear epsilon-insensitive regression, with signed
  dual coefficients and no implicit scaling. Explicit primal/dual and
  least-squares SVM formulations retain their separate objectives.
- Delegate standard natural interpolation and smoothing to SciPy, mapping
  mean-one weights and `lambda=(1-p)/p`. Preserve the spline result format,
  linear extrapolation, integration, inversion and small-knot cases. Reject
  nonfinite inputs, nonpositive weights and smoothing weights outside [0, 1].
- The companion course groups sixteen comparison sections in nine Advanced
  technical notebooks. The examples distinguish bounded risk-budget objectives,
  stateful root calculations and full-history EWMA initialization.

### Shared course calculations

- Add EEIO footprints, carbon-intensity tiers, propagation lengths and tax incidence.
- Add an exact transformed-L1 linear program with general linear constraints.
- Add explicit DICE-2013R course calibration and consistent supported time steps;
  historical climate APIs retain their conventions.

### Standard statistics

- Delegate inverse-Gaussian probabilities and densities to SciPy, fixing CDF
  overflow for concentrated distributions. Lognormal density uses SciPy's normal
  log-density and retains extreme finite log-location parameters. Nonpositive
  support values now return zero instead of undefined logarithms or densities.
- Delegate sample skewness and raw kurtosis to SciPy with the existing column-wise
  NaN omission and bias convention. Centering preserves meaningful moments when
  a nonconstant sample has a large location relative to its fluctuations.
- Delegate rolling volatility to pandas, preserving inclusive window lengths,
  missingness thresholds, initial NaNs and price-return alignment. Infinite values
  keep affected windows undefined. Invalid lag counts now raise `ValueError`.
- Retain centered rolling correlation after finding large-offset cancellation in
  the direct pandas comparison. Dedicated within-window returns and teaching
  algorithms are unchanged.

### Integration and release preparation

- Reuse fixed-structure QPs in portfolio frontiers and target searches while
  retaining one-shot APIs, boundary behavior and independent feasibility checks.
- Use a shared stable SVD for ridge fits and budget searches, add a general-use
  ElasticNet fit, and reuse work across sklearn Lasso paths. Explicit teaching
  algorithms remain available.
- Delegate Bates CDF/PDF calculations to scaled SciPy Irwin–Hall. Positive integer
  counts are required; support boundaries, array shapes and NaNs are explicit.
- Add standard-library recipes and compatibility checks for sklearn workflows,
  ordinary VAR, rolling statistics and EWMA; retain specialized local behavior.
- Complete API reference coverage for notebook-derived helpers and solver settings.
  Close the separate selectLasso wrapper decision; keep source ancestry in the catalogue.
- Make release validation reuse CI, including supported/minimum dependencies,
  strict docs, examples and an installed-artifact check outside the checkout.
  A GitHub release follows successful PyPI publication.

### Library reuse and teaching APIs

- Add optional sklearn-backed `lasso_fit` and linear soft-hinge
  `svm_classification`, with explicit normalization, convergence failures and
  diagnostics. `lasso_regularization_path` accepts an explicit sklearn backend;
  its default remains CCD. Algorithm-specific CCD, ADMM and primal/dual APIs
  remain available for dedicated teaching notebooks.
- Add `ReusableQP` for fixed-matrix, fixed-penalty CVXPY problems with changing
  linear terms, constraint right-hand sides and finite bound values. Reused
  solves check feasibility independently and recover after failed scenarios.
- Delegate commutation, duplication and elimination matrices to statsmodels,
  retaining column-wise half-vectorization and empty-matrix behavior.
- Correct dependency floors: SciPy 1.15, pandas 2.2.2, statsmodels 0.14.5,
  CVXPY 1.6 and optional scikit-learn 1.4.2. NumPy 1.26 remains supported;
  test integration uses SciPy trapezoid. Move benchmark-only `qpsolvers` to a
  `benchmarks` extra. CI covers the minimum profile and adds Python 3.13.
- Separate implemented replacements from comparisons and deferred candidates in
  the replacement tracker. Ordinary VAR, root solvers and specialized estimator
  contracts remain unchanged.

### Follow-up reliability and compatibility

- Dykstra projections verify feasibility and optimality residuals rather than
  accepting temporary iterate plateaus. Contradictory constraints and exhausted
  solves fail explicitly; risk budgeting propagates failed projections.
- Date generation and rebalancing support optional named exchange calendars or
  explicit sessions. Existing defaults remain; YYYYMMDD integer bounds and
  unsorted input-mask alignment are corrected. Install the `calendars` extra for
  named exchange support; explicit sessions need no new dependency.
- Basic and weighted/restricted OLS use stable least-squares decompositions.
  Basic OLS inference uses residual degrees of freedom; rank-deficient fits have
  minimum-norm predictions and unavailable coefficient inference. Unsupported
  restricted free-parameter identification fails explicitly. Lasso and spline
  objective descriptions now match the implemented normalization.
- Weighted/restricted OLS diagnostics detect the effective intercept, correct
  no-intercept F-tests and adjusted R-squared, and mark ambiguous affine-restriction
  omnibus tests unavailable.
- Whittle BFGS estimation applies configured tolerance and iteration limits and
  rejects unsupported optimizer names instead of silently ignoring controls.
- Retain specialized root and estimator contracts where library comparisons
  show different state, failure or inference behavior.

### Fixed

- Backtests retain actual shares between rebalances and fund trades plus
  bid/sell and ask/buy costs from post-fee wealth, including leveraged
  portfolios. Future missing quotes no longer change earlier allocations;
  unavailable held prices leave explicit gaps in valuation.
- Yearly beta uses benchmark variance. Monthly/yearly risk statistics use
  observed sampling dates and matching annualization, including period
  boundaries. YYYYMMDD integer report bounds are parsed as dates, and
  missing funding observations remain unavailable instead of creating
  flat performance.
- Merton calibration uses dimensionless residuals and positive parameters,
  verifies convergence and repricing, and is invariant to monetary units.
  Markov hitting times are infinite when arrival is not almost sure;
  finite rating-threshold caps remain ordered. Already-defaulted and
  zero-horizon credit cases are handled explicitly.
- AMH and Frank simulation support exact independence and numerically
  stable conditional inversion at strong dependence.
- GMM uncertainty uses final-moment sandwich covariance for both estimated
  and fixed weights. ML keeps a fixed observed sample and rejects invalid
  trials, preventing successful fits with no valid observations.
- Whittle analytical gradients apply observation weights once and retain
  the sign of local-model scale coordinates. Kalman likelihoods handle
  singular Gaussian support explicitly; impossible observations and
  unstable steady-state models raise clear errors.
- Vectorized bisection treats endpoint roots, invalid brackets and
  iteration exhaustion independently. Stateful bisection evaluates its
  final state at the returned roots. Default mean-variance and
  tracking-error target searches cover the same range as their boundary
  checks; capped results report their actual gamma.
- Standard Huber loss and score, nonnegative IRLS weights, and
  loss-scale-invariant HC1 sandwich covariance. Huber's cutoff remains in
  response units. Inference is unavailable for unfinished fits, singular
  sensitivity matrices and the built-in LAD and quantile M-estimators.
  For custom losses in `robust_regression`, supply `rho_second` for the
  score derivative or use `covariance=False` to disable covariance estimation.
  General M-estimators no longer report classical OLS F tests.
  Intercept-only regressions are supported.
- Frank and Plackett copulas at independence and strong dependence;
  Clayton's independence limit and negative-parameter support; exact
  Gumbel–Barnett and logistic-Gumbel boundaries. Invalid probability and
  family-parameter domains raise `ValueError`.
- Tracking-error solvers validate original constraints, including
  inconsistent dependent equalities. Failed scenarios return no usable
  portfolio; the convex mixed-norm LP is authoritative and nonsmooth
  SLSQP is reported separately with status, residuals, and objective gap.
- Coordinate-descent QPs accept either one-sided bound independently.
- Bond pricing now rejects invalid methods, nonfinite inputs, negative
  payment times, and mismatched cash-flow shapes instead of silently
  broadcasting or selecting an unintended convention.
- Bond yield inversion supports negative yields and yields above 100%,
  using log prices for robust bracketing. Nonnegative cash flows are now
  required for uniqueness; invalid inputs raise `ValueError` and solver
  failures raise `RuntimeError` rather than silently returning NaN.
- Galambos and Husler-Reiss copula CDFs handle the exact edges and corners
  of the unit square without invalid arithmetic or boundary NaNs.

### Added

- `bond.pricing.bond_duration` and `bond_convexity`: price sensitivities for
  explicit cash-flow schedules under continuous or annual compounding,
  with numerical derivative and closed-form regression tests.

- `portfolio.tracking_error.minimum_te_portfolio` adds `on_infeasible`.
  The default `"raise"` reports failed solves with a `RuntimeError`.
  Choose `"return"` for NaN weights and metrics with failure diagnostics.
  The development spelling `"nearest"` is a deprecated alias of `"return"`.
  Neither option relaxes constraints or computes a nearest portfolio.
- `portfolio.tracking_error.solve_mixed_norm_te_portfolio`: L1 mixed
  active-share/MD/DTS bond tracking-error objective under a budget and
  carbon-intensity-reduction-target constraint, solved both by direct
  nonsmooth SLSQP minimization and by an epigraph LP reformulation
  (`scipy.optimize.linprog`) -- kept as two separate solve paths since
  the MD/DTS terms are L1 norms of non-diagonal sector-aggregation
  matrices, not expressible via `solve_qp`'s elementwise `lasso_penalty`.
  Not ported from the MATLAB HSF toolbox; promoted from HSF-Notebooks
  chapter 11b/16f.
- `sustainable_finance.impact.blended_finance_simulation`: two-tranche
  (junior/senior) cash-flow waterfall for a blended-finance portfolio,
  allocating cumulative losses and coupon income between tranches given
  a realized cumulative-default path. Ported from `HSF/5. Impact
  Investing/blended_finance_simulation.m`; promoted from HSF-Notebooks
  chapter 05a.
- `sustainable_finance.policy.weitzman_example`: Weitzman (1974)
  "prices vs. quantities" comparison of a price instrument (tax) against
  a quantity instrument (cap) for correcting a linear externality under
  marginal-abatement-cost uncertainty, including the closed-form
  expected-welfare-loss identity. Not ported from a single MATLAB HSF
  toolbox function; promoted from HSF-Notebooks chapter 10e.
- `sustainable_finance.welfare.cobb_douglas_welfare`: Marshallian
  demand, indirect utility, and closed-form Compensating/Equivalent
  Variation welfare measures for a 2-good Cobb-Douglas consumer facing a
  relative-price shock. Not ported from a single MATLAB HSF toolbox
  function; promoted from HSF-Notebooks chapter 16e.
- `copula.families.gaussian_copula_pdf_grid`: evaluates the bivariate
  Gaussian copula density over the full outer-product grid of two 1-D
  `u1`/`u2` arrays (a `numpy.meshgrid` wrapper delegating to the
  existing `gaussian_copula_pdf`, since that function takes paired
  `(n_obs, 2)` columns rather than a broadcasting row/column pair). Not
  ported from the MATLAB HSF toolbox as a standalone function; promoted
  from HSF-Notebooks chapter 15a.
- `copula.families.frank_level_curve` evaluates a grid of `u1` values
  and `theta` scenarios for a target CDF level `t`. By default it uses
  `frank_contour` and returns NaN where `u1 < t`. Use `raw=True` only
  to reproduce the unchecked expression, which can return values above
  one and is undefined at independence.
- `optim.l1_minimize.minimize_l1_objective`: direct nonsmooth SLSQP
  minimization of a sum of weighted L1-norm penalty terms (each an
  optionally linearly-transformed deviation from a reference point) under
  linear equality/inequality constraints and box bounds. Ported from
  `HSF/11. Portfolio Optimization/chap11_net_zero5.m`'s `fmincon(R_Mix,
  ...)` branch (not discoverable by filename search, and not in
  `docs/migration_map.md`'s `hsf/` toolbox-library mapping, since it's a
  chapter run-script rather than a named library function -- found by
  content search instead); promoted from HSF-Notebooks chapter 11h's
  bond-specific `solve_bond_l1_duration_neutral_smooth`, generalized to
  plain array arguments; kept as an independent SLSQP-based algorithm
  rather than routed through `optim.quadprog.solve_qp`, since the
  notebook uses it as an algorithmically-distinct cross-check against its
  LP-based counterpart (`chap11_net_zero5.m`'s own `linprog` branch).
- `stats.regression.lasso.lasso_regularization_path`: loops the toolbox's
  own `lasso_ccd` coordinate-descent solver over a lambda grid to build
  the full regularization path (coefficient matrix, L1 norm, degrees of
  freedom, and complexity per lambda). Ported from the MATLAB HSF
  toolbox's `regLasso2.m` (translated using `lasso_ccd` rather than the
  original's `quadprog`-based QP, the same substitution
  `docs/examples/stats/lasso2.py` already makes); promoted from
  HSF-Notebooks chapter 15b's `reg_lasso2`.
- `credit.reduced_form.build_climate_stressed_generator`: scales the
  default-column entries of a continuous-time Markov generator matrix by
  a stress multiplier `beta` and re-balances the diagonal so every row
  still sums to zero. Not ported from the MATLAB HSF toolbox -- promoted
  from HSF-Notebooks chapter 13f.
- `stats.scoring`: rank- (`qscore`), standardization- (`zscore`), and
  Beta-shaped (`bz_score`) transforms of a raw criterion onto a common
  scale, plus their normal-CDF/quantile compositions (`qz_score`,
  `zq_score`) and weighted aggregation of already-computed scores
  (`aggregate`). Ported from the MATLAB HSF toolbox's nested functions in
  `chap2_scoring9.m`/`chap2_scoring10.m` ("2. ESG Scoring"); promoted from
  HSF-Notebooks chapter 02b's Python translation of those functions (also
  reused, as `standardize`, in chapter 15b).
- `credit.vasicek`: single-factor Gaussian-copula credit-portfolio model
  -- `thresholds_from_matrix` (discretizes a rating-transition matrix
  into conditioning thresholds), `invcdf_default_rate` (the Vasicek
  large-homogeneous-portfolio default-rate quantile, i.e. the Basel IRB
  worst-case default rate), and `vasicek_density` (the matching limiting
  density). Not ported from the MATLAB toolbox -- promoted from
  HSF-Notebooks chapters 13g/13i/13j, where three notebooks had
  independently hand-rolled the same closed forms.
- `credit.markov_chain.expected_hitting_time`: expected number of steps
  to reach a target rating/state set from each state of a discrete-time
  Markov chain, via first-step analysis. Promoted from HSF-Notebooks
  chapter 2a.
- `portfolio.attribution.beta_pi_alpha`: CAPM beta/priced-risk/alpha
  decomposition of every asset against an arbitrary reference portfolio
  (Pastor & Pedersen (2022)-style). Promoted from HSF-Notebooks chapter
  3b.
- `linalg.rank_reduction.reduce_to_full_row_rank` keeps independent
  equality constraints for SLSQP. The reduced system preserves the
  solutions of a consistent system up to the rank tolerance. Check
  consistency separately because the helper does not test the right-hand
  sides of discarded rows.
- `sustainable_finance.physical_risk`: physical/geophysical-science
  formulas, as distinct from `sustainable_finance.esg`/`climate` --
  `ice_albedo`/`ice_albedo_tau` (bistable ice-albedo energy-balance model:
  equilibrium condition and local relaxation timescale),
  `compute_horizontal_resolution` (IPCC-style grid-cell horizontal
  resolution at the equator/45 degrees latitude), `resolution_to_angular`
  (rhomboidal/triangular-spectral/plain-angular grid-resolution label to a
  degree pair), and `wiechel_forward` (closed-form polar-aspect Wiechel
  map projection). Promoted from HSF-Notebooks chapters 08c/12b/12c/12d.
  `ice_albedo`/`ice_albedo_tau` and `compute_horizontal_resolution` turn
  out to have MATLAB antecedents in `hfs-archive` after all (an inline
  local function duplicated across `HSF/8. Economic Modeling/
  chap8_physic4{d,e,h,i,j}.m`, and a standalone `HSF/12. Physical Risk/
  compute_horizontal_resolution.m`, respectively) -- neither lives in the
  `hsf/` toolbox library folder `docs/migration_map.md` tracks, so both
  are new to that map; `resolution_to_angular` and `wiechel_forward` are
  genuinely original to the notebooks.
- `stats.distributions.poisson_binomial_pmf_dp`,
  `poisson_binomial_pmf_dft`, and `poisson_binomial_pmf_brute_force`:
  three independent exact-PMF algorithms for the Poisson-binomial
  distribution (direct O(n^2) DP/convolution recursion, DFT of the
  characteristic function, and brute-force enumeration), kept separate
  from -- and cross-checked against -- the existing scipy-backed
  `poisson_binomial_pmf`. Not ported from the MATLAB toolbox -- promoted
  from HSF-Notebooks chapter 16d as reference implementations for a
  documentation example showing the three derivations agree with the
  packaged function.
- `sustainable_finance.esg.esg_transition_matrix`: ESG score-bucket
  transition-probability matrix and per-bucket/aggregate turnover under a
  bivariate-normal "true score"/noisy-remeasurement model. Not ported
  from a standalone MATLAB HSF toolbox library function -- the identical
  algorithm appears as a local function inside `HSF/16. Exercise
  Solution/chap16_chap2_exercise4.m`, of which HSF-Notebooks chapter 16a
  is itself a direct Python port; promoted here from that notebook.
- `sustainable_finance.esg.mc_weighted_score`: Monte Carlo simulation of
  a power-law-weighted portfolio's score, vectorized over the draw axis,
  with an optional correlated-factor mode. Not ported from a standalone
  MATLAB HSF toolbox library function -- `HSF/16. Exercise
  Solution/chap16_chap2_exercise4.m` performs the same computation
  inline; promoted from HSF-Notebooks chapter 16a, which factored it into
  a reusable function.
- `sustainable_finance.ecology.fn_delta_t`: net species-richness growth
  rate `delta(S) = lambda(S) - mu(S)` of a colonization-extinction
  equilibrium model (theory of island biogeography), used for
  equilibrium root-finding, ODE trajectory integration, and
  comparative-statics sweeps. Not ported from a standalone MATLAB HSF
  toolbox library function -- the identical model appears as local
  functions inside `HSF/16. Exercise Solution/chap16_chap5_exercise2.m`,
  of which HSF-Notebooks chapter 16c is itself a direct Python port;
  promoted here from that notebook.

### Fixed

- `sustainable_finance.ecology.species_abundance_distribution`: the
  `"octave"` and custom-breakpoint (`breaks=<array>`) modes' bucket-
  assignment rule was corrected to match numpy's own `np.histogram`
  half-open-bin convention exactly (previously used a different,
  non-numpy-native inclusive convention). HSF-Notebooks chapter 05c's
  independent reimplementation of this same function was cross-checked
  against the old toolbox convention on real survey data (Whittaker's
  Siskiyou Mountains tree survey and Condit's Barro Colorado Island
  forest census) and found to classify some individual counts into
  different abundance buckets; the two now agree exactly.

## [0.3.0] - Copula module, Python 3.13 support, documentation cleanup

### Added

- `copula` module: Clayton, Frank, Gumbel, Gaussian, Student-t, and 13
  further named bivariate copula families (AMH, Gumbel-Barnett,
  Galambos, Husler-Reiss, Plackett, FGM, Cubic, logistic-Gumbel,
  Marshall-Olkin, Sloane, nested Gumbel, plus the Fréchet-Hoeffding
  bounds and independence copula), Kendall's tau / Spearman's rho
  dependence measures, and generic conditional-CDF-inversion
  simulation — 73 tests, cross-checked against `statsmodels` where an
  equivalent exists.
- Python 3.13 support — full test suite, mypy, and ruff verified clean
  under a fresh 3.13 install; added to `classifiers` in
  `pyproject.toml`.

### Fixed

- `bond.pricing`, `stats.distributions.lognormal_cdf`, and
  `stats.dose_response.drc_log_normal`: 3 mypy type errors.
- `stats.distributions.skew_t_ppf`: the Newton loop's default tolerance
  (`1e-8`) was tighter than `bvt_cdf`'s ~1e-4 QMC noise floor could ever
  satisfy, so every call silently burned its full iteration budget for
  no accuracy gain (~4x slower than necessary). Loosened the default to
  `tol=1e-4`, matching the CDF's actual achievable precision.
- `copula.families.pdfCopulaGumbel3`-equivalent: found (via finite
  difference and `sympy`) that the original MATLAB PDF formula doesn't
  match the derivative of its own CDF — not ported; see
  `docs/matlab_bugs_found.md` #7.
- Closed the remaining test-coverage gaps in `bond`, `copula`, `credit`,
  and `sustainable_finance` — those four modules are now at 100%.

### Docs

- Consistent "QuantToolBox" (3 capitals) capitalization across all docs
  and source docstrings; replaced the placeholder README.
- Merged the migration map's two source-repo tables into one and added
  a `Port?` column, so remaining work is a precise, checkable count
  (currently 1 item: `stats/lasso3.m`) instead of an ambiguous mix of
  "not done" and "never going to be done."
- Reordered the featured examples into a simplest-first narrative:
  price a bond → build a portfolio → budget its risk → blend in market
  views → building blocks → regressions → Whittle estimation → SVM.

## [0.2.0] - Target-matching portfolios, wider example coverage

### Added

- `portfolio.mean_variance.mvo_target_portfolio` and
  `portfolio.tracking_error.te_target_portfolio`: mu-problem/sigma-problem
  target-matching (bisect on risk-aversion gamma to hit a target expected
  return, volatility, or tracking error) — closes a gap that was
  previously documented as not ported.

### Fixed

- mypy `Cannot infer type of lambda` at the two new bisection call sites.

### Docs

- Every translated example script now shows up live-synced, directly on
  its matching API reference page — the full ~150-script original
  example set, not just the curated subset. Added a curated deep dive on
  Whittle (frequency-domain) estimation, and a new
  `docs/upstreaming_candidates.md` identifying which modules do something
  no existing Python library does.
- 13 more example scripts translated and cross-verified against the
  original MATLAB source via Octave, including the `ects/` VARX/Kalman/
  Whittle cluster and the `rpb/` Black-Litterman/MVO target-matching
  set — tracker now at 30/149 cross-verified, 0 remaining untranslated
  in `rpb/`. Found and documented a genuine bug in the original
  `Examples/rpb/test_mvo3.m` along the way (missing `init_global` call
  silently breaks target-matching — see `docs/matlab_bugs_found.md`).
- Fixed a broken `mkdocs build --strict`, corrected the site title
  casing, and reorganized the nav (translation tracker moved into
  "Notes for translators").

## [0.1.0] - Initial release

Complete Python port of the MATLAB QuantToolBox library. See
`docs/migration_map.md` for the full file-by-file mapping from the
original MATLAB source.

### Included

- `dates` — Excel/date conversion, rebalancing calendars
- `stats` — distributions (incl. the GQF distribution family), moments,
  regression (OLS/ridge/lasso/robust/kernel/quantile)
- `backtest` — return/price conversion, drawdown, turnover, backtest
  simulation and reporting
- `optim` — proximal operators, projections, a consolidated QP solver
  (`solve_qp`), bisection
- `portfolio` — risk budgeting (unconstrained/box/general-constrained,
  VaR/ES, target-matching), mean-variance, tracking error,
  Black-Litterman
- `econometrics` — OLS/GMM/ML estimation, VAR/VARX, Kalman filter,
  Whittle estimation, ADF test
- `svm` — SVM classification/regression, primal and dual
- `spline` — cubic smoothing splines
- `maths` — numerical differentiation, GBM simulation, EWMA/momentum,
  Riccati/Lyapunov equation solvers
- `mixtures` — Gaussian mixture and jump-diffusion risk measures
- `linalg` — vec/vech/xpnd and special matrices
- `viz` — figure export

### Notes

- Consolidates ~900 original MATLAB files, with many near-duplicate
  solver variants merged into single, parameterized implementations
  (see `docs/migration_map.md` for specifics on `optim.quadprog.solve_qp`
  and `portfolio.risk_budgeting`, the two largest consolidations).
- A handful of genuine bugs in the original MATLAB source were found and
  fixed during porting (documented in `docs/migration_map.md`'s
  "Notes for translators" section), verified via Monte Carlo
  cross-checks, known analytical solutions, and agreement with
  scikit-learn/scipy reference implementations where applicable.

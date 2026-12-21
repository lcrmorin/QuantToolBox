# Individual upstream assessments — 2026-12-20

These are local contribution scopes and decisions, not submitted issues or PRs.
No external messages were sent. The [final integration probes](upstream-probes-final.json)
and [log](upstream-probes-final.log) pass after the Whittle controls fix, including
the weighted restricted spectral optimum at the now-effective default tolerance.
Earlier snapshots below are preserved. The [post-fix probes](upstream-probes-postfix.json)
were also rerun after OLS corrections and passed; the original probes remain separate evidence. The [functional comparison report](comparisons.md),
[raw benchmark results](comparisons.json), and [additional independent probes](upstream-probes.json)
are the evidence. Candidate hosts below do not imply maintainer interest or
acceptance. Published API capabilities were checked individually; no whole-ecosystem
absence claim is made from a search result.

## 1. Special matrices — reuse or documentation, not a new feature

**Decision: do not propose generic duplication, elimination or commutation matrices
as missing functionality.** statsmodels 0.14.6 already exports all three from
[`statsmodels.tsa.tsatools`](https://www.statsmodels.org/stable/_modules/statsmodels/tsa/tsatools.html).
Nine executed comparisons (dimensions 2, 3 and 4, including rectangular commutation)
are exactly equal to the toolbox implementations.

**Local proposal scope:** document how the toolbox's column-major and `vech`
conventions map to the existing host API. Any actual reuse should preserve the
public toolbox names and its alternate packing conventions. A future sparse or
matrix-free operator could be a separate feature only after identifying a consumer
and checking existing host implementations; no such feature was validated here.

**Acceptance:** `K vec(A)=vec(A.T)`, `D vech(S)=vec(S)`, `L vec(S)=vech(S)`, rectangular
shapes, invalid dimension handling and explicit packing-order tests. No timing
claim is needed to justify a documentation recipe. The old “cleanest new PR”
recommendation is superseded by this verified overlap.

## 2. Weighted/restricted Whittle — a scoped estimator discussion

**Decision: retain as a plausible interface contribution, not a ready wholesale
port.** The installed statsmodels 0.14.6 source and its public time-series index
showed no general weighted/restricted Whittle estimator; the reviewed arch API
lists time-domain volatility/mean models instead. That is a bounded assessment of
those versions, not proof no implementation exists elsewhere.
[statsmodels time-series index](https://www.statsmodels.org/stable/tsa.html),
[arch API index](https://arch.readthedocs.io/en/latest/api.html).

**Proposed discussion title:** “A spectral-density callback interface for weighted
Whittle estimation with explicit linear parameter restrictions.” The local API
already supplies a spectrum, optional spectrum Jacobian, observation weights and
`theta = RR @ gamma + r`. Choose one host and agree on Model/Results conventions,
frequency normalization, weight interpretation and free-parameter initialization
before an implementation proposal.

**Existing evidence:** a 256-observation fixed-seed constant-spectrum example,
with nonuniform weights and one fixed parameter, converges within 3.28e-8 of its
independent weighted closed-form optimum. This checks an identity; it does not
establish estimator efficiency or uncertainty coverage.

**Acceptance before upstream code:** constant spectrum and AR(1) identities;
finite-difference gradients under restrictions and nonuniform weights; PSD/domain
and empty-observation failure behavior; explicit weighted objective reporting;
scale-aware covariance conventions; fixed-seed bias/coverage study with Monte
Carlo uncertainty reported. Time-domain state-space estimates are useful comparators
but their likelihoods are not numerically identical by definition. The 14-point
HSF emissions example is not evidence for a new forecasting method.

## 3. Constrained risk budgeting — compatibility examples first

**Decision: no generic “add constrained risk parity” proposal.** Current
[`skfolio.optimization.RiskBudgeting`](https://skfolio.org/generated/skfolio.optimization.RiskBudgeting.html)
already documents risk budgets, weight bounds, linear constraints, extra CVXPY
constraints, transaction costs and several risk measures. Its public formulation
also documents convexity restrictions. These existing features overlap strongly
with the proposed contribution; matching names do not guarantee identical objectives.

**Local proposal scope:** prepare a small interoperability/oracle example mapping
covariance, asset order, returns frequency, budgets and binding constraints. Start
with diagonal-covariance analytic ERC, then a constrained three-asset case and an
infeasible case. This is a more credible contribution than copying a solver.

**Acceptance:** equal input conventions, objective/risk-contribution residuals,
maximum constraint violation and explicit failure status. Under binding constraints,
exact unconstrained risk-budget proportions need not remain attainable. If a distinct
signed-portfolio, nonstandard risk or target-matching use case remains, describe
that narrow gap separately with a counterexample and compatible host objective.
No skfolio installation or cross-library risk-budget benchmark was run here, so no
numerical parity or performance claim is made for that host.

## 4. Copula utilities — numerical Student-t CDF is the clearest narrow candidate

**Decision: a numerical Student-t CDF is a verified release-level gap in statsmodels
0.14.6.** Its [implementation](https://www.statsmodels.org/stable/_modules/statsmodels/distributions/copula/elliptical.html)
raises `NotImplementedError`; a direct probe confirms it. The toolbox Student-t PDF
matches that host at three interior points to 5.56e-16. The toolbox CDF already
delegates to SciPy numerical multivariate-t integration, so this is integration/API
work, not a new closed-form distribution result.

**Proposed discussion title:** “Implement StudentTCopula.cdf using the existing
SciPy multivariate-t CDF.” Check the current development branch and open work before
preparing an upstream patch. Decide how numerical accuracy, RNG control, argument
handling and scalar/batch shapes fit the host API.

**Acceptance:** exact copula corners/margins, finite probability bounds, monotonicity,
analytic bivariate center probability, dense finite interior grids and seeded
integration-error checks. Zero correlation of a finite-df t copula does not imply
independence. Do not copy tests that assume it does. Verify multidimensional shapes
and invalid correlation/df inputs independently.

Keep vectorized family parameters, numerical Spearman integration, named exotic
families and generic conditional-inversion simulation as separate proposals. Each
needs a concrete host use case and tests for support, singular components and
parameter limits; a batch of unrelated families is not automatically one suitable PR.

## 5. Restricted estimators — distinguish an interface preference from missing math

**Decision: use an adapter/recipe for simple restricted Gaussian regression.**
[`GLM.fit_constrained`](https://www.statsmodels.org/stable/generated/statsmodels.genmod.generalized_linear_model.GLM.fit_constrained.html)
already accepts linear equality constraints through design transformation. An
executed Gaussian example with `beta1=beta2` and `beta3=.25` matches the toolbox's
`RR @ gamma + r` fit: coefficient difference 4.45e-16, covariance difference
1.90e-19 and zero restriction residual. Independent transformed `lstsq` agrees to
1.12e-16. Arbitrary restriction reparameterization alone is not a new mathematical
capability.

**Local proposal scope:** document conversion between affine free parameters and
full-row-rank equality constraints, with standard errors lifted back to the full
parameter space. Keep GMM/ML/VARX restrictions, GLS weights and L1/L2-budget methods
as separate potential interfaces; ordinary penalized lasso/ridge already have mature
implementations. `stats.regression.ols` is the lightweight unrestricted helper;
the restriction interface lives in `econometrics.estimation.ols_estimation`.

**Acceptance before a generalized contribution:** rank-deficient/redundant and
inconsistent restrictions, zero/free/fixed parameter cases, weighted moments and
covariance scaling, empty/invalid observations, model-specific likelihood handling,
and equivalence to independent constrained solutions. Do not use the legacy OLS
normal-equation implementation as the numerical oracle: the current comparison
found a real rank-deficiency failure. That failure has since been corrected and
the separate post-fix comparison agrees exactly with independent fitted values on
the retained duplicated-column fixture.

## Disposition and dependencies

| Candidate | State | Concrete next step | Dependency |
|---|---|---|---|
| Special matrices | Existing host capability verified | Keep a convention-mapping recipe; withdraw generic missing-feature claim | Packing conventions and existing callers |
| Whittle | Local identity verified; host discussion draft | Select one host and settle normalization/weights/results contract | Synthetic coverage/robustness evidence before proposing estimator implementation |
| Constrained risk budgeting | Major host overlap verified | Build a narrowly scoped interoperability example when its consumer is identified | Matching optimization problem and input frequency; no new solver justified yet |
| Student-t copula CDF | Release gap verified; local proposal scope ready | Check host development state, then prepare a focused numerical CDF patch if still absent | Boundary, RNG and integration-accuracy contract |
| Restricted estimators | Gaussian overlap verified; broader interfaces conditional | Write a transformation recipe; separate actual GMM/ML/VARX/budget gaps | Rank/covariance and model-specific validation |

NumPy Financial PRs remain separately tracked in the canonical upstream todo; they
were not modified or revalidated by these comparisons. No production dependency or
solver backend was changed here. The benchmark scripts and their provenance remain
available for reviewers to reproduce or extend.

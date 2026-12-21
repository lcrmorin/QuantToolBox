# Numerical comparisons and library-reuse decisions — 2026-12-20

This is a measured assessment, not an automatic backend replacement. The
[JSON](comparisons.json) records the exact compared source-file hashes, Python and
dependency versions, fixed seed, correctness checks, all timing repetitions and
warnings. The measurements precede any OLS correction prompted by this review;
retain them as that snapshot's evidence. The package source was unchanged during
the measured run. Other agents' later work is not covered by these timings.

## Final integration check

The full comparison passed again after final OLS/ML integration and the Whittle
optimizer-control fix. See [final results](comparisons-final.json) and
[final log](comparisons-final.log). The strict OLS rank-safety check remained
enabled and source hashes stayed unchanged throughout the run. These artifacts
refresh functional checks and provenance; timings recorded during integration
are not used to replace the earlier isolated benchmark conclusions below.

## Corrected-code follow-up

The full comparison was rerun after the OLS fixes and objective-prose corrections,
with an explicit rank-safety acceptance check. All assertions passed in the
[post-fix results](comparisons-postfix.json) and [log](comparisons-postfix.log).
The duplicated-column fitted values now agree exactly with independent `lstsq` on
the retained fixture (previous maximum error 0.16533). Full-rank coefficients agree
with statsmodels to 3.34e-16 and covariance ratios are 1 to floating-point accuracy.
The implementation now makes unidentified coefficient inference unavailable;
normalization and failure behavior are deliberate compatibility changes documented
by the implementation agent.

The [upstream probes were rerun separately](upstream-probes-postfix.json): restricted
Gaussian coefficients agree with statsmodels to 4.45e-16 and covariance to 2.72e-19.
The five library comparisons, eight root cases, stateful-root check, three QP sizes
and host-capability probes all still pass. The original measurements below remain
historical; the post-fix JSON carries current per-file hashes and timings. To enforce
the added acceptance condition on future runs, pass `--require-ols-rank-safety`.
The [original comparison script](comparisons-pre-fix-script.py) is preserved byte for
byte with the script hash recorded in the pre-fix report.

## Reproduction and scope

From the package repository, with the comparison dependencies installed:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/benchmarks/compare_numerics.py --report /tmp/quanttoolbox-comparisons.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/benchmarks/check_upstream_candidates.py --report /tmp/quanttoolbox-upstream-probes.json
```

The scripts select this checkout explicitly. Comparison dependencies are NumPy,
SciPy (elementwise API requires 1.15+), pandas, CVXPY, qpsolvers, statsmodels,
scikit-learn and csaps, plus OSQP and CLARABEL. Measured versions include
SciPy 1.18.0, CVXPY 1.9.2, statsmodels 0.14.6 and scikit-learn 1.9.1.
The package still declares SciPy >=1.11, so unconditional use of the elementwise
namespace would raise its supported dependency floor.

Synthetic inputs use seed 20261220. Each timing has one warm-up followed by seven
repetitions (five for QPs/SVM); the JSON retains minimum/maximum as well as median.
OSQP's 210 pending `raise_error` default-change warnings are retained in the
report. Timings are local workload observations, not CI acceptance limits or
claims about every solver/model size. Imports and environment startup are excluded.

## Root finding: keep the current public contract

Eight cases cover broadcasting, exact endpoint roots, isolated invalid brackets,
nonfinite endpoints/interiors, an isolated undefined point, iteration exhaustion
and reversed bounds. Valid cases agree at an absolute bracket tolerance of 1e-10.
SciPy's richer status is useful, but a failed solve can retain a finite candidate
`x`: in the one-iteration case SciPy returns `x=1` with status -2 while this package
returns NaN. A compatible adapter must inspect `success` and mask failed elements.
The documented SciPy API provides broadcast roots and per-element statuses;
array vectorization is therefore not a new upstream capability.
[Primary API reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.elementwise.find_root.html).

The stateful test independently verifies that `bisection2`'s returned successful
states correspond to its returned roots and that a failed slot's final state uses
the original lower bound. SciPy's pure elementwise callable has no matching
auxiliary-state return contract. Keep that interface rather than assuming a
mechanical substitution is safe.

A deliberately noncontinuous function is informative but outside the root
continuity guarantee: `where(x == 1, NaN, x*x - 2)` makes the local method fail,
while SciPy 1.18.0 reports success at 1 with nonfinite `f_x`. The independent
residual recheck in [upstream-probes.json](upstream-probes.json) remains nonfinite.
Do not treat this as successful equation solving or claim a general SciPy defect
outside its documented assumptions. Guard nonfinite model evaluations explicitly
in any future adapter. No issue was posted externally.

Cheap quadratic-root timing, milliseconds per batched call:

| Independent roots | Current NumPy bisection | SciPy elementwise |
|---|---:|---:|
| 1 | 0.588 | 0.663 |
| 100 | 0.631 | 0.816 |
| 10000 | 3.132 | 3.457 |

On these cheap objectives, migration has no measured speed justification.
Expensive objectives and accelerators were not benchmarked. The elementwise API
was introduced in [SciPy 1.15](https://docs.scipy.org/doc/scipy-1.15.0/release/1.15.0-notes.html),
so retain the current API/fallback unless a consumer specifically needs the newer
status/array backend facilities.

## Repeated portfolio QPs: cache the structure when it really is fixed

Each dimension uses ten changing linear return vectors with a fixed dense positive
definite covariance, sum-to-one budget, long-only box and carbon-like inequality.
Every objective/method is checked against an independently solved CLARABEL problem
before timing. Maximum constraint violation is below 9e-16 and maximum objective
gap is below 4.5e-11 across the measured cases.

Times below are milliseconds for the whole ten-solve batch. Cached-cold reuses
CVXPY's parameterized canonical form while disabling solver warm starts;
cached-warm additionally reuses solver state. Direct qpsolvers/OSQP uses prebuilt
sparse matrices. Construction/formatting of reusable objects is excluded from
those steady-state rows, so this is not a one-off-solve speed claim.

| Assets | Rebuild current wrapper | Cached, cold solver | Cached, warm solver | Direct OSQP | Warm-cache speedup |
|---|---:|---:|---:|---:|---:|
| 10 | 25.58 | 8.72 | 5.82 | 4.07 | 4.40× |
| 50 | 34.03 | 14.86 | 11.65 | 9.38 | 2.92× |
| 100 | 68.90 | 41.96 | 29.95 | 36.63 | 2.30× |

Decision: preserve the general `solve_qp` interface. A separate reusable-problem
API is justified for fixed-matrix repeated solves, subject to tests for cache
invalidation, changing constraints, failure diagnostics and fallback behavior.
Direct OSQP is not a drop-in replacement for the existing arbitrary ridge/L1/
turnover expressions. No production backend was switched. Cache reuse follows
[CVXPY's documented parameterized-problem design](https://www.cvxpy.org/tutorial/dpp/index.html).

## Library reuse: compare semantics before replacing implementations

| Area | Measured agreement | Decision / compatibility boundary |
|---|---|---|
| OLS | Full-rank coefficients agree with statsmodels to 1.5e-15; normalized covariance to 9e-18. | Standard inference benefits from statsmodels/rank-aware least squares. The measured legacy covariance uses n-1 rather than n-p residual scaling (ratio 294/299 here). Avoid silently changing that contract. |
| Rank-deficient OLS | A duplicated regressor returns fitted values 0.16533 away from independent `lstsq`, despite no exception. | Correct the inverse-normal-equation implementation and explicitly handle unidentified inference. Exact [fixture](comparisons-ols-fixture.npz) is retained; the current docstring's pre-fix QR claim was inaccurate. |
| Penalized lasso | `alpha=lambda/n` matches sklearn to 7.2e-14; KKT residual is 1.3e-13. Using the unhalved-SSE prose gives a 0.01089 coefficient gap. | The implementation solves half-SSE plus lambda L1. sklearn is appropriate for the standard penalized case; retain budget constraints and path/iteration output semantics. |
| Unrestricted VAR(1) | No-trend coefficients agree to 2.8e-16 and covariance exactly in this example. | statsmodels must use `trend="n"`; it defaults to a constant. Keep arbitrary cross-equation restrictions/GLS and output conventions separate. |
| Linear hinge SVM | Labels agree 100%; objective gap 1.2e-7; decision scores differ by at most 6.9e-7. | Prefer sklearn for standalone classification; QP composition, hard-margin support and slack/dual result fields require separate adapters. |
| Splines | p=0, .5 and 1 match csaps to 5.4e-13; natural CubicSpline interpolation agrees to 2.3e-16 inside the knots. | Match natural boundary conditions, normalized weights and the p convention. Toolbox linear extrapolation differs substantially from SciPy's default cubic extrapolation. Correct the reversed objective prose. |

For this small workload, sklearn lasso is about 40× faster and SVC about 9× faster.
The local OLS/VAR/smoothing helpers are faster than their more feature-rich
comparators on these examples; therefore there is no evidence for a blanket
speed-based switch. These timing observations do not compare large/sparse workloads
or all inference features. The source/API references confirm the differing
[lasso objective](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html),
[VAR trend choice](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VAR.fit.html),
and [smoothing convention](https://csaps.readthedocs.io/en/latest/formulation.html).

The [upstream assessment](upstream.md) separates verified existing facilities,
plausible missing interfaces and local-only compatibility needs. Initial probe
logs are retained separately; they are not final package-test failures.

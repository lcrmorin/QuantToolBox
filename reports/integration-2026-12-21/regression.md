# Regression integration — 2026-12-21

## Changes

`ridge` and `ridge_tau_targeted` now reuse one NumPy SVD for the entire penalty
grid. They retain the coefficient/degree-of-freedom/complexity outputs, caller
grid order, one-value return shapes and the nearest-grid budget selection.
Zero penalty returns minimum-norm least squares for wide or redundant designs.
The rank cutoff matches the default least-squares convention. A zero-rank design
has zero coefficients, zero effective degrees of freedom and infinite complexity.
Relative budgets with a zero least-squares coefficient norm now raise a clear
error because that ratio is undefined. Negative/nonfinite penalties and malformed
data are rejected. Budget selection remains approximate and may lie above or below
the requested target; it is not an exact inequality-constrained optimizer.

`elastic_net_fit` is the general-use elastic-net API. For mixed penalties it uses
sklearn with `alpha=lambda_/n`, `l1_ratio=alpha`, no implicit intercept and no
automatic centering/scaling. Its objective is half-SSE plus
`lambda_*alpha*||beta||_1 + 0.5*lambda_*(1-alpha)*||beta||_2**2`. Zero penalty uses
minimum-norm least squares, the pure-ridge endpoint uses the shared SVD solver,
and the Lasso endpoint uses `lasso_fit`. The two direct endpoints need no sklearn
installation. Iteration exhaustion or a nonfinite library result raises an error.
The result includes coefficients, fitted values, residuals, objective, iterations
and an unnormalised dual gap; direct endpoints use zero iterations/gap.

The sklearn Lasso path now uses the public `sklearn.linear_model.lasso_path`
routine. It reuses solutions across distinct positive penalties in decreasing
order, restores the requested order and duplicates, and solves zero penalties
separately by least squares. Any nonconvergent point fails the path. On a
non-unique problem, warm starts may choose different coefficients with equivalent
predictions/objective. The default teaching backend remains `ccd`.

The named `lasso_ccd`, `lasso_admm`, `lasso_tau_constrained`, `elastic_net_ccd`
algorithms and existing Lasso result structures are unchanged. This distinction
preserves teaching iterates and the existing norm-budget interface.

## Validation

- **94 focused tests passed on each of two profiles**, including 58 new cases:
  Python 3.12/current dependencies and Python 3.10/exact supported minimums.
  Every command explicitly selected this checkout with `PYTHONPATH`.
- Independent tests cover closed-form orthogonal elastic-net solutions, KKT
  conditions with duplicate/zero columns, wide designs, augmented least-squares
  ridge references, sklearn ridge parity, effective-df hat matrices, grid order,
  exact duplicates, zero/empty boundaries and convergence failures.
- Ruff and mypy passed. The [validation receipt](regression-validation.json)
  records source hashes and unchanged teaching-function syntax trees.
- The [guided regression page](regression-examples-final.json) and
  [standalone elastic-net example](regression-elasticnet-example.json) executed
  successfully. The guide now plots the continuous ridge-to-Lasso mixing path;
  its new figure was visually inspected. Existing guided figures were regenerated
  from the displayed code. The scoring module was added to the API reference.

The full package/notebook integration results are recorded separately by the
release-level validation; this report is scoped to the regression changes.

## Performance and limits

The [benchmark script](regression_benchmark.py) compares the previous ridge
implementation at `762ca07` with the SVD implementation, and separate general
Lasso fits with the new path. It uses fixed data, single-thread BLAS, five paired
repeats after one warm-up, and includes public-call validation/setup. Imports are
cached. These are shared-host measurements, not universal speed guarantees.

| Workload | Current profile | Minimum profile |
|---|---:|---:|
| Ridge, 80 penalties, 300 observations and 20 predictors | 5.96 times faster | 6.05 times faster |
| Ridge budget search, default 10,000-penalty grid | 70.46 times faster | 104.51 times faster |
| Lasso path, 120 observations and 12 predictors | 15.08 times faster | 10.18 times faster |
| Lasso path, 600 observations and 50 correlated predictors | 2.55 times faster | 2.61 times faster |

A **single ridge fit is slower**: about 0.21–0.23 ms with SVD versus 0.046–0.056 ms
with the old inverse-based calculation on this 300-by-20 design. The change
prioritizes stability and efficient grid reuse; it does not claim a speedup for
every call. Ridge coefficient differences in the benchmark are below 4.5e-15.
The Lasso paths include unsorted penalties, duplicates and zero; prediction
differences from independent fits are below 1.14e-7 and objective differences
below 1.14e-12 at the default 1e-8 tolerance.

Detailed timings, versions and source hashes:
[current profile](regression-benchmark-current.json),
[minimum profile](regression-benchmark-minimum.json).

The library conventions used here are documented in
[sklearn ElasticNet](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html),
[Lasso paths](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.lasso_path.html),
and [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html).

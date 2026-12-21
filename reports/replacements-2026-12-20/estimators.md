# General estimators and teaching algorithms — 2026-12-20

## Implemented boundary

- `lasso_fit(y, x, lambda_, *, tol=1e-8, max_iter=10000)` delegates positive
  penalties to scikit-learn `Lasso`, with `alpha=lambda_/n`, no intercept and
  no automatic scaling. It returns coefficients, fitted values, residuals,
  objective, iteration count and dual gap. Objective and dual gap both use
  the toolbox's half-SSE plus lambda-L1 units. Zero penalty uses NumPy's
  minimum-norm `lstsq`, including rank-deficient designs.
- `lasso_regularization_path(..., backend="sklearn")` uses that fitter while
  preserving input grid order, duplicate penalties, the zero boundary and
  existing path summaries. The compatibility default remains `backend="ccd"`.
- `svm_classification(y, x, c=1, *, tol=1e-8, max_iter=100000)` uses linear
  `SVC` for ordinary binary soft-hinge classification. Labels are -1/+1,
  the intercept is free, and `c` multiplies summed hinge losses. The result
  preserves toolbox coefficient/slack units and the legacy squared-half-margin
  field. Full-length nonnegative dual coefficients and all support-row indices
  are returned, including observations at the box bound.
- These adapters import scikit-learn lazily and explain installation of the
  `sklearn` extra when absent. Nonconvergence is an exception, not an apparently
  successful result. Nonfinite inputs, mismatched shapes and invalid controls
  are rejected explicitly.

The named `lasso_ccd`, `lasso_admm`, `elastic_net_ccd`, and four primal/dual SVM
algorithms retain their implementations and return contracts. Elastic-net
objective prose now states the actual half-SSE and half-L2 factors. The separate
L1-budget solver remains local. Hard-margin, squared-hinge and regression SVM
cases have not been delegated. The dedicated notebook work is tracked separately.

## Validation

The four targeted test files (existing Lasso/SVM tests plus
`test_lasso_library.py` and `test_library_classifier.py`) passed:

- Python 3.12: **63 passed** (scikit-learn 1.9.1).
- Python 3.10: **56 passed, 7 skipped** because this older environment lacks
  optional scikit-learn. Missing-dependency handling still ran. This is not
  evidence of positive-backend execution on Python 3.10 by that older
  environment.

The integration owner's corrected minimum-dependency run subsequently passed
**167 targeted tests**, including both adapters on Python 3.10 with
scikit-learn 1.4.2, CVXPY 1.6 and SciPy 1.15. See the retained
[minimum-profile log](minimum-corrected-targeted.log). This supplements the
older Python 3.10 environment's optional-dependency skips.

Tests include the analytic orthogonal Lasso solution, independent KKT checks
with duplicate/zero columns, exact zero-penalty behavior, order-preserving paths,
iteration exhaustion, and a linear SVM objective/KKT comparison to the separate
CVXPY primal formulation. The all-support-at-bound/zero-normal SVM case returns
finite coefficients and slacks, and an infinite geometric margin without a
divide-by-zero warning. Ruff and mypy passed for the two changed source files.

Both guided pages executed and their figures were regenerated. The initial
regression run recorded only Matplotlib's first-use font-cache message; that
report is preserved. The final regression run follows its title update.
The new Lasso path and updated SVM soft-margin panels were visually inspected.

- [Machine-readable checks and source hashes](estimators-validation.json)
- [Initial regression guide run](regression-guide.json)
- [Final regression guide run](regression-guide-final.json)
- [SVM guide run](svm-guide.json)

The general-use documentation calls the new backends explicitly. Existing
hard-margin examples continue to show the named teaching formulation. No
ElasticNet or SVR replacement is claimed, and no new speed claim is made.
Earlier timing evidence remains in the separate follow-up report.

Primary API contracts consulted:
[scikit-learn Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
and [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html).

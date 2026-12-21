# OLS model diagnostics — 2026-12-20

A final independent review found that `ols_estimation` always calculated its
omnibus F-statistic as though the free design included an intercept. Its
uncentered adjusted R-squared also used a centered baseline denominator.
This follow-up corrects those diagnostics without changing the stable fitting
or covariance computation introduced earlier.

## Independent reproduction

The weighted, no-intercept fixture has 25 observations and predictors `z` and
`z**2`, with a nonzero response mean. [Before correction](ols-diagnostics-before.json),
F was **126.7665997265** instead of the statsmodels WLS reference
**225.2747457998**; adjusted uncentered R-squared was **0.9493189193** instead
of **0.9472072076**. [After correction](ols-diagnostics-after.json), F agrees
within floating-point roundoff, and adjusted R-squared agrees exactly.

## Defined comparisons

- A free intercept is detected by projecting `sqrt(weights) * ones` onto the
  effective square-root-weighted design's SVD column space. This handles
  implicit constants made from multiple nonconstant columns, and restrictions
  that remove a raw design's intercept. Only observed positive-weight rows count.
- `r_squared` and `r_squared_adj` remain explicitly uncentered, using total
  response sum of squares and baseline degrees of freedom `n_valid`.
  The centered pair uses the weighted response mean and `n_valid - 1`.
- For unrestricted and homogeneous-restriction fits, an intercept gives an
  intercept-only F-test baseline and `n_free - 1` model degrees of freedom.
  Without an intercept the baseline is zero response and the model degrees
  of freedom are `n_free`.
- A declared nonzero affine offset conservatively leaves F and its p-value
  unavailable. No comparison null is inferred from that offset. Intercept-only,
  all-fixed and zero-baseline-variation cases likewise have no omnibus test.
- Result fields `has_intercept`, `df_model` and `f_test_available` make the
  choice inspectable; backwards-compatible defaults preserve prior dataclass
  construction. `has_intercept` refers to a free constant direction, not a
  constant coefficient fixed by a nonzero affine offset.

## Validation and scope

- [Python 3.12](ols-diagnostics-py312.log): **46 passed**.
- [Python 3.10](ols-diagnostics-py310.log): **46 passed**.
- The scope includes **13 new independent diagnostic cases** plus existing
  OLS reliability and estimator tests. References cover weighted/unweighted,
  explicit/implicit/absent intercepts, near-constant predictors, homogeneous
  restrictions, affine-offset unavailability, dropped/zero-weight rows and
  degenerate omnibus comparisons.
- Ruff and mypy passed. GMM, ML and all helpers following `ols_estimation`
  are byte-identical to their pre-diagnostic source.
- [Final changed-file hashes](ols-diagnostics-files.json) identify this checked
  state. The earlier fit-correction logs and source hashes remain separate
  interim evidence in [regression compatibility](regression-compatibility.md).
- The guided regression page explains the baseline/availability contract;
  its executable blocks and printed numbers remain unchanged. The parent
  audit runs the final full package/notebook integration.

No release, external post or unrelated code change was made.

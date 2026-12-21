# Stable OLS and objective conventions — 2026-12-20

The library-comparison work exposed a silent least-squares failure caused by
inverting normal equations. This follow-up corrects the two OLS fitting paths;
it does not switch regression or spline algorithms to another package.

## Evidence and corrected behavior

- `stats.regression.ols`: the saved duplicate-column comparison fixture previously
  produced predictions differing by **0.1653300246** from `numpy.linalg.lstsq`.
  The corrected minimum-norm fit has **zero difference** on that fixture.
- `econometrics.ols_estimation`: an independent 50-row, three-column nearly
  collinear full-rank design differed from pivoted QR by **0.9990206194** and
  emitted an invalid-standard-error warning. The corrected prediction difference
  is **4.55e-13**, with finite standard errors.
- See [original near-collinearity evidence](econometrics-ols-near-before.json),
  [corrected comparisons](ols-after.json), and the separate before/after library
  comparison reports. The exact duplicate fixture raised a singular-matrix error
  in the econometrics API; the new error explicitly identifies the unsupported
  free-parameter design rather than pretending to return an identified fit.

## Statistical contracts

The original MATLAB `regOLS.m` and its previous Python port used the sample
standard deviation of residuals: centered residuals with divisor `n_valid - 1`.
That is not the usual homoskedastic OLS variance estimate when estimating several
coefficients, and is also unsuitable for a model without an intercept.

`stats.regression.ols` now uses `lstsq` and
`SSE / (n_valid - rank)` for residual variance. For full-column-rank designs,
coefficient covariance uses the usual residual degrees of freedom and a stable
SVD inverse factor. Rank-deficient fits return minimum-norm coefficients and
predictions, but NaN coefficient covariance/standard errors because the original
coefficients are not separately identified. Saturated fits have unavailable
variance/inference. `nobs` still counts original rows; `nobs_valid`, `rank` and
`df_residual` are added with defaults preserving existing dataclass construction.
NaN rows retain their positions in the returned residual vector. Empty samples,
invalid shapes and infinite observations fail explicitly.

`econometrics.ols_estimation` now solves the square-root-weighted free design
`X @ RR`, with offset `X @ r`, using least squares. Its existing full-rank
weighted `SSE / (n_valid - n_free)` normalization is retained; covariance is
formed from an SVD and mapped through RR. Zero-weight and NaN-data rows are
excluded from estimation and degrees of freedom. Negative/nonfinite weights,
unidentified free parameters and nonpositive residual degrees of freedom fail
explicitly. A zero-column RR can represent fully fixed coefficients.
The initial fit correction retained the old R-squared/F-statistic conventions.
A subsequent independent review found incorrect no-intercept diagnostics; the
[diagnostic follow-up](ols-diagnostics.md) now records corrected centered versus
uncentered baselines, free-intercept detection and explicitly unavailable
omnibus tests for nonzero affine offsets. Undefined constant-response or
zero-model-degree cases return NaN.

GMM, ML and all helpers following `ols_estimation` were verified byte-identical
to the preserved pre-change source. This work does not introduce robust or
heteroskedastic covariance into either OLS entry point.

## Objective documentation

- Penalized lasso is `0.5 * SSE + lambda * L1`; comparison with scikit-learn
  requires `alpha = lambda / n_samples` and matching intercept/preprocessing.
  Only its prose changed.
- Smoothing splines minimize `p * weighted_SSE + (1-p) * roughness`, with weights
  normalized to mean one. This matches the already-correct implementation and
  its endpoint behavior. Only its prose changed.

## Initial fit-correction verification (interim)

- [Python 3.12](ols-py312.log): **57 passed** across the existing OLS/estimation
  tests and **26 new regression cases**.
- [Python 3.10](ols-py310.log): **57 passed** over the same scope.
- [Archived-source check](ols-before-regressions.log): **24 new cases fail** and
  2 ordinary neighboring cases already pass against the preserved source.
- Independent references include analytic duplicate-column solutions, SciPy
  pivoted QR, statsmodels OLS/WLS covariance, affine restriction mapping, and
  excluded-row degrees of freedom. Full and restricted fits have separate tests.
- Ruff and mypy passed for the changed source/test scope; mypy checked five
  source files including the calendar module.
- [Changed-file hashes](regression-compatibility-files.json) identify this
  initial tested source/tests. The diagnostic follow-up has separate final
  source hashes and checks; package-wide integration is recorded by the parent
  follow-up audit. These initial logs remain preserved rather than overwritten.

No existing tests were removed. The covariance normalization and zero-weight
handling are intentional public behavior changes and must be included in the
next release notes. No commit, release or external post was made.

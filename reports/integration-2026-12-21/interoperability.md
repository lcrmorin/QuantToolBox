# Standard-library interoperability — 2026-12-21

Added a runnable [interoperability guide](../../docs/library_interoperability.md)
and independent comparisons. Existing VAR, rolling-statistics and EWMA package
implementations are unchanged. No notebook or dataset was modified.

## Decisions

- **Ordinary VAR:** use statsmodels directly for forecasting and diagnostics.
  Coefficients, residuals and LS/ML covariance agree after explicitly matching
  deterministic terms, row filtering and array packing. Keep the existing toolbox
  API for affine restrictions and its custom result conventions; passing these
  unrestricted cases does not validate a replacement of restricted VARX.
- **Rolling statistics:** publish exact pandas equivalents for the standard
  modes, but retain current APIs. Their `n_lags + 1` window, delayed initial
  output, pairwise missingness, and price-return output alignment are compatibility
  choices. The within-window return mode needs separate treatment.
- **EWMA:** publish a pandas recursion that reproduces the annualized mean and
  raw second moment. A separate zero-seeded illustration demonstrates causality.
  Full-sample volatility initialization changes earlier results when later prices
  change; merely changing the backend would retain that dependence. No legacy
  initialization was silently replaced.
- **Regression pipelines:** use native sklearn preprocessing and cross-validation.
  Match the toolbox fit through training-only scaling, centered responses and
  `lambda_ = n_train * sklearn_alpha`. Keep teaching algorithms independent.

## Validation

The focused suite has **35 passing cases on both profiles**:

| Area | Cases |
|---|---:|
| VAR orders 0, 1, 2 and 4; no/constant/linear trend; joint missing rows and rejection | 16 |
| Rolling window lengths, early rows, paired missingness, price-return alignment and within-window gaps | 13 |
| EWMA recursion, annualization and prefix invariance | 3 |
| Pipeline predictions and training-only preprocessing within time-series folds | 2 |
| Executing all seven guide blocks in documented order | 1 |

[Current-profile log](interoperability-current.log),
[minimum-profile log](interoperability-minimum.log),
[current JUnit record](interoperability-current.xml), and
[minimum JUnit record](interoperability-minimum.xml) retain the results.

The page also ran separately in both environments, with no captured stderr:
[current](interoperability-page-current.json) and
[minimum](interoperability-page-minimum.json). Those records contain package-file
hashes, the selected source directory, dependency versions and page hash.
Maximum differences in the displayed examples were approximately:

- pipeline predictions: `1.1e-14`;
- VAR coefficients: `5.4e-16`;
- rolling standard deviations: `3.4e-16`;
- EWMA root second moment: `8.4e-17`.

The tests used explicit `PYTHONPATH` pointing to the current source checkout in
both profiles; no environment was reinstalled. The minimum profile used Python
3.10, NumPy 1.26, pandas 2.2.2, statsmodels 0.14.5 and sklearn 1.4.2. The current
profile used Python 3.12, NumPy 2.3.5, pandas 3.0.5, statsmodels 0.14.6 and sklearn
1.9.1. Writable NumPy copies are requested explicitly for pandas result masking,
so the recipes also work with pandas copy-on-write behavior.

The EWMA figure was generated from the page's own code and visually checked.
The synthetic prediction error in the example is an execution result, not an
empirical forecasting claim. This comparison does not change library dependencies
or introduce another estimator interface.

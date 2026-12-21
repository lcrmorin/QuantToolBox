# Standard-statistics replacements — 2026-12-21

This continues library integration after package commit `e93ff12`. It does not
publish 0.4.0, change teaching algorithms or start a research experiment.

## Implemented

- **Inverse Gaussian:** CDF and PDF delegate to SciPy with shape `mu/lam` and
  scale `lam`. The old CDF returned NaN for `mu=1, lam=1000` because its exponential
  product overflowed; the backend returns finite monotone probabilities. Support
  boundaries, parameter broadcasting and scalar-shaped outputs are covered.
- **Lognormal:** CDF uses the normal probability in log coordinates; PDF now
  uses SciPy's normal log-density and the log-transform Jacobian. Nonpositive
  observations return zero for valid parameters. This deliberately avoids
  constructing `exp(mu)`, which would lose valid finite log-locations such as
  ±1000. This is normal-kernel reuse, not a direct `lognorm` scale adapter.
- **Sample moments:** skewness and raw kurtosis delegate to SciPy with `bias=True`,
  column-wise NaN omission and `fisher=False` for kurtosis. Centering first avoids
  treating a nonconstant sample as constant solely because of its large location.
  Constant, empty and infinite-valued columns retain undefined moments.
- **Rolling volatility:** pandas computes sample standard deviations. The adapter
  preserves `n_lags+1` inclusive windows, initial missing rows, the observation
  threshold and price-return output shape. Infinities invalidate their windows;
  shifting and extreme-scale normalization prevent avoidable numerical overflow
  or underflow. Invalid lag counts now raise `ValueError` explicitly.

## Retained after comparison

Rolling correlation remains local. For `x=1e9+arange(12)` and
`y=2e9+2*arange(12)`, exact five-row correlations are one. Both tested pandas
versions returned zeros and −64, while the toolbox retained one to roundoff.
The recorded result is in each benchmark receipt. The within-window return mode
also retains its paired-price-gap convention. No pandas correlation switch or
automatic fallback is introduced.

The bivariate normal density retains its elementwise-broadcast formula; a general
SciPy multivariate call does not directly accept changing covariance parameters
at every grid point. Robust regression, kernel methods, mixture estimation and
Kalman filtering remain separate comparison candidates. Their loss, bandwidth,
initialization and result contracts are not replaced in this batch.

## Evidence

| Check | Result | Record |
|---|---|---|
| Full tests, current dependencies, Python 3.12 | 1,427 passed; 95.26% line coverage | [test log](tests-current.log), [coverage](coverage-current.json) |
| Full tests, minimum dependencies, Python 3.10 | 1,427 passed; 95.26% line coverage | [test log](tests-minimum.log), [coverage](coverage-minimum.json) |
| Worked examples | 96 passed; no captured stderr | [report](examples.json) |
| Documentation | Strict build passed | [log](docs-build.log) |
| Types and style | Mypy and Ruff passed | [mypy log](mypy.log) |
| Installed distributions | 79 source files verified; 78 installed submodules imported outside the checkout | [receipt](installed-artifact.json) |
| Unpacked source distribution | 82 artifact, interoperability and statistics tests passed | [log](sdist-tests.log) |
| Companion notebooks | 72 passed; 949 cells executed; 435 PNG figures; no captured notebook stderr | [audit](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/standard-statistics-2026-12-21/summary.md) |

The minimum profile retains 1,305 existing CVXPY/OSQP warnings. No numerical
source changed after the recorded full tests and notebook run began.

The new test file adds **44 cases**, including independent distribution
normalization and moment integrals, concentrated inverse-Gaussian quadrature,
analytical standardized moments, long-double window references, invalid support
and missingness, extreme scales, and the correlation invariance check.

The [source manifest](tested-source-manifest.json) identifies the frozen numerical
implementation. Full-suite, example, artifact and notebook results are recorded
in the [validation summary](validation-summary.json). The
[notebook report](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/standard-statistics-2026-12-21/summary.md)
records actual kernel environments, source hashes and input preservation.

The [interoperability guide](../../docs/library_interoperability.md) now contains
eight executable blocks and a density/CDF plot explaining inverse-Gaussian
concentration. Its current/minimum receipts are
[current](interoperability-current.json) and [minimum](interoperability-minimum.json).
The plot was visually inspected after rendering from the guide's code.

## Measured performance

The [benchmark](benchmark.py) uses 6,000 rows, four columns and 61-row windows.
It includes DataFrame construction, conversion, shifting, scale checks, masking
and output creation. Imports are cached; five paired repeats follow warm-up.
The final current and minimum profiles ran sequentially before the full suite.
Earlier exploratory receipts remain separate.

| Workload | Current dependencies | Minimum dependencies |
|---|---:|---:|
| Returns | 136.4 times faster | 148.4 times faster |
| Returns with missing observations | 142.3 times faster | 161.4 times faster |
| Prices converted to returns | 132.3 times faster | 157.0 times faster |

The maximum absolute difference from the previous window implementation was below
`8e-17` on these workloads. These shared-host measurements are workload-specific;
no speedup is claimed for sample moments, distributions or very small arrays.
Receipts: [current](benchmark-current-final.json), [minimum](benchmark-minimum-final.json).

## References and limits

- [SciPy inverse Gaussian](https://docs.scipy.org/doc/scipy-1.15.0/reference/generated/scipy.stats.invgauss.html): mean/shape mapping.
- [SciPy lognormal](https://docs.scipy.org/doc/scipy-1.15.0/reference/generated/scipy.stats.lognorm.html): normal log-variable convention.
- [SciPy skewness](https://docs.scipy.org/doc/scipy-1.15.0/reference/generated/scipy.stats.skew.html) and [kurtosis](https://docs.scipy.org/doc/scipy-1.15.0/reference/generated/scipy.stats.kurtosis.html): bias, NaN and raw/excess conventions.

Invalid distribution parameters follow the SciPy NaN convention; warning behavior
is not a compatibility guarantee. Existing notebook warning filters and empirical
data limitations remain disclosed. Package validation does not establish independent
reproduction of proprietary data or imported empirical results.

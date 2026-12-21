# Whittle optimizer controls

`whittle_estimation` now honors `EstimationConfig.tol` and `max_iters`.
Previously the configuration object was constructed but never used, so SciPy's
BFGS defaults decided both controls. The fix passes `tol` as BFGS `gtol` and
`max_iters` as `maxiter`, including through both model wrappers. Only `bfgs`
(case-insensitive) is supported; other algorithm names raise `ValueError` instead
of silently invoking BFGS. Tolerance must be a finite positive real number and
the iteration budget a positive integer; booleans are rejected.

The tolerance is the gradient norm of the **weighted total** negative log
likelihood in free parameters, not a change-in-parameters threshold or an
unweighted per-observation tolerance. The default norm is the maximum absolute
gradient component. SciPy notes that numerical differentiation may be unable to
satisfy a tight gradient tolerance; failed convergence is retained without
retrying at a looser tolerance. [SciPy BFGS documentation](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-bfgs.html).

The spectral likelihood, gradients, restrictions and covariance formulas are
unchanged by this patch. Existing uncommitted weighted-gradient and parameter-sign
corrections were preserved. The module description no longer promises that
BFGS and scoring necessarily converge to the same optimum. This patch does not
add support for scoring or make a failed fit statistically valid.

## Focused tests

Both environments passed **42 tests**, including 29 new parameterized cases:

| Environment | NumPy / SciPy | Result |
| --- | --- | --- |
| Python 3.12.2 | 2.3.5 / 1.18.0 | [42 passed](whittle-controls-py312.log) |
| Python 3.10.21 | 2.2.6 / 1.15.3 | [42 passed](whittle-controls-py310.log) |

Tests use an independently derived weighted constant-spectrum optimum. A
one-iteration budget stops unsuccessfully far from that optimum; a sufficient
budget recovers it and improves the independently evaluated objective. Loose
and tight tolerances stop at different points whose analytic gradients satisfy
the respective thresholds. Both analytical and numerical derivative paths,
wrapper propagation, supported BFGS spelling, NumPy scalar controls and invalid
controls are covered. These tests exercise optimizer behavior, not mocked
argument forwarding. Ruff check and formatting also pass for the changed
package module and new tests.

The first Python 3.10 launch omitted `PYTHONPATH=src` and failed during import;
[that launch log](whittle-controls-py310-initial-collection.log) is retained.
The corrected launch passed without modifying dependencies.

## Teaching and forecast compatibility

The [Python 3.12 fit probe](whittle-controls-py312.json) and
[Python 3.10 fit probe](whittle-controls-py310.json) give the same counts:

| Configuration | Teaching 14-point fit | Successful pilot starts | Usable forecast origins |
| --- | --- | --- | --- |
| Before this patch, implicit SciPy controls | converged | 44 / 44 | 22 / 22 |
| Corrected default: `tol=1e-8`, `max_iters=1000` | converged | 32 / 44 | 22 / 22 |
| Planned pilot controls: `tol=1e-6`, `max_iters=600` | converged | 44 / 44 | 22 / 22 |

The teaching fit uses the existing 2007–2020 series from
`09e_emission_trend_forecasting.ipynb`, with the original starting vector of
three ones. At the corrected default it estimates approximately
`[4.00e-12, 1.43e-11, 1.3696106503]`, with total log likelihood
`-20.801580429239912`. This is a retrospective, very small-sample calibration,
not a forecast validation.

The forecast compatibility probe refits exactly the pilot's two fixed starts
at its 22 frozen World emissions origins (2000–2021). It does not recompute
forecast errors or interval coverage, and does not change the notebook,
research script or research outputs. At `tol=1e-8`, the 12 unsuccessful starts
remain unsuccessful; the second start provides an acceptable optimizer result
at each origin. With the intended `tol=1e-6`, the largest absolute parameter
change from the pre-patch fit is `9.74e-8`, and the largest objective change is
`6.12e-13`. These settings preceded this control fix; they were not selected
by forecasting accuracy. Root integration owns the final full pilot rerun.

## Reproduction and evidence

From the QuantToolBox root, substitute either Python environment above:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  /tmp/hsf-fix-env/bin/python -m pytest --no-cov \
  tests/econometrics/test_whittle.py tests/econometrics/test_whittle_controls.py
```

The [fit-probe script](whittle-controls-probe.py) reads the original spreadsheet
with pandas/openpyxl and compares the current module with the preserved
[pre-control source snapshot](whittle-controls-before.py). Give it a new JSON
output path to avoid replacing saved evidence. Alternatively, supply
[the extracted pilot series](whittle-controls-series.json) as a second argument;
the probe verifies its original-spreadsheet SHA-256. The Python 3.10 environment
lacks optional openpyxl, so its successful probe used those exact extracted
values. Each JSON records environment versions and both source hashes. Runs
used single-thread numerical-library settings shown above. The original
comparison and upstream reports remain historical evidence and were not
replaced by these runs.

The full numerical comparison and upstream functional probes also passed after
this change, saved separately as [final comparison results](comparisons-final.json)
and [final upstream results](upstream-probes-final.json). The portable fit probe
was rerun from its saved location and reproduced the Python 3.12 evidence exactly.

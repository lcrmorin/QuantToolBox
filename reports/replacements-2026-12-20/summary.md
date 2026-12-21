# Package replacements and teaching notebooks — 2026-12-20

All four approved workstreams were validated locally on 2026-12-20. This report
accompanies their 2026-12-21 main-branch publication; no PyPI release is created. The
[current replacement tracker](../../docs/library_alternatives.md#current-implementation-status)
distinguishes implemented delegation from comparisons and deferred work.

## What changed

1. **Compatibility and tracking.** Corrected the SciPy import requirement and
   incompatible older CVXPY combination; updated pandas, statsmodels and sklearn
   floors for supported NumPy/SciPy combinations. NumPy 1.26 remains supported.
   Benchmark-only qpsolvers is an extra. CI includes a minimum-dependency profile,
   the optional backend tests and Python 3.13. See [compatibility](compatibility.md).
2. **Notebook delegation and splines.** Ordinary least-squares calculations use
   `lstsq`; dose-response and row-wise packed-matrix helpers delegate to the
   package. Two spline helpers now use genuine csaps p semantics, retaining raw
   data and fitted-domain masks. The largest observed smoothed tracking-error
   change is 32.70 basis points, disclosed in the lessons and comparison figures.
   The IRR root policy and DICE unit/timestep conventions remain local.
3. **General estimators and teaching.** New optional sklearn-backed `lasso_fit`
   and `svm_classification` support ordinary penalized Lasso and linear soft-hinge
   classification. The Lasso path accepts `backend="sklearn"`; compatibility
   default remains CCD. Eight existing named CCD/ADMM/primal/dual algorithm bodies
   are unchanged. Dedicated notebook **15b** teaches Lasso iterations and
   **15d** teaches SVM margins/duality, with plots and library comparisons.
   See [estimator evidence](estimators.md) and
   [notebook evidence](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/replacements-2026-12-20/notebook-changes.md).
4. **QP reuse and contained delegation.** `ReusableQP` caches a fixed-structure
   CVXPY problem, checks feasibility independently, rejects invalid updates and
   recovers after failure. The checked repeated workloads improved by 2.17–3.91×;
   these timings exclude first compilation. Cross-review caught and fixed a
   negative-curvature acceptance issue. Commutation, duplication and elimination
   matrices now use statsmodels with explicit column-wise conventions. Ordinary
   VAR remains local: one parity case does not justify a second result-conversion
   path alongside restricted VARX. See [QP evidence](qp.md).

## Final checks

| Check | Result |
|---|---|
| Python 3.12, current environment | 1,236 passed; no skips |
| Python 3.10, exact minimum profile | 1,236 passed; no skips |
| Added regression cases | 106 |
| Statement coverage | 94.92% (6,508 / 6,856) |
| Package examples | 96 / 96 passed |
| Full teaching collection | 72 / 72 passed; 949 code cells; 435 PNG figures |
| Notebook execution/error-preservation tests | 13 passed |
| Ruff / mypy / strict documentation build | Passed; 78 source files checked by mypy |
| Wheel/sdist and installed-package checks | Passed outside source checkout; all 78 Python files and `py.typed` verified |

[Machine-readable summary](validation-summary.json),
[tested source/test/config hashes](tested-package-manifest.json),
[Python 3.12 log](tests-py312.log),
[minimum-profile log](tests-minimum-py310.log),
[examples](examples.json),
[notebook audit](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/replacements-2026-12-20/all-notebooks.json),
and [installed artifact evidence](installed-artifact.json) retain the details.
Local development wheel/sdist copies are retained outside the published file
set. Their hashes remain in the artifact evidence; they are not release assets.

Three example processes emitted only Matplotlib font-cache setup notices.
The minimum suite retains 50 upstream/expected warnings: 47 OSQP option
notices through CVXPY 1.6, one Matplotlib/pyparsing notice, one warning during a
deliberately infeasible QP recovery test and one SLSQP bound-clipping notice.
No notebook has an error output or captured stderr. Existing notebook warning
filters remain; kernel TCP startup notices are separately retained in the
controller log.

## Preserved evidence and limits

The initial incompatible-dependency run and the first minimum-suite Whittle
failure remain saved. The latter stopped with an accurate estimate just outside
its default gradient threshold. Its parameter-recovery test now sets an explicit
1e-6 tolerance and checks the score independently; production convergence
reporting is unchanged. See [the diagnosis](whittle-minimum-compatibility.md).
Blocked local-kernel attempts and earlier targeted runs are also preserved.

The 64 other notebook cell sources, all 166 data files, and the pre-existing
package example-index edit remain unchanged. Baseline copies of 277 files are
indexed at
`/var/folders/lq/8xd90y0903s8dnqfzvk2d9c40000gn/T/hsf-replacements-20261220-to_30z0j/manifest.json`.
Earlier recovery directories and research outputs were not altered.

Package source hash:
`93bbcf4d69dd3c7656ed508f9a15d6b4b17a26b57c76d718af6a325ae73666ab`.
All 72 notebook kernels verified that source. Review/commit selection, a release
version, and CI execution on Python 3.11/3.13 remain release gates. Reusable QPs
require fixed matrices, penalties and finite-bound positions; broader VAR,
ElasticNet/SVR and specialized estimator replacements remain separate decisions.

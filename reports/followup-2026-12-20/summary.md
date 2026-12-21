# Toolbox follow-up — 2026-12-20

All nine requested areas have a recorded disposition. Package changes are local
and tested; teaching changes and research pilots are separate deliverables. This
work does not create a release, submit upstream proposals, commit or push.

## Requested work and results

| Area | Completed work | Decision or remaining boundary |
|---|---|---|
| Projection reliability | Corrected Dykstra acceptance, independent feasibility/nearest-point oracles, explicit failure propagation to risk budgeting; 41 new regression cases. [Evidence](projection.md). | Tight/tangential problems can still exhaust iterations; they report failure rather than a false success. |
| Trading calendars | Optional named exchange calendars and explicit sessions; 84 legacy-default comparisons and 37 new cases. [Evidence](calendars.md), [API](../../docs/api/dates.md). | Named exchanges use the optional `calendars` extra. Existing default selection and original-order masks remain supported. |
| Remaining MATLAB port | Reviewed `selectLasso`; demonstrated first-entry ordering using existing path output in [15b](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/15b_lasso_regularization_path.ipynb). | No duplicate solver/wrapper added. Grid resolution, ties, correlated features and never-active variables are explicit; ordering is not feature importance. The original standalone example remains intentionally unported. |
| Root finding | Eight independent functional cases plus stateful callbacks compared with SciPy elementwise. [Comparisons](comparisons.md). | Retain the local API: failure candidates/status, state handling and the SciPy dependency floor differ; these cheap objectives showed no speed gain. |
| Optimization speed | Repeated 10/50/100-asset fixed-matrix QPs measured against independent objectives and feasibility. [Comparisons](comparisons.md). | Cached CVXPY was 2.3–4.4× faster in these steady-state batches. No production backend change; a reusable-problem API needs cache/constraint/failure design. |
| Library reuse | Actual OLS/lasso/VAR/SVM/spline comparisons; corrected unstable OLS fits, covariance scaling, weighted/restricted diagnostics and objective descriptions. [Fits](regression-compatibility.md), [diagnostics](ols-diagnostics.md). | Reuse mature APIs where their contracts match; preserve special restrictions and extrapolation. Whittle controls discovered during integration were also [fixed and tested](whittle-controls.md). |
| Teaching | Extended [15a](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/15a_copula_functions_and_diagrams.ipynb) with NORTA transformations, analytic correlation calibration and sampling plots; merged two further pairs and added appraisal/correlation plots. | 73→71 lessons; source-part anchors retained. Unrelated climate-calibration/model notebooks remain separate. [Merge manifest](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/notebook-followup-consolidation-2026-12-20.json). |
| Upstream contributions | Special matrices, weighted/restricted Whittle, constrained risk budgeting, copulas and restricted estimators individually assessed and probed. [Assessment](upstream.md). | Existing special-matrix/Gaussian-restriction facilities verified; major risk-budgeting overlap identified. Narrow Whittle and Student-t-CDF proposal scopes remain unsubmitted and require host-specific validation. NumPy Financial work is separate. |
| Research extensions | Three executable pilots with individual data, validation and limitation protocols. Protocols (local-only research evidence), results (local-only research evidence). | ESG allocation and joint credit stress are implementation/scenario simulations. Emissions is a 22-origin historical hindcast from one revised data snapshot, not prospective real-time validation. |

## Final package checks

- **1,130 tests pass on Python 3.10 and 3.12**, 146 more than the preserved
  984-test checkpoint. [3.10 log](package-tests-py310.log),
  [3.12 log](package-tests-py312.log).
- Statement coverage: **94.82%** (6,245 of 6,586 statements).
  [Coverage details](coverage.json).
- **95/95 examples pass**, including all eight guided pages, with no captured
  stderr. [Execution report](examples-execution.json).
- [Ruff](ruff.log), [mypy](mypy.log) and the
  [strict documentation build](docs-build-final.log) pass.
- The 163 source/test files in the [tested manifest](tested-package-manifest.json)
  remain unchanged after testing. Python 3.10 emitted 36 existing statsmodels ADF
  future warnings and one SLSQP bound-clipping warning; they remain in the log.
- Whittle's corrected default is now enforced. The guide explicitly chooses a
  gradient tolerance and plots all failed replicates as crosses; it does not
  retry silently. [Guide check](whittle-example-final.json). The preceding
  failing example run is preserved separately.

## Notebook and research verification

All **71/71 notebooks passed** from fresh kernels: **944 code cells**
and **431 PNG figures**, with no error outputs or captured notebook stderr.
The [execution audit](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/notebook-followup-2026-12-20.json)
records every notebook source hash and kernel package hash. Existing warning
filters remain in untouched lessons, so zero captured stderr is not a claim that
no warning was suppressed. The controller's local-kernel transport notice remains
in its log. All 33 original cells in the four merged notebooks are accounted for;
67 retained notebooks have unchanged cell types/text, while 15a and 15b were
explicitly extended. All new teaching figures were inspected visually.

All three research pilots completed against the same source hash as the notebooks
and tests: `6eb318481e80e7c8a86b54a34b62105661b2486ecb492be182ace492f8aab925`.
The emissions pilot produced all 22 forecasts from 44 successful predeclared
fitting attempts. Whittle/Kalman RMSE was **0.9454**, versus **0.9481** for the
last-value baseline and **1.6738** for OLS trend, in GtCO2/year. The tiny difference
does not establish superiority; interval coverage was **77.3%**, below nominal 95%.

The cost-aware ESG pilot checked six allocation specifications on one synthetic
504-return evaluation path; maximum target-date constraint violation was
**4.40e-9**, with self-financed trading costs. The transition-credit pilot checked
five scenarios, 70 illustrative issuers and 50,000 common random-number draws;
analytic expected loss rose from **2.38% to 6.09%** under explicit hazard/LGD
assumptions. Neither is an empirical ESG-performance or default-prediction result.
All six new teaching plots and the three research figures were visually reviewed.

## Preservation and release boundaries

The four superseded notebook originals were moved into the protected
recovery area (local recovery evidence: `../../../_to_delete/hsf-followup-2026-12-20/RECOVERY.md`), with exact
original/destination paths and hashes in the merge manifest. All 605 original
snapshot files and all 166 current data files were verified; no data was changed
or deleted. The pre-existing example-index edit was preserved. Earlier test,
notebook and pilot checkpoints remain separate from this final evidence.

Remaining work is explicitly tracked in the [package work plan](../../docs/migration_map.md#current-package-work-plan-2026-12-20)
and [notebook/research plan](https://github.com/lcrmorin/HSF-Notebooks/blob/main/CHAPTERS.md#follow-up-plan-2026-12-20):
review/commit the local candidate, decide the release version, test installed
artifacts and supported dependency combinations, then publish only when requested.
Empirical extensions require point-in-time issuer data, additional emissions
series/vintages, and dated credit outcomes. Upstream submissions require individual
host review and acceptance tests; none is represented as already submitted here.

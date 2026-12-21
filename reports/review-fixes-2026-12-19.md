# QuantToolBox and HSF notebook review fixes — 2026-12-19

Implemented the package corrections, updated the corresponding lessons and
regenerated all 83 notebook outputs in the canonical workspace.

## Package changes

- Standard Huber loss/score, nonnegative IRLS weights and HC1 sandwich
  covariance. Loss rescaling leaves inference invariant. Unsupported or
  unfinished inference is explicitly unavailable; intercept-only fits work.
- Stable copula limits, boundaries and support, including independence,
  strong Frank dependence, negative Clayton support and extreme finite
  Clayton/Plackett densities; invalid domains are rejected.
- Portfolio results distinguish solver success from actual feasibility.
  Failed scenarios yield NaN portfolios with diagnostics; inconsistent
  equalities remain enforced. The mixed-norm LP is authoritative and SLSQP
  is a separately labelled diagnostic with its objective gap.
- One-sided QP bounds work. Solver precision was tightened without loosening
  feasibility acceptance. Nonfinite candidates are never marked feasible.
- Updated regression explanation, printed values and outlier-sensitivity
  figure; recorded public behavior changes in the changelog.

## Notebook changes

Only four notebooks changed source; all 83 have refreshed outputs:

- `05c`: plot-incidence Chao2, empirical 95% simulation bands, corrected
  species-area/endemic-area formulas and abundance-bin conventions.
- `09e`: parallel forecast lines have a constant 6.01-unit offset; Kalman
  noise calibration is explicitly retrospective and its limitations visible.
- `11b`: corrected norm normalization; LP-first results and visible SLSQP
  status, feasibility, residuals and objective gaps.
- `11hi`: explicit infeasible scenarios, NaN handling and residual tables;
  verified feasible reduction ceilings of 50.9728% (equity) and 49.3450%
  (duration-neutral bonds), with an explanatory feasibility plot.

The notebook runner now verifies the imported checkout inside each kernel,
records its environment and source hash, removes its temporary bootstrap cell,
preserves originals on failures/concurrent edits, and writes reports atomically.

## Verification

| Check | Result |
| --- | --- |
| Full package suite, Python 3.10 | 859 passed; 95% coverage |
| Full package suite, Python 3.12 | 859 passed |
| Notebook-runner tests | 13 passed, including real kernels |
| Package examples | 95/95 passed |
| Guided pages and regenerated figures | 8/8 passed |
| Ruff and mypy |Passed; 78 source modules checked |
| Documentation |Strict build passed |
| Notebook batch and final display rechecks | 83/83 passed; 940 code cells; 425 PNG figures; 0 error outputs |

Runs used a resident validation copy while iCloud-backed originals downloaded.
Final comparisons verified all 78 package source files, 78 test files, 83 notebooks
and 166 data files against that copy (the empty test initializer was verified by
its zero byte length). Every notebook source hash and the common kernel package
hash matched its final report. Dataset files were preserved, and the pre-existing
example-index edit was kept unchanged. Corrected figures and diagnostics tables
were reviewed visually or inspected for truncation.

The 09e Whittle illustration still reports nonconvergence and one unavailable-
uncertainty warning; the finite filtered paths are explicitly described as a
small-sample retrospective illustration. The other 82 lessons emitted no notebook
stderr. Python 3.10 tests include dependency deprecation/SLSQP step warnings,
retained in the log. Execution success does not independently validate every
scientific model or dataset.

## Reports and recovery

- Package execution: `reports/examples-execution.json` and
  `reports/guided-examples-execution.json`.
- Notebook execution: `../../hsf-notebooks/reports/notebook-execution.json` and
  its separate final display-recheck report.
- Original files, manifests and logs:
  `/Users/lucasmorin/Desktop/hsf_project/_to_delete/hsf-review-fixes-2026-12-19/`.

No commits or pushes were performed. Repositories, data and prior outputs were
preserved. The existing API-reference page structure was retained; API details
are generated from the corrected source docstrings.

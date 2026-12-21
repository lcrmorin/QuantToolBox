# Package correctness fixes and notebook consolidation — 2026-12-20

All findings in [the additional package review](review-findings-2026-12-20.md) are addressed, including its two documented limitations. The package now has **984 passing tests**, up from 859: **125 additional test cases**. Both Python 3.10 and 3.12 pass the full suite. No tests were removed; the old expectation that an already-defaulted state survives at time zero was corrected.

## Corrected behavior

| Review ID | Result |
|---|---|
| B1 | Backtests retain actual shares and solve the self-financing allocation after bid/sell and ask/buy costs. Unchanged single-asset holdings incur no artificial turnover. Signed portfolios use the highest feasible post-fee wealth, including cases with unaffordable liquidation or a zero-wealth alternative root. |
| B2 | Future prices never select earlier holdings. A missing quote for an already-held asset makes that date's value unavailable and defers the trade; the actual shares remain held. |
| B3–B4 | Beta divides by benchmark variance. Monthly/yearly risk statistics use observed dates, include the preceding close at period boundaries, and annualize at 260/52/12 for daily/weekly/monthly observations. |
| B5 | Integer YYYYMMDD bounds are parsed explicitly as dates. |
| B6 | Entirely missing funding data produces NaNs. Unknown later funding returns stop cumulative compounding instead of fabricating flat performance. |
| C1 | Merton calibration uses dimensionless relative equations and positive log parameters, checks convergence and repricing residuals, and is invariant to monetary scale. Failed fits raise an error. |
| C2 | AMH and Frank simulations handle exact independence and stable inversion at strong dependence, retaining finite uniform coordinates. |
| C3 | Markov hitting times are infinite when reaching the target is not almost sure. Only the finite subsystem is solved; rare exit probabilities are preserved. |
| C4 | All finite rating cutoffs are clipped consistently, preserving bucket ordering. |
| C5 | Already-defaulted Markov states have zero survival at time zero as well as later times. |
| C6 | Black–Cox handles already-defaulted firms, zero horizons and deterministic asset paths explicitly. |
| E1 | GMM uses the final-moment sandwich covariance for both estimated and fixed criterion weights, freezes the observed sample and checks optimizer success. |
| E2 | ML fixes the initial observed-row mask and rejects later invalid trials. Empty/invalid fits cannot report success; weighted objective reporting and gradients are consistent. |
| E3 | Weighted Whittle gradients apply weights once. Local-level/trend derivatives also retain the sign of their scale coordinates. |
| E4 | Singular Kalman likelihoods use numerical rank and the Gaussian support. Impossible observations raise a clear error instead of receiving an artificial finite likelihood. |
| L2 | Steady-state initialization requires every transition eigenvalue to lie inside the unit circle. |
| O1 | Both bisection variants isolate endpoint roots, invalid brackets, nonfinite values and iteration exhaustion by element. Stateful results are evaluated at the returned roots. |
| L1 | Both mean–variance and tracking-error target matching search the full checked range by default: `[0, gamma_max]`. Explicit brackets remain supported; capped portfolios report their actual gamma. |

These behavior changes are documented in the relevant function docstrings and [changelog](../CHANGELOG.md). The original numerical examples and neighboring ordinary cases are covered by regression tests. Independent review additionally caught the leveraged zero-root ambiguity; exact and nearby cases now verify the highest-wealth solution.

## Verification

- **Python 3.12:** 984 tests passed; 94.76% line coverage (95% rounded).
- **Python 3.10:** 984 tests passed. The 37 recorded warnings come from dependencies and optimizer bound handling; the complete warning list is retained in the log.
- **Package examples:** 95 checks passed, comprising 87 standalone scripts and 8 guided pages, with no captured stderr. All 8 guided pages also passed plot regeneration. An unrelated SVM rendering variation was retained separately during validation; its original checked-in image was preserved.
- **Static checks:** Ruff and mypy passed across the complete source/test scope; mypy checked 78 source files.
- **Documentation:** strict MkDocs build passed against the final code.
- **Notebook runner:** all 13 tests passed in the canonical workspace with fresh local kernels, including import provenance, failure preservation and concurrent edits.
- **Notebooks:** all 73 passed, totaling 939 code cells and 425 PNG figures, with no error outputs or notebook stderr. Five lessons were rerun after final explanation updates. Every run verified the canonical local package, and all final results share the same package source hash.

Historical-source checks also demonstrate that the regressions detect the original failures: 27 optimization/target checks, 33 backtest cases, 22 credit/copula checks and 28 econometrics checks fail against the archived code. Some neighboring tests already passed before the corrections, as expected. Archived failure logs are evidence of the original defects, not failures of the corrected package.

The emissions-trend lesson (`09e`) now reports convergence without its former covariance warning. It still calibrates on the full sample, so its filtered paths remain retrospective illustrations. Successful execution and these targeted regression checks do not prove every model or dataset correct.

## Further notebook consolidation

The collection was reduced from 77 to 73 lessons:

| Original parts | New lesson | Teaching sequence |
|---|---|---|
| 09f, 09g | `09fg_transition_pathways_and_commitment_tracking.ipynb` | Pathways, budgets and scoring → illustrative issuer tracking; accounting addenda remain optional. |
| 11a, 11b, 11c | `11abc_tracking_error_objectives_and_optimization.ipynb` | Constrained portfolios → quadratic identities → L1 alternatives (reading order 11a, 11c, 11b). |
| 12e, 12f | `12ef_country_vulnerability_and_hazard_indicators.ipynb` | Country vulnerability/readiness → observed hazard impacts → projected regional indicators, with geography and units distinguished. |

Original part/section anchors, local numbering, calculation content and data limitations were retained. The IPCC precipitation loader now masks missing sentinels before unit conversion; all current source values and missingness patterns are unchanged. Credit-model explanations were aligned with corrected boundaries. The Merton plot now checks finite probabilities rather than replacing missing results with zero. Issuer-chart prose explains why the red input points need not lie on the re-anchored schematic trend line.

The 66 retained lessons outside the merges and four other explanation updates have identical cell sources. The index, chapter tracker, current handoff header and execution audit reflect the new layout. Representative figures from all three new lessons, the emissions-trend fit and Merton calibration were visually reviewed.

See the [notebook index](https://github.com/lcrmorin/HSF-Notebooks/blob/main/INDEX.md), [execution audit](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/notebook-execution.json) and [consolidation/recovery manifest](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/notebook-consolidation-2026-12-20.json).

## Evidence and recovery

[Validation evidence](fix-validation-2026-12-20/) includes the final full-suite logs, coverage, static/documentation checks, example reports, notebook checks, original-failure logs and the exact tested source/test hashes. The original review and its reproduction scripts remain intact as historical evidence.

Original package source, tests, guides and the 77-notebook collection with data/outputs were captured before this round under:

`/Users/lucasmorin/Desktop/hsf_project/_to_delete/hsf-package-fixes-2026-12-20/`

All 251 canonical notebook/data/guide inputs were verified against those hashes before applying updates. The seven retired active notebook files were moved to `retired-notebooks/` in that archive; their exact original/destination paths and hashes are in the consolidation manifest. Existing repositories, Git worktrees, data and preceding recovery archives stayed in place. The pre-existing edit to `docs/examples/index.md` was preserved.

No commit, push or publication was performed. NumPy Financial proposals and unrelated project work were not changed.

# Historical package work plan

This is the planning checkpoint before publication and integration. Its status
labels describe that checkpoint; they are not current tasks.

## Current package work plan — 2026-12-20

**Publication update — 2026-12-21:** this unreleased main-branch update includes
the completed correctness, library-reuse, notebook and documentation work below.
The historical “local complete” labels refer to their validation checkpoints;
they do not indicate a new PyPI release. Install from source for these APIs.

This is the package's current actionable list, alongside the source catalogue above. Notebook work and research consumers are tracked in the sibling
`hsf-notebooks/CHAPTERS.md`, under **Follow-up plan — 2026-12-20**.
Public PRs and ecosystem proposals have their own
[upstream follow-up list](../docs/library_alternatives.md#upstream-follow-up-2026-12-20).
The follow-up implementation has separate reports in `reports/followup-2026-12-20/`. The later library-reuse batch is tracked in [current replacement status](../docs/library_alternatives.md#current-implementation-status), with fresh evidence in `reports/replacements-2026-12-20/`. Completed local work remains distinct from release gates and unsubmitted upstream proposals.

Priority: **P1** next integration/release work; **P2** follow-up; **P3** explicitly
deferred. **Local complete** means implemented and validated, not released.
**Blocked** names a missing dependency. Three research pilots now have protocols, code and results in the sibling `hsf-notebooks/research/`; issuer-level empirical extensions remain data-dependent.

Coverage reviewed: **12 workstreams** — released baseline; local correctness and
evidence; release/CI/dependencies; docs/examples/API coverage; remaining ports and
numerical limitations; notebook execution/consolidation; data/provenance;
recovery/cleanup; public PRs/replies; ecosystem reuse/upstream candidates; nine
existing research-consumer families; four proposed research extensions.

### Baseline and preserved evidence

Repository-relative evidence paths below are retained individually. Do not
replace historical results with the latest counts or rerun old defect scripts
as though they were current passing tests.

| ID | Priority / state | Work and evidence | Next concrete action | Dependency |
|---|---|---|---|---|
| P-01 | P1 / shipped | [PyPI 0.3.0](https://pypi.org/project/quanttoolbox/) and [GitHub release](https://github.com/lcrmorin/QuantToolBox/releases/tag/v0.3.0); the published baseline before this update was `370666eac6431567fd09a69a559c57c2fc5e3d2d`. | Keep release, public-main and local capabilities distinct in the next release notes. | Immutable release/tag; no new publication in this follow-up. |
| P-02 | P1 / published on main | Cleanup `4683785`, didactic examples `b726a8d`, explanatory plots `370666e`. | Carry these forward when choosing the next release boundary; preserve the pre-existing example-index edit. | Reviewed diff against the last release. |
| P-03 | P1 / local complete | December 19 robust regression, copula boundaries, portfolio feasibility and one-sided QP fixes; `reports/review-fixes-2026-12-19.md` records 859 tests and 83 notebooks. | Review as its own logical change/evidence entry when preparing commits; do not overwrite its historical results. | Existing working changes and original recovery copy. |
| P-04 | P1 / local complete | December 20 backtest, credit, econometrics, root/target fixes; `reports/review-fixes-2026-12-20.md`. All 19 findings addressed; 984 tests on Python 3.10/3.12, 125 added cases, 94.76% coverage. | Associate the tested file manifest with the reviewed candidate commit. | P-03; `reports/fix-validation-2026-12-20/tested-package-manifest.json`; historical 157-file checkpoint, superseded by the separately preserved follow-up validation. |
| P-05 | P1 / preserved | Original defect reproductions and outputs in `reports/review-evidence-2026-12-20/`; final logs in `reports/fix-validation-2026-12-20/`. | Keep original-failure and corrected-pass evidence separately indexed. | Their original source manifests; no scientific rerun needed merely to reorganize planning. |
| P-06 | P1 / local complete | 95 example checks, 8 guided plot regenerations, Ruff, mypy and strict docs build; individual logs in the final evidence directory. | Repeat only affected checks after edits, then run candidate-level release gates. | Exact source/ref; notebook runner evidence remains a separate entry in the chapter tracker. |

### Integration, documentation and release gates

| ID | Priority / state | Next concrete action | Dependency / acceptance |
|---|---|---|---|
| P-07 | P1 / ready for review | Prepare separate reviewable package and notebook commit sets, retaining existing user changes and evidence links. | P-03/P-04 and notebook manifests; the follow-up does not commit or push. |
| P-08 | P1 / open release gate | Select the next version and explain changed exceptions, NaN failure results, post-fee wealth, covariance and default boundaries. | Reviewed candidate ref; API compatibility decision. |
| P-09 | P1 / local artifact check passed; candidate gate open | Wheel/sdist built and installed-wheel imports, metadata, `py.typed`, representative APIs and all 78 Python source files checked outside the checkout. | `reports/replacements-2026-12-20/installed-artifact.json`; repeat against the reviewed release ref/version before publication. |
| P-10 | P1 / compatibility profile implemented | Minimum Python 3.10 and current Python 3.12 dependency profiles are checked in the replacement batch; CI now includes Python 3.13 and the exact minimum profile. | `tests/minimum-dependencies.txt`; local logs retain upstream warnings. Python 3.11/3.13 CI execution still needs verification on the candidate ref. |
| P-11 | P1 / open API-doc gate | Add explicit reference coverage for `credit.markov_chain`, `credit.vasicek`, `linalg.rank_reduction`, `optim.l1_minimize`, `portfolio.attribution`, `stats.scoring`, and sustainable-finance `impact`, `physical_risk`, `policy`, `welfare`; decide whether `config` is public. | Export/docstring inventory and stable API policy; strict documentation build after changes. |
| P-12 | P1 / documentation corrected | Keep Merton calibration prose aligned with dimensionless least squares; replace the obsolete scalar-only SciPy claim with an elementwise-root compatibility comparison. | Current source and linked SciPy documentation; no solver implementation changed. |
| P-13 | P2 / open workflow gate | Specify release checks matching CI/static/docs checks and installed-wheel validation before changing workflows. | `.github/workflows/release.yml` currently tests only Python 3.12 before building; a `v*` tag triggers publication. A push to main triggers documentation deployment. |
| P-14 | P1 / blocked on candidate ref | Pin compatible package/notebook refs in setup and consumer handoffs; record the local source hash until then. | P-07/P-09; validated pre-format hash `93bbcf4d69dd3c7656ed508f9a15d6b4b17a26b57c76d718af6a325ae73666ab` (publication formatting manifest: `reports/publication-2026-12-21.json`); the earlier hash remains with the follow-up evidence. |

### Remaining maintenance and scope decisions

| ID | Priority / state | Next concrete action | Dependency / acceptance |
|---|---|---|---|
| P-15 | P1 / implemented locally | Preserve the corrected Dykstra acceptance checks and explicit failure propagation; include them in the reviewed release. | Independent projection oracles and 41 regression cases; `reports/followup-2026-12-20/projection.md`. Near-tangential exhaustion still returns failure. |
| P-16 | P2 / implemented locally | Use optional `calendar="NYSE"` or explicit `sessions=` while preserving default behavior. | `calendars` extra; 48 focused tests and 84 default comparisons; `reports/followup-2026-12-20/calendars.md`. |
| P-17 | P2 / assessed; wrapper deferred | Reuse `lasso_regularization_path` output for the first-entry ordering shown in 15b; do not duplicate the solver. | Original MATLAB source reviewed; finite-grid order is not feature importance, ties are retained and never-active variables sort last. |
| P-18 | P2 / teaching implemented | Retain the new 15a NORTA walkthrough: normal draws, then uniforms and the chosen marginals, Pearson calibration and finite-sample behavior. | Analytical lognormal/Kendall identities and fixed-seed checks; companion notebook audit. |
| P-19 | P2 / reusable QP implemented locally | Review `ReusableQP` beside the unchanged one-shot API; keep root behavior. | Fixed structure, per-call vector updates, independent feasibility and failure recovery; `reports/replacements-2026-12-20/qp.md`. Earlier root comparisons remain separate evidence. |
| P-20 | P3 / intentionally deferred | Preserve the Gumbel3 PDF omission, dataset-specific CDP-loader omission and lightweight wrappers. | Correct derivation, accessible data or a concrete consumer need respectively; see the original omission table. |
| P-21 | P1 / protected recovery | Retain the December 19 fix archive, both December 20 merge/fix archives, earlier cleanup manifests, original outputs and data in place. | Recovery manifests under the sibling `_to_delete` directory; its name does not authorize deletion. No further removal is scheduled. |
| P-22 | P2 / separate ownership | Track NumPy Financial proposals and research requests through the linked lists; do not treat them as toolbox release features. | Upstream review, consumer-owned protocols and datasets; no competition submission or cross-project move is part of this plan. |
| P-23 | P1 / local complete | Integrate the follow-up projection/calendar fixes, stable OLS fits and diagnostics, and effective Whittle optimizer controls. | 1,130 tests pass on Python 3.10/3.12 (146 added cases), 94.82% statement coverage; 163-file tested manifest and focused reports in `reports/followup-2026-12-20/`. Associate this evidence with the next reviewed candidate ref before release. |
| P-24 | P1 / implemented locally; validation recorded separately | Integrate the library-backed Lasso/SVM APIs, statsmodels matrix constructors, dependency compatibility profile, and dedicated algorithm notebooks. | [Replacement tracker](../docs/library_alternatives.md#current-implementation-status); `reports/replacements-2026-12-20/`. Ordinary VAR, ElasticNet, root/state adapters and specialized estimators remain deferred. |


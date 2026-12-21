# Package integration audit — 2026-12-21

This batch integrates the selected numerical improvements, documents standard-library
recipes and prepares the next release. It does not publish a release or start research.

## Changes and decisions

- Portfolio frontiers and target searches reuse a QP while its structure is fixed.
  One-shot interfaces and independent failure results remain supported.
- Ridge uses a reusable SVD, including minimum-norm zero-penalty fits. General
  ElasticNet delegates to sklearn with explicit penalty scaling. The sklearn Lasso
  path reuses fits while preserving caller order and duplicate penalties.
- Named CCD, ADMM and primal/dual teaching algorithms remain intact. Dedicated
  notebook lessons 15b and 15d remain separate.
- Bates CDF/PDF uses scaled SciPy Irwin–Hall, with independent support, symmetry,
  probability and moment checks. A separate missing-feature proposal is closed.
- Seven executable recipes cover sklearn pipelines, ordinary VAR, rolling
  statistics and EWMA. Specialized VARX, missing-value and initialization contracts
  remain supported; the comparisons do not introduce another backend.
- The API reference includes ten previously unlisted helper modules and public
  configuration dataclasses. Active trackers distinguish completed work, explicit
  exclusions, release publication and separately owned research/upstream proposals.

## Validation

| Check | Result | Evidence |
|---|---|---|
| Full tests, current dependencies, Python 3.12 | 1,383 passed; 95.21% line coverage | [test log](tests-current.log), [JUnit](tests-current.xml), [coverage](coverage-current.json) |
| Full tests, exact minimum dependencies, Python 3.10 | 1,383 passed; 95.21% line coverage | [test log](tests-minimum.log), [JUnit](tests-minimum.xml), [coverage](coverage-minimum.json) |
| Worked examples | 96 passed; no captured stderr | [report](examples.json) |
| Interoperability guide | Seven Python blocks passed in reading order | [report](interoperability-final-page.json) |
| Documentation | Strict MkDocs build passed | [log](docs-build.log) |
| Static checks | Ruff and mypy passed | [mypy log](mypy.log) |
| Installed wheel and sdist | All 79 Python files and typing marker verified; 78 submodules imported outside checkout | [final artifact receipt](installed-artifact-final.json) |
| Tests from unpacked sdist | Artifact and interoperability tests passed | [log](sdist-tests-final.log) |
| Companion notebooks | 72 passed, 949 executed cells, 435 PNG figures, no captured notebook stderr | [notebook audit](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/integration-2026-12-21/summary.md) |

There are **147 additional test cases** relative to the preceding 1,236-test suite.
The [source manifest](tested-source-manifest.json) and
[validation summary](validation-summary.json) identify the exact tested implementation.
Every notebook kernel imported that same source hash. The artifact receipt records
a development version built before the source commit; it is a validation artifact,
not a published release. The release workflow rebuilds and checks the actual tagged
artifacts, including tag/version agreement.

The minimum profile emits existing CVXPY/OSQP warnings (1,305 in the full run).
Notebook warning filters remain in place; zero captured stderr does not prove that
no warning was suppressed. Notebook execution confirms runnable lessons, not complete
empirical reproduction of unavailable datasets or imported portfolio results.

## Performance and limits

The [portfolio report](qp.md) records construction-inclusive speedups of 2.75–3.27
times across five tested workloads, with feasibility checks. The
[regression report](regression.md) records roughly 6 times faster ridge grids,
70–105 times faster default ridge budget searches and 2.5–15 times faster Lasso
paths. A single ridge fit is slower (about 0.21–0.23 ms versus 0.046–0.056 ms on
the measured design). These are shared-host workload measurements, not universal
performance guarantees. Stability and retained interface semantics take priority.

The [interoperability report](interoperability.md) documents convention differences,
including causal EWMA initialization and the distinction between residual covariance
estimators. Independent tests cover analytical cases, objectives, constraints,
distribution moments and failure behavior as well as library comparisons.

## Release status

The planned version is **0.4.0**. Changelog, compatibility guidance, reusable CI and
artifact gates are prepared. No tag or PyPI publication is part of this batch.
See the [release guide](../../docs/release_preparation.md) for the compatible package
and notebook refs. Earlier reports and the
[previous roadmap](../roadmap-checkpoint-2026-12-20.md) remain preserved.

# Publication checkpoint — 2026-12-21

This update publishes the completed package and teaching work to `main` and
refreshes the package documentation. It does not create a PyPI release.
The [installation guide](../docs/index.md#installation) uses the source version
and its sklearn/plotting extras for the new examples.

The [validated checkpoint](replacements-2026-12-20/summary.md) passed 1,236 tests
on both dependency profiles, 96 examples and all 72 teaching notebooks. The
notebook update is [85f7967](https://github.com/lcrmorin/HSF-Notebooks/commit/85f7967ad0222d7d174f81622661b6785eeb07e8).

Before committing, the Ruff hook was aligned with version 0.16.3 used by the
passing checks. Code hooks use the same source/test scope as CI, and modifying
whitespace hooks exclude immutable report evidence. Five source/test files were
formatted; each retains an identical Python syntax tree. The earlier saved
source hashes remain valid for their original execution checkpoint. The
[publication manifest](publication-2026-12-21.json) records the new source hash
and each formatting comparison. No numerical behavior changed during publication.

Strict documentation generation and 405 local publication links were checked.
Package/notebook setup now distinguishes unreleased main from PyPI, and
cross-repository links work on GitHub. Detailed local research planning is
preserved in guide backups; research experiments, development build archives
and failed-notebook recovery copies remain local and are excluded from this push.

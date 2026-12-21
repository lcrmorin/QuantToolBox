# Technical pre-course integration — 2026-12-21

The package documentation now links the six-topic HSF technical pre-course and
its separate implementation and use-case notebooks. The package's numerical
implementation is unchanged from `94424d5` (the documentation baseline was
`14911da`). No release tag or PyPI publication was created.

## Validation

| Check | Result | Evidence |
|---|---|---|
| Current dependencies, Python 3.12 | 1,427 passed; 95% coverage | [Test log](package-current.txt), [environment](environment-current.json) |
| Minimum dependencies, Python 3.10 | 1,427 passed; 95% coverage | [Test log](package-minimum.txt), [environment](environment-minimum.json) |
| Worked examples | 96/96 passed, no stderr | [Execution report](examples.json) |
| Library interoperability | Eight Python blocks passed | [Report](interoperability-final.json) |
| Documentation | Strict MkDocs build passed | [Build log](documentation.txt) |
| Wheel and source distribution | Built and checked outside the checkout | [Installed-artifact report](installed-artifact.json) |
| Full HSF collection | 148 notebooks passed; 1,427 cells, 459 PNG figures, no stderr | [Notebook audit](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/technical-precourse-2026-12-21/summary.md) |
| Notebook infrastructure and navigation | 28 tests passed | [Test log](https://github.com/lcrmorin/HSF-Notebooks/blob/main/reports/technical-precourse-2026-12-21/notebook-tests.txt) |

Every notebook kernel verified the local package. Package Python source SHA-256:
`1ecc4ea43f3975ffaa5d6ec1e0727be0fabf11fc9e59e2eaad9d88e4521725ef`.
The current and minimum package test runs used `PYTHONPATH="$PWD/src"`, ensuring
they exercised this checkout. Saved example and interoperability source hashes
were checked against the final files. Null entries in environment inventories
mean an optional package was absent, not a missing core dependency.

The distribution check verified 79 source files and imported 78 installed modules,
then ran API smoke checks. The checked development artifact is
`0.3.1.dev18+g14911dabb`; its wheel and sdist hashes are in the report. It is not
a published release. Later documentation commits do not alter its numerical code.

## Course boundary

The pre-course covers arrays and linear systems; OLS and weighted regression;
Ridge, Lasso and ElasticNet; logistic regression and SVM; LP/QP optimization; and
roots, interpolation, quadrature and ODEs. Four existing pairs were expanded and
two new pairs added. Teaching algorithms remain explicit, with library comparisons
in their implementation notebooks and applied workflows in their use cases.

DICE remains in HSF Chapter 8. Carbon-budget integration remains an HSF application.
The course's 166 data files and original main-course cell sources are unchanged.
The full notebook run uses the recorded current environment; minimum-version
validation here concerns package tests. These checks do not establish empirical
validity or reproduce unavailable proprietary inputs or imported scenario results.

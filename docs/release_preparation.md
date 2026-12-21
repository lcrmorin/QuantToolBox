# Release preparation

The next planned release is **0.4.0**. The changes are available on repository
main; a documentation deployment does not publish a PyPI release.

## Compatibility notes

- General Lasso, ElasticNet and linear soft-hinge SVM fits use the optional
  `sklearn` extra. Named CCD, ADMM and primal/dual teaching algorithms remain.
- Penalty scaling, intercepts and standardization are explicit. See the
  [interoperability recipes](library_interoperability.md).
- Ridge uses stable decomposition and retains effective degrees of freedom and
  the existing finite-grid norm-budget interface. Duplicate columns no longer
  require an invertible Gram matrix for the general ridge calculation.
- Portfolio frontiers reuse QPs only while matrices and penalties remain fixed.
  Failed solves never supply a previous portfolio as a new solution.
- Bates CDF/PDF functions require a positive integer count and use SciPy's
  scaled Irwin–Hall distribution, including support boundaries and NaN handling.
- Standard-statistics adapters preserve raw kurtosis, column-wise missingness and
  rolling-volatility alignment. Invalid lag counts now fail explicitly. Positive
  distributions return zero outside their support; concentrated inverse-Gaussian
  CDFs avoid the former exponential overflow. Centering and scale normalization
  retain meaningful sample moments and volatility at extreme locations/scales.
- Earlier reliability changes affect invalid-input exceptions, explicit NaN
  failure results, post-fee backtest wealth, regression covariance and credit
  boundaries. Review the [changelog](https://github.com/lcrmorin/QuantToolBox/blob/main/CHANGELOG.md)
  when upgrading; successful fits do not imply identical historical outputs.

## Candidate checks

Main branches and pull requests run the supported Python matrix and exact
minimum-dependency profile. A separate job builds strict documentation, executes
the examples, builds both distributions and checks an installed wheel outside
the checkout. Releases call the same workflow before building their artifacts.

The artifact gate verifies source contents and the typing marker in the wheel
and source distribution, imports every installed module, and exercises selected
new APIs. For a release, its metadata version must match the `v*` tag. The exact
checked artifacts are uploaded for publication; the GitHub release is created
only after PyPI publication succeeds.

Run the artifact check from a checkout with the dependencies installed:

```sh
python -m build --outdir /tmp/quanttoolbox-candidate
python scripts/check_installed_artifact.py --dist-dir /tmp/quanttoolbox-candidate --report /tmp/quanttoolbox-installed.json
```

Use a new empty output directory for each candidate. The temporary installation
inherits dependencies but must import QuantToolBox from its own installed wheel.

## Notebook compatibility

The validated pair is:

| Repository | Compatible commit |
|---|---|
| QuantToolBox | [`94424d5`](https://github.com/lcrmorin/QuantToolBox/commit/94424d57101dec2f026e2b99b062d8e1cebb1206) |
| HSF-Notebooks | [`96f3a40`](https://github.com/lcrmorin/HSF-Notebooks/commit/96f3a4091db3a2bb3c031123b62179e4abd0e58d) |

The [package audit](https://github.com/lcrmorin/QuantToolBox/blob/main/reports/technical-precourse-2026-12-21/summary.md)
records 1,427 passing tests on both dependency profiles, 96 worked examples, eight
interoperability blocks, strict documentation and installed-artifact checks.
The [notebook audit](https://github.com/lcrmorin/HSF-Notebooks/blob/96f3a4091db3a2bb3c031123b62179e4abd0e58d/reports/course-flow-2026-12-21/summary.md)
records **68 passing notebooks**, with 1,125 executed cells and 456 figures,
plus 21 runner/navigation/structure tests. All 166 data files are unchanged.
Main-course calculations are preserved, apart from two repeated plot cells;
original section anchors remain or have mapped destinations.
The [technical pre-course](https://github.com/lcrmorin/HSF-Notebooks/blob/96f3a4091db3a2bb3c031123b62179e4abd0e58d/PRECOURSE.md) contains seven paired topics;
the main course has 54 notebooks, with related topics grouped into Markdown parts.
The full course retains all 74 previous topic units. DICE stays in Chapter 8.
Common methods are grouped in the pre-course; model-specific definitions and checks
stay beside their applications. No notebook executes another notebook's code.
Numerical audits retain source hashes and actual kernel environments. Later
documentation-only commits may refer to this pair without changing its numerical
implementation.

Use the [pinned notebook setup](https://github.com/lcrmorin/HSF-Notebooks/blob/96f3a4091db3a2bb3c031123b62179e4abd0e58d/README.md#setup)
for reproduction and its separate editable setup when developing changes together.

## Publication boundary

Release preparation does not create a tag or publish artifacts. A `v*` tag starts
the release workflow, including PyPI publication. Choose and authorize that
publication separately after the candidate checks are complete.

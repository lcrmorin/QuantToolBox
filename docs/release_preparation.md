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
| QuantToolBox | [`115a341`](https://github.com/lcrmorin/QuantToolBox/commit/115a341c6314172ad1a91d8ef046df25e47816bc) |
| HSF-Notebooks | [`ea7fc05`](https://github.com/lcrmorin/HSF-Notebooks/commit/ea7fc05e06b646f8ebd98227b19e6cb5303d2059) |

The [package verification](https://github.com/lcrmorin/QuantToolBox/blob/115a341c6314172ad1a91d8ef046df25e47816bc/reports/shorter-lessons-2026-12-21/summary.md)
records **1,458 passing tests on both dependency profiles**, **97 worked examples**,
and a strict documentation build. The
[notebook execution record](https://github.com/lcrmorin/HSF-Notebooks/blob/ea7fc05e06b646f8ebd98227b19e6cb5303d2059/reports/shorter-lessons-2026-12-21/summary.md)
records **59 successful notebooks, 1,000 executed cells and 447 figures**, plus
**24 passing notebook tests**.

The seven technical lessons retain the teaching algorithms; 52 main-course
notebooks retain their applications and exercises. Shared EEIO, constrained-L1
and explicit DICE course routines now live in the package. Plotting helpers,
long input tables and optional references stay in the course repository.
DICE remains in Chapter 8. Its five-year course trajectory is preserved;
shorter steps use consistent time scaling. Historical climate APIs retain
their existing conventions. All 166 original data files are unchanged.

The [student guide](https://github.com/lcrmorin/HSF-Notebooks/blob/ea7fc05e06b646f8ebd98227b19e6cb5303d2059/PRECOURSE.md)
contains the learning route. Use the
[pinned setup](https://github.com/lcrmorin/HSF-Notebooks/blob/ea7fc05e06b646f8ebd98227b19e6cb5303d2059/README.md#setup)
for reproduction, including its `course_support` folder. Use the separate
editable setup when developing the repositories together.

The [earlier release preparation](https://github.com/lcrmorin/QuantToolBox/blob/3fd9176a7374b66217e39017355bb5f689fbaa54/docs/release_preparation.md)
retains the preceding compatible pair and its artifact-check evidence.
The current CI artifact gate must pass for the new candidate before a release.

## Publication boundary

Release preparation does not create a tag or publish artifacts. A `v*` tag starts
the release workflow, including PyPI publication. Choose and authorize that
publication separately after the candidate checks are complete.

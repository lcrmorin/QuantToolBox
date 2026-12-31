# Development and release

The next planned release is 0.4.0. Work in a source checkout when using unreleased
APIs; publishing documentation does not publish a Python package.

## Local setup

```sh
python -m pip install -e ".[dev,docs,viz,sklearn,calendars]" build
```

The supported floors are NumPy 1.26, SciPy 1.15, pandas 2.2.2,
statsmodels 0.14.5 and CVXPY 1.6. Library-backed estimators require the optional
sklearn extra (scikit-learn 1.4.2 or newer). Exact minimum versions are in
`tests/minimum-dependencies.txt`; check them in a separate environment.

## Checks

```sh
ruff check src tests
mypy src
pytest
mkdocs build --strict --site-dir /tmp/quanttoolbox-docs
python scripts/check_examples.py
python scripts/check_library_interoperability.py --report .artifacts/interoperability.json
```

The example checker runs each [script](examples/scripts.md) and [worked example](examples/index.md)
in a fresh process using the checkout’s `src/` directory. Python blocks on a page
run in reading order. To regenerate the figures in `docs/assets/examples/` from
the displayed code, use the following command.

```sh
python scripts/check_examples.py --render-plots --pattern "*.md" --report .artifacts/guided-examples-execution.json
```

By default, the checker renders figures in memory and writes output, warnings,
status, source hashes, dependency versions and timings to
`.artifacts/examples-execution.json`. Use a different `--report` path to keep
an earlier run. Inspect convergence flags and model diagnostics separately.

The reusable numerical comparison runner is
`scripts/benchmarks/compare_numerics.py`; its optional dependencies are in the
`benchmarks` extra. Its timings describe the selected workload, not a general
performance guarantee.

CI runs Python 3.10–3.13 and the minimum-dependency profile. It also checks the
examples, documentation, source distribution and installed wheel. The companion
[HSF course](https://github.com/lcrmorin/HSF-Notebooks) documents how to execute its
notebooks against an editable package checkout.

## Build and verify a release candidate

```sh
python -m build --outdir /tmp/quanttoolbox-candidate
python scripts/check_installed_artifact.py --dist-dir /tmp/quanttoolbox-candidate --report .artifacts/installed.json
```

Use a new empty output directory for each candidate. The artifact checker verifies
source contents and the typing marker, imports every module from a temporary
installation outside the checkout, and runs representative API checks.

A `v*` tag triggers the release workflow and PyPI publication after CI succeeds.
The checked artifacts are the ones published; the GitHub release follows a
successful PyPI upload. Create a tag only when publication is intended.

## Compatibility

- Named CCD, ADMM and primal/dual teaching algorithms remain distinct from the
  optional library-backed estimators. Penalty, intercept and scaling conventions
  are explicit in [interoperability recipes](library_interoperability.md).
- Reusable portfolio solvers retain fixed structure only; failed solves do not
  return a previous portfolio. Feasibility is checked in original constraint units.
- Discrete carbon budgets include both endpoint years and require integer years.
  Continuous integration is a different convention. Compound reduction rates
  lie in [0,1), initial cuts in [0,1], and emissions are nonnegative.
- Project appraisal reports absent or multiple IRRs. Conditional transition
  probabilities retain omitted tail mass when a finite cutoff is requested.
- The explicit DICE course engine is separate from the historical climate API.
  Model calibration, units and time steps must match the intended lesson.

See the [changelog](https://github.com/lcrmorin/QuantToolBox/blob/main/CHANGELOG.md)
for other changes affecting invalid inputs, numerical failures and inference.

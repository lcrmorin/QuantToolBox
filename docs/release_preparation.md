# Development and release

Use a source checkout for unreleased APIs. The documentation follows the
main branch. The release workflow publishes the package from a version tag.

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

The example checker runs each [script](examples/scripts.md), [worked example](examples/index.md),
home page example and [API recipe](api/index.md) in a fresh process using
the checkout’s `src/` directory. Python blocks on a page run in reading order.
Scripts included in the reference run once as standalone files. To regenerate the figures in `docs/assets/examples/` from
the displayed code, use the following command.

```sh
python scripts/check_examples.py --render-plots --pattern "*.md" --report .artifacts/guided-examples-execution.json
```

By default, the checker renders figures in memory and writes output, warnings,
status, source hashes, dependency versions and timings to
`.artifacts/examples-execution.json`. Use a different `--report` path to keep
an earlier run. Inspect convergence flags and model diagnostics separately.

Use a fresh report path for the [interoperability recipes](library_interoperability.md).
Their checker refuses to overwrite an existing report. Add `--render-plots`
to its command to regenerate the figures. The integration tests cover
training-fold preprocessing, VAR lag orders 0, 1, 2 and 4, deterministic terms,
covariance normalization, missing observations, window boundaries and the
effect of later observations on earlier EWMA estimates.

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

- Verify [penalty scaling and intercepts](library_interoperability.md#match-the-statistical-model-before-the-function-name)
  for library-backed fits. Keep the named CCD, ADMM and primal and dual solvers
  available for teaching.
- Check [reusable solvers](api/optim.md) in the original constraint units.
  Reuse requires a fixed problem structure. A failed solve must never return
  a previous portfolio.
- Check [carbon budgets](api/sustainable_finance.md) for both endpoint years
  in discrete sums, valid rates and nonnegative emissions.
- Check that [project appraisal](api/sustainable_finance.md#sustainable_financeappraisal) reports absent or multiple IRRs.
- Check that [conditional credit probabilities](api/credit.md) preserve
  omitted tail mass under finite truncation.
- Verify [DICE](api/sustainable_finance.md) calibration, units and time steps
  separately from the historical climate API.

See the [changelog](https://github.com/lcrmorin/QuantToolBox/blob/main/CHANGELOG.md)
for other changes affecting invalid inputs, numerical failures and inference.

# Dependency compatibility — 2026-12-20

The package keeps NumPy 1.26 support and now declares SciPy 1.15, pandas 2.2.2,
statsmodels 0.14.5 and CVXPY 1.6 as its core lower bounds. The optional sklearn
extra requires scikit-learn 1.4.2. `qpsolvers` moved to the `benchmarks` extra:
production QPs use CVXPY, while the independent solver comparison imports
qpsolvers explicitly. Notebook requirements install the local package's sklearn
extra for the new teaching comparisons.

## Why these bounds changed

- `scipy.stats.poisson_binom` is imported by the distribution module and arrived
  in [SciPy 1.15](https://docs.scipy.org/doc/scipy-1.15.3/release/1.15.0-notes.html).
  The old SciPy 1.11 declaration allowed a broken module import.
- Running CVXPY 1.4 with SciPy 1.15 reproduced eleven QP test failures: CVXPY
  accesses the removed sparse-matrix `.A` attribute. The saved
  [initial log](minimum-initial.log) retains those failures. CVXPY 1.6 is the
  tested compatible floor; this is not a claim that every earlier patch fails.
- [statsmodels 0.14.5](https://github.com/statsmodels/statsmodels/releases/tag/v0.14.5)
  fixes imports with SciPy 1.16+, which the package's unbounded SciPy range permits.
- [pandas 2.2.2](https://pandas.pydata.org/docs/whatsnew/v2.2.2.html) and
  [scikit-learn 1.4.2](https://scikit-learn.org/1.4/whats_new/v1.4.html)
  provide NumPy 2 compatibility while retaining the tested NumPy 1.26 profile.
- Six numerical-integration tests used `np.trapezoid`, absent from NumPy 1.26.
  They now call `scipy.integrate.trapezoid` with the same grids/assertions.
  No production numerical integration formula was changed.

## Reproduction and evidence

The exact minimum profile is [tests/minimum-dependencies.txt](../../tests/minimum-dependencies.txt).
The CI job installs `.[dev,viz,sklearn,calendars]` under those constraints on
Python 3.10, checks metadata and runs the full suite. Ordinary CI also includes
Python 3.13; configuring that job is not evidence that it ran locally.
Transitive versions remain resolver-selected, so the profile is not a lockfile.

The corrected targeted check passed 167 tests; see
[its log](minimum-corrected-targeted.log). Full-suite results, subsequent test
fixture adjustment, source manifests and captured warnings are listed in
[the batch summary](summary.md). The first full minimum run's Whittle failure is
retained separately rather than overwritten.

Wheel and sdist build locally. An installed-wheel smoke check outside the
checkout imports all 77 submodules, matches all 78 installed Python files to the
checkout, verifies `py.typed`, dependency metadata and representative Lasso, SVM,
Poisson-binomial, matrix and repeated-QP calls. Exact versions, artifact hashes
and import location are in [installed-artifact.json](installed-artifact.json).
This is a local development artifact, not a release or publication.

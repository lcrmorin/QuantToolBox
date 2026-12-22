# Course integration validation

Completed 22 December 2026. New numerical APIs: EEIO accounting and carbon-tax incidence, exact constrained transformed-L1 LP, explicit DICE-2013R course simulation. Historical climate helper behavior remains unchanged.

- 1,458 package tests pass on Python 3.12/current dependencies and Python 3.10/minimum dependencies.
- 31 new tests include independent small economies, a CVXPY objective/feasibility comparison and DICE unit/mass/first-step identities.
- 97 examples pass; new EEIO/DICE plots were rendered and visually reviewed.
- Strict documentation build and targeted lint/type checks pass.
- Five-year DICE course trajectory agrees with the preserved implementation to 8.9e-16 maximum absolute difference; shorter steps now use consistent time scaling.

See `tests-current.txt`, `tests-minimum.txt`, `validated-examples.json`, `dice-compatibility.json`, `docs-build-final.txt` and `typing.txt`. The first minimum-profile attempt imported an older installed copy; its collection errors are preserved in `tests-minimum-installed-copy.txt`. The successful rerun explicitly selected this checkout. Dependency warnings remain in the minimum-profile log.

All 59 companion notebooks passed, with 1,000 executed cells and 447 figures; the companion repository records its complete run and final reruns. This validation accompanies the repository update; no PyPI release was published.

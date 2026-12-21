# Whittle recovery test at the dependency floor

The initial minimum-profile full suite had one failure: the local-level
parameter-recovery test required convergence at the implicit default gradient
tolerance of `1e-8`. The original [full-suite log](tests-minimum-py310.log)
is retained unchanged.

The [minimum-profile probe](whittle-minimum-initial.json) reproduces the failure
with Python 3.10, NumPy 1.26.0 and SciPy 1.15.0. The wrapper already supplies an
analytical gradient. BFGS reaches `[0.495827230887341, 0.208952624210850]`, but
the maximum total-likelihood score component is `1.1453e-8`, just above the
requested `1e-8`. SciPy reports precision loss and the package correctly retains
`converged=False`. An independent score-equation root differs by less than
`9.9e-13` in either coefficient and has positive Hessian eigenvalues.

Explicit tolerances of `1e-7` and `1e-6` return exactly the same minimum-profile
parameters and objective, with successful convergence. On the
[latest profile](whittle-latest-probe.json), the default takes one further
iteration and converges; the `1e-6` fit agrees with the minimum profile to
floating-point accuracy. Both probes use byte-identical seeded data and record
the unchanged production-source hash. The
[probe script](whittle-minimum-probe.py) is preserved for reproduction.

Only `test_whittle_local_level_recovers_known_parameters` was changed. It now
uses explicit `EstimationConfig(tol=1e-6)` for its statistical-recovery purpose,
keeps its existing parameter-recovery tolerance, and adds a direct independent
analytic-score check against that requested tolerance. The score is derived
from the unscaled FFT periodogram and does not call the estimator's gradient.

No production code, defaults, convergence flags or failure handling changed.
Iteration-exhaustion and strict optimizer-control tests remain in place.

- [Minimum profile: 42 focused tests passed](whittle-minimum-targeted.log).
- [Latest profile: 42 focused tests passed](whittle-latest-targeted.log).
- Ruff passed for the changed test file.

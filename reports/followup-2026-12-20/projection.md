# Projection reliability — 2026-12-20

The documented Dykstra early-stopping limitation is corrected in the Python
projection APIs. A repeated iterate is no longer treated as proof of convergence.
The original MATLAB source and historical reports remain unchanged.

## Behavior

- `proximal_inequality`, `proximal_linear_constraints` and `proximal_turnover`
  now share one Dykstra implementation. Each inequality row is an exact
  halfspace projection, removing the formerly nested polyhedron solve whose
  failure status was ignored.
- Success requires scaled primal feasibility, normal-cone residuals for the
  correction state and a conservative primal-dual gap check. The gap uses
  absolute support-value terms to prevent cancellation and scaled arithmetic
  to avoid overflow. `ProximalConfig.tol` defaults to `1e-10`; its existing
  `algorithm` and `max_iters` positions are retained.
- Individual linear rows are normalized without squaring extremely small or
  large coefficients. Redundant zero rows are harmless; contradictory zero
  rows and inconsistent affine systems report failure.
- Upper-only and lower-only boxes work. Zero turnover or L2 radius fixes the
  point to the supplied center; invalid radii, shapes, bounds and settings
  raise `ValueError` rather than producing a misleading result.
- `projection_box_l2` uses the same checks, returns the final common iterate,
  and retains its historical success code **1**. The proximal routines retain
  success code **0**; all use **-1** for an infeasible intersection or exhausted
  iteration budget. A failed last iterate is not a usable projection.
- `solve_constrained` risk budgeting propagates a failed inner projection to
  NaN weights/metrics with `converged=False`, instead of using an uncertified
  point in the outer optimization.

The symmetric regression `v=[2,-1,2]`, sum(x)=1, 0<=x<=1 previously returned
`[1,0,1]` with success. It now returns the analytically correct nearest point
`[0.5,0,0.5]`. Old upper-only bounds were ignored, contradictory halfspaces and
inconsistent equalities could report success, and extreme L2 norms could
silently underflow or overflow; these cases now have explicit regression tests.

## Independent validation

- **85 tests passed on Python 3.12 and Python 3.10**, comprising 44 pre-existing
  focused tests and **41 added regression cases**. Both final runs emitted no
  warnings. These cover the proximal/projector APIs and their risk-budgeting
  consumer; the full package run remains the integration owner's check.
- Against the frozen original package, the same 41 added cases yield **34
  failures and 7 passes**. The neighboring already-correct cases are retained;
  the saved original failures include input-validation/new-tolerance behavior
  as well as numerical and failure-reporting defects.
- Four mixed-polyhedron cases and two box/L2 cases were compared to independent
  CVXPY/CLARABEL nearest-point programs. Maximum coordinate difference was
  **2.90e-10**, maximum original-constraint violation **2.79e-10**, and maximum
  absolute squared-distance objective gap **6.41e-10**. The JSON retains exact
  values, seeds, solver settings, versions and source hashes.
- The tests also compare turnover projections against an independent convex
  program, use analytic simplex/one-sided/zero-radius answers, check contradictory
  systems and iteration exhaustion, and test L2 scales `1e-200` and `1e200`.
- Ruff passes for the changed source/tests; mypy passes for the four changed
  source files.

Evidence: [oracle comparisons](projection-oracles.json),
[Python 3.12](projection-tests.log), [Python 3.10](projection-tests-py310.log),
[original-code failures](projection-before-tests.log),
[Ruff](projection-ruff.log), [mypy](projection-mypy.log).

Reproduce the focused checks from the package root with the intended checkout
on `PYTHONPATH`:

```bash
python -m pytest --no-cov tests/optim/test_projection_regressions.py tests/optim/test_proximal.py tests/optim/test_projection.py tests/portfolio/test_risk_budgeting.py
```

## Limits

Dykstra can still converge slowly for nearly tangential sets. Exhaustion is
reported as failure; there is no automatic QP fallback and no claim that the
last candidate satisfies the constraints. The acceptance tolerance is numerical,
not an exact-arithmetic proof. Feasibility distances are normalized per linear
row; residuals in original units can consequently be larger by that row's norm.
The legacy `algorithm` field remains compatibility metadata; it does not select
an alternative projection implementation. No commits, publication or source-data
changes were performed for this subtask.

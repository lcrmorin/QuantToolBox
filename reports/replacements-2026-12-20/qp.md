# Reusable QP implementation — 2026-12-20

`quanttoolbox.optim.quadprog.ReusableQP` now reuses a CVXPY DPP problem and solver warm starts. The one-off `solve_qp` interface and existing portfolio callers remain compatible. Both APIs share the same objective builder; no additional solver dependency was added.

## Contract

- Construct with fixed copied/read-only covariance and constraint matrices; optional ridge, L1 and turnover terms are also fixed and copied.
- `solve(r, b_eq=..., d_ineq=..., lb=..., ub=...)` changes the linear objective, constraint right-hand sides and existing finite bounds. Each omitted override uses the construction default, not the preceding call's override.
- Changing a matrix, penalty/turnover setting or the finite/unbounded pattern of bounds requires a new object. There is no global cache. Instances contain mutable solver state; use one per worker.
- Validate all inputs before changing parameters. Reject invalid dimensions, nonfinite data, nonconvex weights/covariance and contradictory bounds. Cross-review found that a permissive PSD tolerance could admit genuine negative curvature before `psd_wrap`. The final implementation rejects negative eigenvalues beyond `10 * machine_epsilon * n * spectral_radius` and explicitly projects only roundoff-scale negative eigenvalues to zero. Seven added regression cases cover both Q and ridge matrices, including negative curvature hidden by large positive eigenvalues.
- Accept only a successful solver status, finite candidate/objective and an independent absolute constraint violation no larger than `feasibility_tol` (default 1e-7). Constraint units determine this absolute tolerance. These checks complement solver optimality status; feasibility alone does not establish optimality.
- Try CLARABEL when OSQP fails or returns an unacceptable candidate. Failure raises and cannot return a prior solution. `last_info` supplies the final status, solver, objective and measured violation; invalid inputs clear it.
- Compilation caching follows [CVXPY DPP](https://www.cvxpy.org/tutorial/dpp/index.html); solver-state reuse follows [CVXPY warm starts](https://www.cvxpy.org/tutorial/solvers/index.html#warm-start).

## Validation

40 new cases cover independent linear-system and CLARABEL oracles; changing RHS/bounds; construction-default restoration; fixed penalties and turnover; external mutation; copied return arrays; finite/infinite bound masks; infeasible/unbounded transitions and recovery; solver exceptions; false-optimal candidates; and malformed inputs.

The complete relevant QP/bound/portfolio-diagnostic selection passed **80 tests** on Python 3.12 and Python 3.10, and **80 tests** in the exact minimum-dependency environment (Python 3.10, SciPy 1.15.0, CVXPY 1.6.0). See [3.12 log](qp-tests-py312.log), [3.10 log](qp-tests-py310.log), and [minimum log](qp-tests-minimum.log). Minimum-environment warnings are retained: 46 CVXPY/OSQP `polish` deprecations and one inaccurate-solution warning during the deliberately infeasible recovery case. Both solvers rejected that infeasible update and the following feasible call succeeded. Current-environment selection had no warnings.

Focused [Ruff](qp-lint.log) and [mypy](qp-types.log) checks passed. The added [example](../../docs/examples/optim/reusable_qp.py) executed under Agg, passed budget/box/carbon-cap assertions and produced the visually inspected [plot](qp-carbon-cap.png). The API documentation includes the same fixed-structure rules and an executable usage block.

## Engineering timing

Ten changed return vectors per batch, fixed dense positive-definite covariance, sum-to-one budget, carbon-like inequality and long-only bounds; 10/50/100 assets. Before timing, every objective for both APIs was checked against an independently constructed CLARABEL problem. Maximum objective gap was 1.07e-8 and maximum constraint violation 1.74e-8. Full inputs, environment and source hash are recorded in [results](qp-benchmark.json); [script](qp_benchmark.py) and [log](qp-benchmark.log) are retained.

| Assets | Rebuild, ms / batch | Reuse, cold solver | Reuse, warm solver | Warm speedup |
|---|---:|---:|---:|---:|
| 10 | 26.81 | 9.45 | 6.86 | 3.91x |
| 50 | 35.47 | 15.86 | 11.33 | 3.13x |
| 100 | 64.60 | 41.12 | 29.81 | 2.17x |

Five repetitions after warm-up; medians shown. Construction and first-solve costs are reported separately in JSON and excluded here. Measurements ran locally while other package work could be active; these are workload observations, not CI performance thresholds or guarantees. Fixed matrices are essential to this measured benefit. High-level portfolio callers are not automatically cached.

# Portfolio QP integration — 2026-12-21

`mvo_frontier`, `te_frontier`, `mvo_target_portfolio` and `te_target_portfolio`
now reuse one compiled QP per call. Their covariance matrices, constraints,
benchmark and penalties remain fixed while the linear return term changes.
The single-portfolio APIs keep their one-shot solver. Separate calls can use
different structures and never share mutable solver state.

A private shape adapter preserves the existing default budget, flattened
constraint values, one-row constraints and penalty-target conventions. Target
search boundaries start cold; interior solves use warm starts. Repeated and
out-of-order inputs retain their order and independent result arrays. Failed or
unbounded solves raise; unreachable target rules continue to return NaN results.
Every reused solution also passes the reusable solver’s independent feasibility check.

## Validation

[90 focused tests passed on each dependency profile](qp-validation.json),
including 24 new cases. These cover an independent KKT solution, constrained
and penalized one-shot comparisons, scalar and empty grids, duplicate points,
unbounded/infeasible solves, later-call recovery and target-boundary behavior.
Both environments explicitly imported the current `src` checkout. Ruff,
formatting and mypy checks passed for the changed source files.

The minimum profile retains 1,253 CVXPY 1.6/OSQP `polish` deprecation notices,
two warnings from deliberately infeasible solves and one existing SLSQP bound
clipping warning. These are captured in [the minimum log](qp-tests-minimum.log);
they were not globally suppressed. [Current-profile log](qp-tests-current.log).

## End-to-end timing

The [benchmark](qp-benchmark.py) includes QP construction, compilation and the
first solve in every timed call. It alternates baseline/reuse order and takes
the median of three repetitions after initializing shared solver imports.
The target-search baseline uses the same boundary and bisection policy, but
creates a one-shot QP for every evaluation.

| Workload | Assets | Points/targets | One-shot median (ms) | Reused median (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| mvo_frontier | 4 | 40 | 102.12 | 32.46 | 3.15x |
| mvo_frontier | 24 | 80 | 215.76 | 78.40 | 2.75x |
| te_frontier | 24 | 80 | 216.97 | 74.08 | 2.93x |
| mvo_targets | 8 | 4 | 182.04 | 57.77 | 3.15x |
| te_targets | 8 | 4 | 167.12 | 51.10 | 3.27x |

Across these workloads, the maximum absolute weight difference was 2.68e-07; the maximum independently measured constraint violation was 1.9e-08.

[Raw timings, dependency versions and source hashes](qp-timings.json) preserve
the measured context. These local synthetic workloads do not establish a
universal speedup; no timing threshold is enforced in tests. No covariance-
changing sweep or varying penalty structure is automatically cached.

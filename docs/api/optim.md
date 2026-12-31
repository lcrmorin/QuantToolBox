# `quanttoolbox.optim`

See [projections and penalties](../examples/projections.md),
[portfolio constraints](../examples/constraints.md) and
[turnover limits](../examples/mean_variance.md#turnover).

## `optim.proximal` / `optim.projection`

Use the projection functions for norm, box, turnover and linear constraints.
Dykstra's algorithm combines projections when several constraints apply.

::: quanttoolbox.optim.proximal

::: quanttoolbox.optim.projection

<a id="examples"></a>

### Combining constraints

??? example "Projection onto intersecting constraints — optim/proximal1.py"
    ```python
    --8<-- "examples/optim/proximal1.py"
    ```

??? example "Penalty versus turnover budget — optim/prox_turnover1.py"
    ```python
    --8<-- "examples/optim/prox_turnover1.py"
    ```

## `optim.quadprog` (`solve_qp`, `ReusableQP`)

Use `solve_qp` for one quadratic program. For a sequence with fixed
matrices, `ReusableQP` uses [CVXPY parameters](https://www.cvxpy.org/tutorial/dpp/index.html)
to reuse compilation. Each call to `solve` can change the linear objective,
constraint right-hand sides and existing bounds. Warm starts are on by
default. Set `warm_start=False` to reuse compilation with fresh solver state.

### Repeated allocations with the same covariance and constraint rows

```python
import numpy as np
from quanttoolbox.optim.quadprog import ReusableQP

cov = np.array([[0.04, 0.01], [0.01, 0.09]])
intensity = np.array([[20.0, 100.0]])
problem = ReusableQP(
    cov,
    default_budget_constraint=True,
    c_ineq=intensity,
    d_ineq=np.array([80.0]),
    lb=0.0,
    ub=1.0,
)
mu = np.array([0.04, 0.08])
weights = problem.solve(mu, d_ineq=np.array([50.0]))
print(weights, problem.last_info)
# This call uses the original cap of 80, not the preceding override of 50.
weights_at_original_cap = problem.solve(mu)
```

Construction copies the matrices, default vectors and any fixed ridge, L1
or turnover terms. Covariance and matrix ridge weights must be positive
semidefinite. Negative eigenvalues with magnitude at most
`10 * machine_epsilon * n * spectral_radius` are projected to zero.
Larger violations are rejected.

Construct a new object for a different matrix, penalty, turnover budget
or pattern of finite bounds. Give each worker its own instance.
`mvo_portfolio` and `te_portfolio` call `solve_qp` for individual allocations.
Their [frontiers and target searches](portfolio.md#portfoliomean_variance)
reuse a problem within each call while the structure stays fixed.

Invalid updates clear `last_info` and raise `ValueError` before parameters
change. Solver failures, infeasibility and unboundedness raise `RuntimeError`.
A failed solve never returns an earlier solution. After a solver attempt,
`last_info` reports the solver, status, objective and independently
calculated constraint violation.
The default absolute feasibility tolerance is `1e-7` in the supplied constraint
units. An OSQP result that fails this check triggers a CLARABEL fallback.
Check both feasibility and solver status before using the result.

::: quanttoolbox.optim.quadprog

<a id="examples_1"></a>

### Varying a constraint while keeping the matrices fixed

??? example "Reusing a portfolio QP as the carbon cap changes — optim/reusable_qp.py"
    ```python
    --8<-- "examples/optim/reusable_qp.py"
    ```

## `optim.bisection`

Supply a continuous function and one or more sign-changing brackets.
`bisection` returns exact endpoint roots and tests the absolute bracket
width against `BisectionConfig.tol`. An unbracketed root, nonfinite
evaluation or exhausted iteration budget yields NaN for the affected
element. The [root-finding example](../examples/interpolation.md)
separates this tolerance from interpolation error.

`bisection2` carries state between calls to `f(x, z)`, which returns
`(y, next_z)`. When any roots succeed, a final evaluation uses those roots
and the original lower bounds for failed elements. Ignore the corresponding
state for failed elements. See the [comparison with SciPy's elementwise solver](../library_alternatives.md#optimization-optim)
for differences in failure reporting and state handling.

<a id="linear-equality-constraints"></a>

<a id="examples_2"></a>

### Converting between explicit and implicit equalities

An equality can also reduce the number of variables. Fix the first
coordinate of an eight-dimensional vector at 1. The constraint `C @ x = c`
leaves seven free coordinates in `x = R @ u + offset`.

```python
import numpy as np
from quanttoolbox.optim.bisection import explicit_to_implicit, implicit_to_explicit

C = np.eye(1, 8)
c = np.array([1.])
R, offset = explicit_to_implicit(C, c)
x = R @ np.arange(7.) + offset
C2, c2 = implicit_to_explicit(R, offset)
np.testing.assert_allclose(C @ x, c)
np.testing.assert_allclose(C2 @ x, c2)
```

Different bases can describe the same set of points. Compare the residuals
in the two equations to check that the reconstructed vector satisfies both.

??? example "Equality constraints as free coordinates — optim/explicit2.py"
    ```python
    --8<-- "examples/optim/explicit2.py"
    ```

??? example "Fixing selected coefficients at zero — optim/explicit3.py"
    ```python
    --8<-- "examples/optim/explicit3.py"
    ```

::: quanttoolbox.optim.bisection

## `optim.l1_minimize`

`solve_l1_linear_program` uses an exact linear program to minimize a
weighted sum of absolute deviations from a reference allocation.
`minimize_l1_objective` applies SLSQP directly to the nonsmooth objective.

::: quanttoolbox.optim.l1_minimize

### Exact transformed-L1 objectives

Combine rectangular exposure operators, duration equality, carbon caps
and box bounds. Inspect `success` and constraint residuals before using
the solution.

```python
import numpy as np
from quanttoolbox.optim.l1_minimize import solve_l1_linear_program

benchmark = np.array([0.3, 0.4, 0.3])
duration = np.array([1.0, 2.0, 4.0])
carbon = np.array([10.0, 2.0, 1.0])
result = solve_l1_linear_program(
    benchmark, [0.5], [None],
    a_eq=np.vstack([np.ones(3), duration]),
    b_eq=np.array([1.0, duration @ benchmark]),
    a_ub=carbon[None, :], b_ub=np.array([3.5]),
)
if not result.success:
    raise RuntimeError(result.message)
print(result.x, result.fun)
```

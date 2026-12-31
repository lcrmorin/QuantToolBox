# `quanttoolbox.optim`

See [projections and penalties](../examples/projections.md),
[portfolio constraints](../examples/constraints.md) and
[turnover limits](../examples/mean_variance.md#turnover).

## `optim.proximal` / `optim.projection`

!!! info "Python alternatives"
    **Keep** — [`pyproximal`](https://github.com/PyLops/pyproximal) covers some overlapping norm/constraint proximal operators, but is oriented toward signal-processing/inverse-problems use cases, not portfolio constraints (turnover, combined Dykstra-projected linear+box systems). No strong off-the-shelf equivalent for this exact operator set.

::: quanttoolbox.optim.proximal

::: quanttoolbox.optim.projection

### Examples

??? example "Proximal projection under bounds, (in)equalities, and combined constraints — optim/proximal1.py"
    ```python
    --8<-- "examples/optim/proximal1.py"
    ```

??? example "Proximal-L1 vs. two L1-ball-projection turnover algorithms — optim/prox_turnover1.py"
    ```python
    --8<-- "examples/optim/prox_turnover1.py"
    ```

## `optim.quadprog` (`solve_qp`, `ReusableQP`)

!!! info "Python alternatives"
    **Implemented**: `solve_qp` delegates optimization to CVXPY. `ReusableQP`
    uses [CVXPY parameters and DPP](https://www.cvxpy.org/tutorial/dpp/index.html)
    to reuse compilation when the matrices stay fixed. Its `solve` method can
    change the linear objective, constraint right-hand sides and existing bounds.
    Solver warm starts are enabled by default; `warm_start=False` retains
    compilation reuse while disabling solver-state reuse.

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

Construction copies the matrices, default vectors and any fixed ridge, L1 or
turnover terms. Covariance and matrix ridge weights must be positive semidefinite:
negative eigenvalues larger than a machine-precision allowance are rejected;
those within `10 * machine_epsilon * n * spectral_radius` are explicitly projected
to zero. To change a matrix, penalty, turnover budget or which bound
entries are finite, construct a new object. There is no global cache, and each
worker should have its own instance. This API is useful for a frontier or target
sweep; high-level portfolio functions continue to use the one-off interface.

Invalid updates raise `ValueError` before changing parameters. Solver failures,
infeasibility and unboundedness raise `RuntimeError`; an earlier solution is
never returned. `last_info` reports the latest attempted solver, status,
objective and independently calculated constraint violation. The default
absolute feasibility tolerance is `1e-7` in the supplied constraint units.
An OSQP result that fails this check triggers the CLARABEL fallback. These
checks complement solver optimality status; they do not prove optimality alone.

::: quanttoolbox.optim.quadprog

### Examples

??? example "Tightening a portfolio's carbon cap with a reusable QP — optim/reusable_qp.py"
    ```python
    --8<-- "examples/optim/reusable_qp.py"
    ```

??? example "Mean-variance optimization plus ridge/lasso-penalized portfolios — rpb/test_lasso1.py"
    ```python
    --8<-- "examples/rpb/test_lasso1.py"
    ```

??? example "Mixed ridge+lasso penalties toward two different target vectors — rpb/test_lasso5.py"
    ```python
    --8<-- "examples/rpb/test_lasso5.py"
    ```

??? example "Ridge, lasso, and mixed-norm penalized portfolios — rpb/test_lasso3.py"
    ```python
    --8<-- "examples/rpb/test_lasso3.py"
    ```

## `optim.bisection`

!!! info "Python alternatives"
    **Compare**: `scipy.optimize.brentq` provides a compiled scalar bracketing solver, while [`scipy.optimize.elementwise.find_root`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.elementwise.find_root.html) supports broadcast arrays and per-element status. Keep the current API until supported SciPy versions, tolerance/failure semantics and stateful `bisection2` evaluation have been compared. Array broadcasting alone is no longer a missing SciPy capability.

The [root-finding example](../examples/interpolation.md) separates
the bisection tolerance from the error in the interpolated curve.

::: quanttoolbox.optim.bisection

### Examples

??? example "Explicit-to-implicit conversion for three simultaneous restrictions — optim/explicit3.py"
    ```python
    --8<-- "examples/optim/explicit3.py"
    ```

??? example "Explicit/implicit constraint round-trip, plus a design() demo — optim/explicit2.py"
    ```python
    --8<-- "examples/optim/explicit2.py"
    ```

## `optim.l1_minimize`

Minimize a smooth approximation to an L1 objective under linear constraints.

::: quanttoolbox.optim.l1_minimize

### Exact transformed-L1 objectives

`solve_l1_linear_program` minimizes a weighted sum of absolute linear exposures
around a reference allocation. Rectangular exposure operators, duration equality,
carbon caps and box bounds can be combined. Its epigraph LP supplies a global
optimum when successful; `minimize_l1_objective` remains the direct SLSQP
comparison. Always inspect the returned `success` and constraint residuals.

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

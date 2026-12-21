"""Quadratic programming: a general QP solver plus ridge/lasso/turnover
penalized variants, and the closed-form QP-on-a-hyperplane solution.

Ported from QuantToolBox/optim/{quadprog_bc_ccd,quadprog_lasso,
quadprog_ridge,quadprog_turnover,quadprog_mixed_norm,
quadprog_mixed2_norm,qp_hyperplane}.m

Translation notes -- this is the single biggest architectural
simplification in the whole port:

MATLAB's Optimization Toolbox ``quadprog`` cannot express an L1 penalty
term directly, so the original toolbox works around this with a
"variable-splitting" trick: introduce two extra non-negative variable
blocks per L1 term (x = x+ - x-), turning each lasso/mixed-norm/turnover
problem into a *bigger*, purely-quadratic QP that quadprog can solve. This
produces four near-duplicate ~100-line MATLAB functions
(quadprog_lasso/ridge/mixed_norm/mixed2_norm), each hand-building the
block matrices for a different combination of penalties.

``cvxpy`` supports L1/L2 norm terms and turnover (L1-ball) constraints
*natively* in its objective/constraint DSL, so none of that
variable-splitting machinery is needed here. All four MATLAB functions
above collapse into one function, ``solve_qp``, parameterized by which
penalty terms and constraints are supplied:

    solve_qp(q, r)                                    # plain QP  (replaces quadprog_ridge with no penalty)
    solve_qp(q, r, ridge_penalty=(gamma, x_target))    # replaces quadprog_ridge
    solve_qp(q, r, lasso_penalty=(gamma, x_target))    # replaces quadprog_lasso
    solve_qp(q, r, ridge_penalty=..., lasso_penalty=...)  # replaces quadprog_mixed_norm
    solve_qp(q, r, turnover=(x0, tau))                 # replaces the turnover-constrained
                                                        # branch of quadprog_turnover

(``quadprog_mixed2_norm``'s "two separate lasso/ridge penalties toward two
different targets" case is representable by simply adding the two ridge
penalties together algebraically, since ridge penalties toward different
targets combine into a single quadratic form -- not separately exposed as
a distinct code path here.)

The objective throughout is ``0.5 * x'Qx - R'x`` (MATLAB's convention,
note the *minus* sign on the linear term), matching every one of the
original functions' calling convention.

``quadprog_bc_ccd`` (box-constrained QP via cyclical coordinate descent)
is preserved as a separate, dependency-free NumPy implementation since
it's a genuinely different (iterative, matrix-free-friendly) algorithm
worth keeping available alongside the cvxpy path.

``qp_hyperplane`` (closed-form QP with a single equality constraint) has
an exact closed-form Lagrangian solution and needs no solver at all.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cvxpy as cp
import numpy as np


def _qp_objective(x, q, r, ridge_penalty, lasso_penalty):
    """Build the shared objective for one-off and reusable problems."""
    objective = 0.5 * cp.quad_form(x, cp.psd_wrap(q)) - r @ x
    if ridge_penalty is not None:
        gamma, x_target = ridge_penalty
        gamma = np.asarray(gamma, dtype=float)
        x_target = np.asarray(x_target, dtype=float).flatten()
        if gamma.ndim == 0:
            objective = objective + gamma.item() * cp.sum_squares(x - x_target)
        elif gamma.ndim == 1:
            objective = objective + cp.sum(cp.multiply(gamma, cp.square(x - x_target)))
        else:
            objective = objective + cp.quad_form(x - x_target, cp.psd_wrap(gamma))
    if lasso_penalty is not None:
        gamma, x_target = lasso_penalty
        gamma = np.asarray(gamma, dtype=float)
        x_target = np.asarray(x_target, dtype=float).flatten()
        if gamma.ndim == 0:
            objective = objective + gamma.item() * cp.norm1(x - x_target)
        else:
            objective = objective + cp.sum(cp.multiply(gamma, cp.abs(x - x_target)))
    return objective


def solve_qp(
    q: np.ndarray,
    r: np.ndarray,
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    c_ineq: np.ndarray | None = None,
    d_ineq: np.ndarray | None = None,
    lb: np.ndarray | float | None = None,
    ub: np.ndarray | float | None = None,
    ridge_penalty: tuple[np.ndarray | float, np.ndarray] | None = None,
    lasso_penalty: tuple[np.ndarray | float, np.ndarray] | None = None,
    turnover: tuple[np.ndarray, float] | None = None,
    default_budget_constraint: bool = False,
) -> np.ndarray:
    """Solve min 0.5*x'Qx - R'x subject to the given constraints and
    optional ridge/lasso penalty terms and turnover budget.

    Original: optim/{quadprog_lasso,quadprog_ridge,quadprog_turnover,
    quadprog_mixed_norm,quadprog_mixed2_norm}.m (consolidated -- see
    module docstring)

    Parameters
    ----------
    q, r : QP objective 0.5*x'Qx - R'x.
    a_eq, b_eq : equality constraints A_eq @ x == B_eq.
    c_ineq, d_ineq : inequality constraints C_ineq @ x <= D_ineq.
    lb, ub : box bounds.
    ridge_penalty : (gamma, x_target) adds gamma * ||x - x_target||_2^2 to
        the objective. gamma may be a scalar, a vector (diagonal), or a
        full matrix.
    lasso_penalty : (gamma, x_target) adds gamma' * |x - x_target| to the
        objective (elementwise L1, gamma may be scalar or vector).
    turnover : (x0, tau) constrains ||x - x0||_1 <= tau.
    default_budget_constraint : if True and a_eq/b_eq are not given, adds
        the default sum(x) == 1 budget constraint (matches the original's
        ``isscalar(A) && A==0`` sentinel convention).
    """
    q = np.asarray(q, dtype=float)
    r = np.asarray(r, dtype=float).flatten()
    n = q.shape[0]

    x = cp.Variable(n)
    objective = _qp_objective(x, q, r, ridge_penalty, lasso_penalty)

    constraints = []
    if a_eq is not None:
        constraints.append(
            np.asarray(a_eq, dtype=float) @ x == np.asarray(b_eq, dtype=float).flatten()
        )
    elif default_budget_constraint:
        constraints.append(cp.sum(x) == 1)

    if c_ineq is not None:
        constraints.append(
            np.asarray(c_ineq, dtype=float) @ x <= np.asarray(d_ineq, dtype=float).flatten()
        )

    if lb is not None:
        constraints.append(x >= lb)
    if ub is not None:
        constraints.append(x <= ub)

    if turnover is not None:
        x0, tau = turnover
        constraints.append(cp.norm1(x - np.asarray(x0, dtype=float).flatten()) <= tau)

    problem = cp.Problem(cp.Minimize(objective), constraints)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            # Use tighter primal/dual tolerances than OSQP's defaults so
            # downstream feasibility checks can trust portfolio constraints.
            problem.solve(solver=cp.OSQP, eps_abs=1e-8, eps_rel=1e-8)
        except cp.error.SolverError:
            # A numerical solver exception should still allow the fallback.
            pass

        if problem.status not in ("optimal", "optimal_inaccurate"):
            # the default solver (OSQP) can struggle with poorly-conditioned
            # or rank-deficient Q (e.g. block-structured QPs like
            # epsilon-insensitive SVM regression's stacked [[Q,-Q],[-Q,Q]]);
            # CLARABEL is a robust interior-point fallback for exactly this
            # kind of case.
            try:
                problem.solve(solver=cp.CLARABEL)
            except cp.error.SolverError as exc:
                raise RuntimeError(f"solve_qp: solver failed: {exc}") from exc

    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"solve_qp: solver did not converge (status={problem.status})")

    if x.value is None:
        raise RuntimeError("solve_qp: solver returned no solution")

    return np.asarray(x.value, dtype=float)


def _fixed_array(value, name, shape=None):
    result = np.array(value, dtype=float, copy=True)
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    result.setflags(write=False)
    return result


def _psd_matrix(value, name, n=None):
    result = _fixed_array(value, name)
    if result.ndim != 2 or result.shape[0] == 0 or result.shape[0] != result.shape[1]:
        raise ValueError(f"{name} must be a nonempty square matrix")
    if n is not None and result.shape != (n, n):
        raise ValueError(f"{name} must have shape {(n, n)}")
    scale = max(1.0, float(np.max(np.abs(result))))
    if not np.allclose(result, result.T, atol=1e-12 * scale, rtol=0):
        raise ValueError(f"{name} must be symmetric")
    result = _fixed_array((result + result.T) / 2, name)
    eigenvalues, eigenvectors = np.linalg.eigh(result)
    roundoff = 10 * np.finfo(float).eps * len(result) * np.max(np.abs(eigenvalues))
    if eigenvalues[0] < -roundoff:
        raise ValueError(f"{name} must be positive semidefinite")
    if eigenvalues[0] < 0:
        # A PSD assertion must never hide unchanged negative curvature. Treat
        # only machine-scale negative eigenvalues as roundoff, and explicitly
        # project those to zero before constructing the convex expression.
        result = _fixed_array((eigenvectors * np.maximum(eigenvalues, 0)) @ eigenvectors.T, name)
    return result


def _fixed_penalty(penalty, name, n, matrix_allowed):
    if penalty is None:
        return None
    gamma, target = penalty
    gamma = _fixed_array(gamma, f"{name} weight")
    if gamma.ndim == 2 and matrix_allowed:
        gamma = _psd_matrix(gamma, f"{name} weight", n)
    elif gamma.ndim not in (0, 1) or (gamma.ndim == 1 and gamma.shape != (n,)):
        raise ValueError(f"{name} weight must be a scalar or a vector of length {n}")
    elif np.any(gamma < 0):
        raise ValueError(f"{name} weight must be nonnegative")
    return gamma, _fixed_array(target, f"{name} target", (n,))


def _box_vector(value, name, n):
    if value is None:
        value = -np.inf if name == "lb" else np.inf
    result = np.asarray(value, dtype=float)
    if result.ndim == 0:
        result = np.full(n, result.item())
    if result.shape != (n,):
        raise ValueError(f"{name} must be a scalar or a vector of length {n}")
    if np.any(np.isnan(result)) or np.any(
        np.isposinf(result) if name == "lb" else np.isneginf(result)
    ):
        raise ValueError(f"{name} contains NaN or an infinity facing the wrong direction")
    result = result.copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class QPDiagnostics:
    """Diagnostics for the most recent attempted reusable solve.

    An optimal status is accepted only with a finite solution whose independently
    measured maximum absolute constraint violation is within the requested
    tolerance. Invalid inputs clear ``ReusableQP.last_info`` instead.
    """

    status: str
    solver: str
    objective_value: float | None
    max_constraint_violation: float | None


class ReusableQP:
    """Compile a convex QP once, then update its linear term and constraint values.

    Uses the same ``0.5*x'Qx - R'x`` objective and fixed ridge/L1/turnover
    expressions as :func:`solve_qp`. ``q``, equality/inequality matrices,
    penalty terms and turnover are copied at construction. Changing them requires
    a new instance. Only ``r``, equality/inequality right-hand sides and the values
    of already-finite box bounds can change in :meth:`solve`.

    Missing solve-time overrides always use the construction values, not the
    previous call's overrides. Bound entries must stay finite or unbounded in the
    same positions. This makes reuse explicit without silently changing structure.

    CVXPY caches a DPP-compliant problem; OSQP warm starts are enabled by default.
    CLARABEL is tried if OSQP fails or returns an infeasible candidate. Every
    accepted result has a successful solver status and a separate absolute
    constraint-residual check. ``feasibility_tol`` is in the units of the supplied
    constraints; scale rows appropriately. Solver status is still needed for
    optimality: the residual check by itself proves only numerical feasibility.

    The instance has mutable solver state and is not safe for concurrent calls.
    Use one instance per worker. No global cache or new dependency is introduced.

    Parameters follow :func:`solve_qp`, except that ``r`` is supplied to
    :meth:`solve`. Matrices must be finite and ``q`` positive semidefinite;
    constraint right-hand sides must be one-dimensional. Bounds may be scalar.
    In ``q`` and matrix ridge weights, negative eigenvalues within
    ``10 * machine_epsilon * n * spectral_radius`` are treated as roundoff and
    explicitly projected to zero. Larger negative eigenvalues are rejected.
    """

    def __init__(
        self,
        q: np.ndarray,
        *,
        a_eq: np.ndarray | None = None,
        b_eq: np.ndarray | None = None,
        c_ineq: np.ndarray | None = None,
        d_ineq: np.ndarray | None = None,
        lb: np.ndarray | float | None = None,
        ub: np.ndarray | float | None = None,
        ridge_penalty: tuple[np.ndarray | float, np.ndarray] | None = None,
        lasso_penalty: tuple[np.ndarray | float, np.ndarray] | None = None,
        turnover: tuple[np.ndarray, float] | None = None,
        default_budget_constraint: bool = False,
        feasibility_tol: float = 1e-7,
    ):
        self._q = _psd_matrix(q, "q")
        self._n = self._q.shape[0]
        if not np.isfinite(feasibility_tol) or feasibility_tol <= 0:
            raise ValueError("feasibility_tol must be finite and positive")
        self._feasibility_tol = float(feasibility_tol)
        if a_eq is None and default_budget_constraint:
            if b_eq is not None:
                raise ValueError(
                    "b_eq requires a_eq; use solve(b_eq=...) to change the default budget"
                )
            a_eq, b_eq = np.ones((1, self._n)), np.ones(1)
        self._matrices = {}
        self._defaults = {}
        for matrix, rhs, matrix_name, rhs_name in (
            (a_eq, b_eq, "a_eq", "b_eq"),
            (c_ineq, d_ineq, "c_ineq", "d_ineq"),
        ):
            if (matrix is None) != (rhs is None):
                raise ValueError(f"{matrix_name} and {rhs_name} must be supplied together")
            if matrix is not None:
                value = _fixed_array(matrix, matrix_name)
                if value.ndim != 2 or value.shape[0] == 0 or value.shape[1] != self._n:
                    raise ValueError(
                        f"{matrix_name} must have positive row count and {self._n} columns"
                    )
                self._matrices[rhs_name] = value
                self._defaults[rhs_name] = _fixed_array(rhs, rhs_name, (value.shape[0],))
        self._defaults["lb"] = _box_vector(lb, "lb", self._n)
        self._defaults["ub"] = _box_vector(ub, "ub", self._n)
        if np.any(self._defaults["lb"] > self._defaults["ub"]):
            raise ValueError("lb must not exceed ub")
        self._bound_masks = {name: np.isfinite(self._defaults[name]) for name in ("lb", "ub")}
        ridge_penalty = _fixed_penalty(ridge_penalty, "ridge_penalty", self._n, True)
        lasso_penalty = _fixed_penalty(lasso_penalty, "lasso_penalty", self._n, False)
        self._turnover = None
        if turnover is not None:
            x0, tau = turnover
            if not np.isfinite(tau) or tau < 0:
                raise ValueError("turnover budget must be finite and nonnegative")
            self._turnover = _fixed_array(x0, "turnover target", (self._n,)), float(tau)

        self._x = cp.Variable(self._n)
        self._r = cp.Parameter(self._n)
        objective = _qp_objective(self._x, self._q, self._r, ridge_penalty, lasso_penalty)
        self._parameters = {}
        constraints = []
        for name, matrix in self._matrices.items():
            parameter = cp.Parameter(matrix.shape[0])
            self._parameters[name] = parameter
            expression = matrix @ self._x
            constraints.append(
                expression == parameter if name == "b_eq" else expression <= parameter
            )
        for name, mask in self._bound_masks.items():
            if mask.any():
                parameter = cp.Parameter(int(mask.sum()))
                self._parameters[name] = parameter
                value = self._x[mask]
                constraints.append(value >= parameter if name == "lb" else value <= parameter)
        if self._turnover is not None:
            x0, tau = self._turnover
            constraints.append(cp.norm1(self._x - x0) <= tau)
        self._problem = cp.Problem(cp.Minimize(objective), constraints)
        if not self._problem.is_dpp():
            raise ValueError("ReusableQP requires a convex DPP-compliant problem")
        self.last_info: QPDiagnostics | None = None

    def _values(self, b_eq, d_ineq, lb, ub):
        values = dict(self._defaults)
        for name, override in (("b_eq", b_eq), ("d_ineq", d_ineq), ("lb", lb), ("ub", ub)):
            if override is None:
                continue
            if name in ("lb", "ub"):
                value = _box_vector(override, name, self._n)
                if not np.array_equal(np.isfinite(value), self._bound_masks[name]):
                    raise ValueError(
                        f"{name} finite-bound positions changed; create a new ReusableQP"
                    )
            else:
                if name not in values:
                    raise ValueError(f"{name} cannot be added; create a new ReusableQP")
                value = _fixed_array(override, name, values[name].shape)
            values[name] = value
        if np.any(values["lb"] > values["ub"]):
            raise ValueError("lb must not exceed ub")
        return values

    def _violation(self, x, values):
        violation = 0.0
        for name, matrix in self._matrices.items():
            residual = matrix @ x - values[name]
            if not np.all(np.isfinite(residual)):
                return np.inf
            if name == "b_eq":
                residual = np.abs(residual)
            violation = max(violation, float(np.max(residual)))
        violation = max(violation, float(np.max(values["lb"] - x)), float(np.max(x - values["ub"])))
        if self._turnover is not None:
            x0, tau = self._turnover
            violation = max(violation, float(np.sum(np.abs(x - x0)) - tau))
        return violation

    def solve(
        self,
        r: np.ndarray,
        *,
        b_eq: np.ndarray | None = None,
        d_ineq: np.ndarray | None = None,
        lb: np.ndarray | float | None = None,
        ub: np.ndarray | float | None = None,
        warm_start: bool = True,
    ) -> np.ndarray:
        """Return a fresh solution array or raise; never return a previous solution.

        Overrides apply only to this call. Invalid updates raise ``ValueError``
        before any CVXPY parameter is changed. Numerical, infeasible and unbounded
        failures raise ``RuntimeError`` and clear the exposed candidate value.
        ``last_info`` describes the final solver attempt, or is ``None`` for
        invalid inputs. Use ``warm_start=False`` to disable solver-state reuse
        while retaining the compiled expression structure.
        """
        self.last_info = None
        linear = _fixed_array(r, "r", (self._n,))
        values = self._values(b_eq, d_ineq, lb, ub)
        self._r.value = linear
        for name, parameter in self._parameters.items():
            parameter.value = (
                values[name][self._bound_masks[name]] if name in ("lb", "ub") else values[name]
            )

        errors = []
        for solver, options in (
            (cp.OSQP, {"eps_abs": 1e-8, "eps_rel": 1e-8}),
            (cp.CLARABEL, {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}),
        ):
            # Clearing the exposed value prevents stale candidates after an
            # exception; CVXPY's solver cache still supplies legitimate warm starts.
            self._x.value = None
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", category=PendingDeprecationWarning, module="osqp.*"
                    )
                    self._problem.solve(
                        solver=solver, warm_start=warm_start, enforce_dpp=True, **options
                    )
            except cp.error.SolverError as exc:
                self.last_info = QPDiagnostics("solver_error", solver, None, None)
                errors.append(f"{solver}: {exc}")
                continue
            candidate = self._x.value
            status = self._problem.status
            finite = candidate is not None and np.all(np.isfinite(candidate))
            violation = self._violation(candidate, values) if finite else None
            objective = (
                float(self._problem.value) if finite and np.isfinite(self._problem.value) else None
            )
            self.last_info = QPDiagnostics(status, solver, objective, violation)
            if (
                status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
                and objective is not None
                and violation is not None
                and np.isfinite(violation)
                and violation <= self._feasibility_tol
            ):
                return np.array(candidate, dtype=float, copy=True)
            errors.append(f"{solver}: status={status}, constraint_violation={violation}")
        self._x.value = None
        raise RuntimeError("ReusableQP.solve failed: " + "; ".join(errors))


def qp_bc_ccd(
    q: np.ndarray,
    r: np.ndarray,
    x_minus: np.ndarray | float | None = None,
    x_plus: np.ndarray | float | None = None,
    x_init: np.ndarray | None = None,
    n_iters: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Box-constrained QP (min 0.5*x'Qx - R'x s.t. x_minus <= x <= x_plus)
    via cyclical coordinate descent -- a lightweight, dependency-free
    alternative to solve_qp for this specific (box-only) case.

    A missing lower or upper bound leaves that side unbounded.

    Original: optim/quadprog_bc_ccd.m
    """
    q = np.asarray(q, dtype=float)
    r = np.asarray(r, dtype=float).flatten()
    n = q.shape[0]

    x = (
        np.asarray(x_init, dtype=float).copy()
        if x_init is not None and np.asarray(x_init).shape[0] == n
        else np.linalg.solve(q, r)
    )

    # Missing sides are unbounded; normalize both before coordinate updates.
    lower = (
        np.full(n, -np.inf)
        if x_minus is None
        else np.broadcast_to(np.asarray(x_minus, dtype=float), (n,)).copy()
    )
    upper = (
        np.full(n, np.inf)
        if x_plus is None
        else np.broadcast_to(np.asarray(x_plus, dtype=float), (n,)).copy()
    )
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
        raise ValueError("Box bounds must not contain NaN and lower must not exceed upper")
    x = np.clip(x, lower, upper)

    x_path = np.zeros((n_iters, n))
    for it in range(n_iters):
        x_path[it] = x
        for i in range(n):
            new_x = x.copy()
            new_x[i] = 0.0
            new_x[i] = (r[i] - 0.5 * new_x @ q[:, i] - 0.5 * q[i, :] @ new_x) / q[i, i]
            new_x[i] = np.clip(new_x[i], lower[i], upper[i])
            x = new_x

    return x, x_path


def qp_hyperplane(
    q: np.ndarray, r: np.ndarray, a: np.ndarray, b: float
) -> tuple[np.ndarray, float]:
    """Closed-form solution of min 0.5*x'Qx - R'x s.t. a'x = b (single
    equality constraint), via the Lagrangian stationary conditions.

    Original: optim/qp_hyperplane.m

    Returns (x, lagrange_multiplier).
    """
    q = np.asarray(q, dtype=float)
    r = np.asarray(r, dtype=float).flatten()
    a = np.asarray(a, dtype=float).flatten()

    inv_q = np.linalg.inv(q)
    lagrange = (b - a @ inv_q @ r) / (a @ inv_q @ a)
    x = inv_q @ (r + lagrange * a)
    return x, lagrange

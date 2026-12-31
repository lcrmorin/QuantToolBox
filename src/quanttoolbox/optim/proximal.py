"""Proximal operators for norms and linear, box, and turnover constraints.

``proximal_l1`` is an alias for soft thresholding. Box projection uses
clipping, and equality projection uses a pseudoinverse. Combined constraints
use Dykstra's alternating projections. Configure iteration limits and
tolerances with ``ProximalConfig``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from quanttoolbox.config import ProximalConfig


def soft_thresholding(
    v: np.ndarray, lambda_minus: float, lambda_plus: float | None = None
) -> np.ndarray:
    """Soft-thresholding / proximal operator of the L1 norm.

    One-argument-lambda form: symmetric soft threshold, sign(v) * max(|v|-lambda, 0).
    Two-argument form: asymmetric threshold with separate positive/negative shrinkage.
    """
    v = np.asarray(v, dtype=float)
    if lambda_plus is None:
        lam = lambda_minus
        return np.sign(v) * np.maximum(np.abs(v) - lam, 0.0)
    positive_part = np.maximum(v - lambda_plus, 0.0)
    negative_part = np.maximum(-(v + lambda_minus), 0.0)
    return positive_part - negative_part


proximal_l1 = soft_thresholding  # alias, matches optim/proximal_L1.m


def _check_radius(radius: float) -> None:
    if np.ndim(radius) != 0 or not np.isfinite(radius) or radius < 0:
        raise ValueError("Radius or penalty must be a finite nonnegative scalar")


def _project_l2(v: np.ndarray, radius: float, center: np.ndarray | float = 0.0) -> np.ndarray:
    """Scale before taking the norm to avoid squaring extreme magnitudes."""
    displacement = v - center
    scale = np.max(np.abs(displacement))
    if scale == 0:
        return v.copy()
    direction = displacement / scale
    limit = radius / np.linalg.norm(direction)
    return v.copy() if scale <= limit else center + limit * direction


def proximal_l2(v: np.ndarray, lambda_: float) -> np.ndarray:
    """Shrink v toward the origin by at most lambda_ in Euclidean length."""
    _check_radius(lambda_)
    v = np.asarray(v, dtype=float)
    return v - _project_l2(v, lambda_)


def _water_level(v: np.ndarray, budget: float) -> tuple[float, float]:
    """Return the last level reached and the remaining cut per active entry."""
    levels = np.sort(v)[::-1]
    # Lower the largest k entries together until the next level is reached.
    # A gap beyond float range already exceeds every finite budget.
    with np.errstate(over="ignore"):
        costs = np.cumsum((levels[:-1] - levels[1:]) * np.arange(1, levels.size))
    index = np.searchsorted(costs, budget)
    spent = costs[index - 1] if index else 0.0
    return float(levels[index]), float((budget - spent) / (index + 1))


def proximal_max(v: np.ndarray, lambda_: float) -> np.ndarray:
    """Cap the largest entries so that their total reduction is lambda_.

    The maximum of a vector can be negative, so this cap may be below zero.
    """
    _check_radius(lambda_)
    v = _projection_vector(v)
    level, cut = _water_level(v, lambda_)
    return np.minimum(v, level - cut)


def proximal_linfinity(v: np.ndarray, lambda_: float) -> np.ndarray:
    """Cap absolute values, reaching zero when lambda_ >= the L1 norm of v."""
    v = _projection_vector(v)
    _check_radius(lambda_)
    magnitude = np.abs(v)
    with np.errstate(over="ignore"):
        if lambda_ >= magnitude.sum():
            return np.zeros_like(v)
    level, cut = _water_level(magnitude, lambda_)
    return np.sign(v) * np.minimum(magnitude, max(0.0, level - cut))


def proximal_bounds(v: np.ndarray, lb: np.ndarray | float, ub: np.ndarray | float) -> np.ndarray:
    """Projection onto a box [lb, ub] (closed-form clip)."""
    v = np.asarray(v, dtype=float)
    return np.clip(v, lb, ub)


def _projection_vector(v: np.ndarray) -> np.ndarray:
    """Require a finite, nonempty Euclidean vector."""
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or v.size == 0 or not np.all(np.isfinite(v)):
        raise ValueError("Projection input must be a nonempty finite one-dimensional vector")
    return v


def _projection_config(config: ProximalConfig | None) -> ProximalConfig:
    config = config or ProximalConfig()
    if (
        isinstance(config.max_iters, (bool, np.bool_))
        or not isinstance(config.max_iters, (int, np.integer))
        or config.max_iters < 1
        or not np.isfinite(config.tol)
        or config.tol <= 0
    ):
        raise ValueError("Projection needs max_iters >= 1 and a finite positive tolerance")
    return config


def _constraint_rows(a, b, n: int, equality: bool) -> tuple[np.ndarray, np.ndarray, bool]:
    """Normalize rows without squaring very small or very large coefficients."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.ndim != 2 or a.shape != (b.size, n):
        raise ValueError("Constraint matrix and right-hand side have incompatible shapes")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Linear constraints must be finite")
    row_scale = np.max(np.abs(a), axis=1)
    nonzero = row_scale > 0
    possible = bool(np.all(b[~nonzero] == 0 if equality else b[~nonzero] >= 0))
    a = a[nonzero] / row_scale[nonzero, None]
    with np.errstate(over="ignore"):
        b = b[nonzero] / row_scale[nonzero]
    row_norm = np.linalg.norm(a, axis=1)
    a = a / row_norm[:, None]
    b = b / row_norm
    if not np.all(np.isfinite(b)):
        raise ValueError("Normalized constraint exceeds floating-point range")
    return a, b, possible


def _linear_projectors(
    v: np.ndarray,
    config: ProximalConfig,
    a_eq=None,
    b_eq=None,
    c_ineq=None,
    d_ineq=None,
    lb=None,
    ub=None,
) -> tuple[list[Callable[[np.ndarray], np.ndarray]], bool]:
    """Build exact projections onto an affine set, individual halfspaces and a box."""
    projectors: list[Callable[[np.ndarray], np.ndarray]] = []
    possible = True
    if (a_eq is None) != (b_eq is None) or (c_ineq is None) != (d_ineq is None):
        raise ValueError("Each constraint matrix needs its corresponding right-hand side")
    if a_eq is not None:
        a, b, valid = _constraint_rows(a_eq, b_eq, v.size, equality=True)
        possible &= valid
        if b.size:
            inverse = np.linalg.pinv(a)
            residual = a @ (inverse @ b) - b
            possible &= bool(np.max(np.abs(residual)) <= config.tol * max(1.0, np.max(np.abs(b))))

            def project_affine(
                x: np.ndarray, a: np.ndarray = a, b: np.ndarray = b, inverse: np.ndarray = inverse
            ) -> np.ndarray:
                return x - inverse @ (a @ x - b)

            projectors.append(project_affine)
    if c_ineq is not None:
        c, d, valid = _constraint_rows(c_ineq, d_ineq, v.size, equality=False)
        possible &= valid
        for row, bound in zip(c, d, strict=True):

            def project_halfspace(
                x: np.ndarray, row: np.ndarray = row, bound: float = float(bound)
            ) -> np.ndarray:
                return x - max(float(row @ x - bound), 0.0) * row

            projectors.append(project_halfspace)
    if lb is not None or ub is not None:
        lower = np.broadcast_to(np.asarray(-np.inf if lb is None else lb, dtype=float), v.shape)
        upper = np.broadcast_to(np.asarray(np.inf if ub is None else ub, dtype=float), v.shape)
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
            raise ValueError("Bounds must not contain NaN")
        if np.any(lower > upper):
            raise ValueError("Lower bounds must not exceed upper bounds")
        possible &= bool(not np.any(np.isposinf(lower) | np.isneginf(upper)))

        def project_box(
            x: np.ndarray, lower: np.ndarray = lower, upper: np.ndarray = upper
        ) -> np.ndarray:
            return np.clip(x, lower, upper)

        projectors.append(project_box)
    return projectors, bool(possible)


def _dykstra_projection(
    v: np.ndarray,
    projectors: list[Callable[[np.ndarray], np.ndarray]],
    config: ProximalConfig,
) -> tuple[np.ndarray, int]:
    """Stop only after primal feasibility and the Dykstra dual state agree.

    Each correction is a normal to its set at that set's last projection.
    Their sum equals v-x. Their normal-cone residuals and support-value
    gap therefore check nearest-point optimality as well as feasibility.
    """
    x = v.copy()
    if not projectors:
        return x, 0
    corrections = np.zeros((len(projectors), v.size))
    points = np.zeros_like(corrections)
    for _ in range(config.max_iters):
        for i, project in enumerate(projectors):
            shifted = x + corrections[i]
            projected = project(shifted)
            if not np.all(np.isfinite(projected)):
                return x, -1
            correction = shifted - projected
            corrections[i] = correction
            points[i] = projected
            x = projected
        scale = max(1.0, float(np.max(np.abs(x))))
        tolerance = config.tol * scale
        feasible = all(np.max(np.abs(project(x) - x)) <= tolerance for project in projectors)
        stationary = feasible and all(
            np.max(np.abs(project(x + correction) - x)) <= tolerance
            for project, correction in zip(projectors, corrections, strict=True)
        )
        # Scale the primal-dual gap before dot products to avoid overflow.
        # Absolute terms cannot cancel while feasibility is only approximate.
        objective_scale = max(scale, float(np.max(np.abs(v))))
        scaled_x = x / objective_scale
        gap = sum(
            abs(float((correction / objective_scale) @ (point / objective_scale - scaled_x)))
            for correction, point in zip(corrections, points, strict=True)
        )
        displacement = scaled_x - v / objective_scale
        gap_tolerance = config.tol * max(
            (1.0 / objective_scale) ** 2, float(displacement @ displacement)
        )
        if feasible and stationary and np.isfinite(gap) and gap <= gap_tolerance:
            return x, 0
    return x, -1


def proximal_equality(v: np.ndarray, a_eq: np.ndarray, b_eq: np.ndarray) -> tuple[np.ndarray, int]:
    """Project onto {x : A_eq @ x == b_eq} using a pseudoinverse.

    Returns (x, 0) on success and (v, -1) for inconsistent equalities.
    Invalid shapes or nonfinite inputs raise ValueError.
    """
    v = _projection_vector(v)
    projectors, possible = _linear_projectors(v, ProximalConfig(), a_eq=a_eq, b_eq=b_eq)
    if not possible:
        return v.copy(), -1
    return (projectors[0](v) if projectors else v.copy()), 0


def proximal_inequality(
    v: np.ndarray, c_ineq: np.ndarray, d_ineq: np.ndarray, config: ProximalConfig | None = None
) -> tuple[np.ndarray, int]:
    """Project onto {x : C_ineq @ x <= D_ineq} by Dykstra halfspace cycles.

    Returns (x, 0) only when feasibility and the correction-state optimality
    checks converge. Returns the last iterate with retcode -1 on exhaustion
    or an infeasible intersection; that candidate is not a successful projection.
    Zero rows are harmless when their bounds permit zero, otherwise infeasible.
    """
    return proximal_linear_constraints(v, c_ineq=c_ineq, d_ineq=d_ineq, config=config)


def proximal_linear_constraints(
    v: np.ndarray,
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    c_ineq: np.ndarray | None = None,
    d_ineq: np.ndarray | None = None,
    lb: np.ndarray | float | None = None,
    ub: np.ndarray | float | None = None,
    config: ProximalConfig | None = None,
) -> tuple[np.ndarray, int]:
    """Project onto an affine set, halfspaces and optional one-sided box bounds.

    Dykstra's corrections are checked along with feasibility, normal-cone
    residuals and the primal-dual objective gap. Repeating an iterate alone
    does not establish convergence. Each halfspace is projected directly;
    there is no nested, potentially unfinished polyhedron solve.

    Returns (x, 0) on convergence, or (last_iterate, -1) when the constraints
    are inconsistent or max_iters is exhausted. A failed iterate is not a
    usable projection. Invalid input shapes, bounds or config raise ValueError.
    ``config.tol`` scales residuals by max(1, ||x||_infinity).
    """
    v = _projection_vector(v)
    config = _projection_config(config)
    projectors, possible = _linear_projectors(v, config, a_eq, b_eq, c_ineq, d_ineq, lb, ub)
    return _dykstra_projection(v, projectors, config) if possible else (v.copy(), -1)


def proximal_turnover(
    v: np.ndarray,
    a_eq: np.ndarray | None,
    b_eq: np.ndarray | None,
    c_ineq: np.ndarray | None,
    d_ineq: np.ndarray | None,
    lb: np.ndarray | float | None,
    ub: np.ndarray | float | None,
    x0: np.ndarray,
    tau: float | None,
    config: ProximalConfig | None = None,
) -> tuple[np.ndarray, int]:
    """Project onto linear/box constraints and ||x - x0||_1 <= tau.

    Uses the same feasibility and correction-state convergence checks as
    proximal_linear_constraints. Returns (x, 0) on convergence and
    (last_iterate, -1) on infeasibility or exhausted iterations.
    A zero turnover budget fixes x to x0; None omits the turnover set.
    """
    from quanttoolbox.optim.projection import projection_l1

    v = _projection_vector(v)
    config = _projection_config(config)
    projectors, possible = _linear_projectors(v, config, a_eq, b_eq, c_ineq, d_ineq, lb, ub)
    if tau is not None:
        x0 = _projection_vector(x0)
        if x0.shape != v.shape or not np.isfinite(tau) or tau < 0:
            raise ValueError("Turnover needs a matching center and a finite nonnegative radius")
        if tau == 0:
            projectors.append(lambda x: x0.copy())
        else:
            projectors.append(lambda x: x0 + projection_l1(x - x0, tau))
    return _dykstra_projection(v, projectors, config) if possible else (v.copy(), -1)

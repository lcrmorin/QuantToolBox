"""Proximal operators for L1/L2/Linf norms, box/equality/inequality
constraints, and combined ("Dykstra alternating projection") constraint sets.

Ported from QuantToolBox/optim/{proximal_L1,proximal_L2,proximal_Linfinity,
proximal_max,proximal_bounds,proximal_equality,proximal_inequality,
proximal_linear_constraints,proximal_turnover,soft_thresholding}.m

Translation notes:

- ``proximal_L1`` and ``soft_thresholding`` (2-argument form) are
  algebraically identical in the original; only ``soft_thresholding`` is
  kept here (as the more common name), with ``proximal_l1`` as an alias.
- ``proximal_bounds``' original had two branches: a trivial closed-form
  clip (``Proximal_Algorithm == 1``) and a redundant ``quadprog`` call for
  the same box projection (``Proximal_Algorithm == 2``, which solves the
  *exact same problem* -- projecting onto a box has a closed-form
  solution, so a QP solver is never actually needed). Only the closed-form
  clip is ported.
- ``proximal_equality``'s Dykstra-loop branch was commented out in the
  original in favor of the closed-form ``pinv`` solution (which is exact
  for a single equality-constraint projection); that closed form is what's
  ported here.
- ``proximal_inequality``/``proximal_linear_constraints``/
  ``proximal_turnover``'s Dykstra alternating-projection loops (combining
  multiple constraint sets) are preserved, since combined constraint
  projection generally has no closed form.
- MATLAB's ``global Proximal_MaxIters`` is replaced by
  ``quanttoolbox.config.ProximalConfig``.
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

    Original: optim/soft_thresholding.m (also optim/proximal_L1.m, identical)
    """
    v = np.asarray(v, dtype=float)
    if lambda_plus is None:
        lam = lambda_minus
        return np.sign(v) * np.maximum(np.abs(v) - lam, 0.0)
    positive_part = np.maximum(v - lambda_plus, 0.0)
    negative_part = np.maximum(-(v + lambda_minus), 0.0)
    return positive_part - negative_part


proximal_l1 = soft_thresholding  # alias, matches optim/proximal_L1.m


def proximal_l2(v: np.ndarray, lambda_: float) -> np.ndarray:
    """Proximal operator of the (scaled) L2 norm: shrinks v toward the
    origin by at most lambda_ in Euclidean length.

    Original: optim/proximal_L2.m
    """
    v = np.asarray(v, dtype=float)
    norm_v = float(np.linalg.norm(v))
    return (1 - lambda_ / max(lambda_, norm_v)) * v


def proximal_max(v: np.ndarray, lambda_: float) -> np.ndarray:
    """Proximal operator of lambda * max(v): caps the largest entries of v
    so that the total amount "shaved off" sums to lambda_ (used inside
    proximal_Linfinity / projection_L1's simplex-style water-filling step).

    Original: optim/proximal_max.m
    """
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    sorted_v = np.sort(v)[::-1]
    c = (np.cumsum(sorted_v) - lambda_) / np.arange(1, n + 1)
    mask = sorted_v > c
    rk = np.where(mask)[0][-1]  # last index where condition holds
    s = c[rk]
    return np.minimum(v, s)


def proximal_linfinity(v: np.ndarray, lambda_: float) -> np.ndarray:
    """Proximal operator of lambda * ||v||_infinity.

    Original: optim/proximal_Linfinity.m
    """
    v = np.asarray(v, dtype=float)
    return np.sign(v) * proximal_max(np.abs(v), lambda_)


def proximal_bounds(v: np.ndarray, lb: np.ndarray | float, ub: np.ndarray | float) -> np.ndarray:
    """Projection onto a box [lb, ub] (closed-form clip).

    Original: optim/proximal_bounds.m
    """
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

    Original: optim/proximal_equality.m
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

    Original: optim/proximal_inequality.m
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

    Original: optim/proximal_linear_constraints.m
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

    Original: optim/proximal_turnover.m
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

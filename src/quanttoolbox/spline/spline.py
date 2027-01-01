"""Cubic smoothing splines: fit, evaluate, integrate, and invert.

Fitting delegates natural interpolation and smoothing to SciPy. A small
three/four-knot system and the linear endpoint retain their explicit formulas.
``evaluate_spline`` selects values or derivatives through its ``order``
argument; integration and inversion have dedicated functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline, PPoly, make_smoothing_spline


@dataclass
class SplineCoefficients:
    """Cubic spline in piecewise form: on [x[i], x[i+1]),
    s(x) = c0[i] + c1[i]*z + c2[i]*z^2/2 + c3[i]*z^3/6, z = x - x[i].
    """

    x: np.ndarray
    c0: np.ndarray
    c1: np.ndarray
    c2: np.ndarray
    c3: np.ndarray


def fit_smoothing_spline(
    x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, p: float = 0.5
) -> SplineCoefficients:
    """Fit a cubic smoothing spline: minimizes
    p * sum(w_i * (y_i - s(x_i))^2) + (1-p) * integral(s''(t)^2 dt).

    p=1: pure interpolating spline (no smoothing). p=0: linear least-squares
    fit (maximum smoothing). Weights are divided by their mean before the
    fit, so the objective uses mean-one weights. x must be strictly increasing.
    SciPy smoothing uses ``lam=(1-p)/p``; evaluation outside the knots keeps
    the toolbox linear-extrapolation convention. Inputs must be finite,
    weights positive and ``p`` in [0, 1].
    """
    x = np.asarray(x, dtype=float).flatten()
    y = np.asarray(y, dtype=float).flatten()
    weights = np.ones(len(x)) if w is None else np.asarray(w, dtype=float).flatten()
    if len(x) < 2 or y.shape != x.shape or weights.shape != x.shape:
        raise ValueError("x, y and w must have equal lengths of at least two")
    if not all(np.isfinite(v).all() for v in (x, y, weights)):
        raise ValueError("x, y and w must be finite")
    if np.any(np.diff(x) <= 0) or np.any(weights <= 0):
        raise ValueError("x must be strictly increasing and weights positive")
    if np.ndim(p) != 0 or not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p must be a finite scalar in [0, 1]")
    weights = weights / weights.max()
    weights = weights / weights.mean()
    if p == 0 or len(x) == 2:
        # The zero-roughness endpoint is a weighted straight line.
        centered = x - x.mean()
        design = np.column_stack([np.ones(len(x)), centered])
        root_weights = np.sqrt(weights)
        beta = np.linalg.lstsq(design * root_weights[:, None], y * root_weights, rcond=None)[0]
        return SplineCoefficients(
            x, design @ beta, np.full(len(x), beta[1]), np.zeros(len(x)), np.zeros(len(x))
        )
    if p == 1:
        fitted = CubicSpline(x, y, bc_type="natural")
    elif len(x) >= 5:
        fitted = make_smoothing_spline(x, y, w=weights, lam=(1 - p) / p)
    else:
        # SciPy's smoothing API needs five knots. This small system covers
        # the remaining three- and four-knot natural smoothing problems.
        dx = np.diff(x)
        R = np.diag((dx[:-1] + dx[1:]) / 3)
        if len(x) == 4:
            R += np.diag(dx[1:-1] / 6, 1) + np.diag(dx[1:-1] / 6, -1)
        Q = np.zeros((len(x) - 2, len(x)))
        for i in range(len(x) - 2):
            Q[i, i : i + 3] = [1 / dx[i], -1 / dx[i] - 1 / dx[i + 1], 1 / dx[i + 1]]
        u = np.linalg.solve((1 - p) * (Q / weights) @ Q.T + p * R, Q @ y)
        values = y - (1 - p) / weights * (Q.T @ u)
        fitted = CubicSpline(x, values, bc_type="natural")
    # Store values and derivatives, not polynomial coefficients divided by
    # factorials. Existing evaluation/integration/inversion retain this format.
    c0, c1, c2, c3 = (np.asarray(fitted(x, nu=i), dtype=float).copy() for i in range(4))
    c2[[0, -1]] = 0.0
    c3[-1] = 0.0
    return SplineCoefficients(x, c0, c1, c2, c3)


def _polynomial(spline: SplineCoefficients) -> PPoly:
    """Convert knot derivatives to descending powers on each interval."""
    c = spline
    coefficients = np.stack([c.c3[:-1] / 6, c.c2[:-1] / 2, c.c1[:-1], c.c0[:-1]])
    return PPoly(coefficients, c.x, extrapolate=False)


def _tail_area(
    spline: SplineCoefficients, lower: float | np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Integrate the linear extensions using their midpoint values."""
    area = np.zeros_like(upper)
    for i, clip in ((0, np.minimum), (-1, np.maximum)):
        edge = spline.x[i]
        a, b = clip(lower, edge), clip(upper, edge)
        midpoint_offset = (a - edge) / 2 + (b - edge) / 2
        area += (b - a) * (spline.c0[i] + spline.c1[i] * midpoint_offset)
    return area


def evaluate_spline(spline: SplineCoefficients, x: np.ndarray, order: int = 0) -> np.ndarray:
    """Evaluate a spline, its derivatives, or its integral at points x.

    order=-1: integral (from the spline's first knot). order=0 (default):
    value. order=1/2/3: first/second/third derivative.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    c = spline
    if order == -1:
        primitive = _polynomial(c).antiderivative()
        return primitive(np.clip(x, c.x[0], c.x[-1])) + _tail_area(c, c.x[0], x)

    # MATLAB's `1 + sum(x > knots[2:])` gives a 1-indexed position; since
    # Python arrays are 0-indexed, the same bracketing search needs no "+1".
    idx = np.sum(x[None, :] > c.x[1:, None], axis=0)
    idx = np.clip(idx, 0, c.x.shape[0] - 1)
    z = x - c.x[idx]
    pos = (z >= 0).astype(float)

    c0, c1, c2, c3 = c.c0[idx], c.c1[idx], c.c2[idx], c.c3[idx]

    if order == 0:
        return c0 + z * (c1 + pos * z * (c2 / 2 + z * c3 / 6))
    elif order == 1:
        return c1 + pos * z * (c2 + z * c3 / 2)
    elif order == 2:
        return pos * (c2 + z * c3)
    elif order == 3:
        return pos * c3
    return np.zeros_like(x)


def integrate_spline(spline: SplineCoefficients, limits: np.ndarray) -> np.ndarray:
    """Signed integral of the spline between pairs of limits.

    limits: (2, n) array, limits[0] = upper bounds, limits[1] = lower bounds.
    Swapping the bounds reverses the sign. Outside the knot range, the
    integral follows the linear extensions of the spline.
    """
    limits = np.asarray(limits, dtype=float)
    if limits.ndim != 2 or limits.shape[0] != 2:
        raise ValueError("integrate_spline: limits must have shape (2, n)")

    # Integrate each interval directly so a small area is not lost when
    # subtracting two large cumulative integrals.
    polynomial = _polynomial(spline)
    upper, lower = np.clip(limits, spline.x[0], spline.x[-1])
    area = _tail_area(spline, limits[1], limits[0])
    for i, (a, b) in enumerate(zip(lower, upper, strict=True)):
        if a != b and np.isfinite(a) and np.isfinite(b):
            area[i] += polynomial.integrate(a, b)
    return area


def invert_spline(spline: SplineCoefficients, y: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Invert a (monotonic) spline: find x such that spline(x) = y, via
    Newton's method starting from the bracketing knot.
    """
    y = np.atleast_1d(np.asarray(y, dtype=float))
    c = spline
    n = c.x.shape[0]

    decreasing = c.c0[0] > c.c0[1]
    # same 0-indexing adjustment as evaluate_spline -- no "+1"
    if decreasing:
        idx = np.sum(y[None, :] < c.c0[1:, None], axis=0)
    else:
        idx = np.sum(y[None, :] > c.c0[1:, None], axis=0)
    idx = np.clip(idx, 0, n - 1)

    xi = c.x[idx]
    yi = y - c.c0[idx]
    ci = np.column_stack([c.c1[idx], c.c2[idx] / 2, c.c3[idx] / 6])
    cd = ci * np.array([1.0, 2.0, 3.0])

    xt = np.zeros_like(y)
    for _ in range(20):
        pos = (xt > 0).astype(float)
        yt = xt * (ci[:, 0] + pos * xt * (ci[:, 1] + xt * ci[:, 2]))
        dydx = cd[:, 0] + pos * xt * (cd[:, 1] + xt * cd[:, 2])
        xn = xt + (yi - yt) / dydx
        if np.all((np.abs(xn - xt) < tol) & (np.abs(yi - yt) < tol)):
            xt = xn
            break
        xt = xn

    return xi + xt

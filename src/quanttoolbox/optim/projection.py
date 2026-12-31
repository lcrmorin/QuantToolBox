"""Project onto L1, L2, and Linf balls, or a box intersected with an L2 ball.

``projection_box_l2`` combines projections with Dykstra's algorithm.
"""

from __future__ import annotations

import numpy as np

from quanttoolbox.config import ProximalConfig
from quanttoolbox.optim.proximal import (
    _check_radius,
    _dykstra_projection,
    _linear_projectors,
    _project_l2,
    _projection_config,
    _projection_vector,
    _water_level,
    proximal_linfinity,
)


def projection_l1(v: np.ndarray, radius: float, method: int = 1) -> np.ndarray:
    """Euclidean projection of v onto the L1 ball of the given radius.

    Method 1 uses a sorted water-filling algorithm. Method 2 subtracts
    the infinity-norm proximal map, using method 1 for tiny radii to
    avoid subtracting nearly equal vectors.
    """
    _check_radius(radius)
    v = _projection_vector(v)
    if radius == 0:
        return np.zeros_like(v)
    magnitude = np.abs(v)
    with np.errstate(over="ignore"):
        if magnitude.sum() <= radius:
            return v.copy()

    if method == 2 and radius > np.sqrt(np.finfo(float).eps) * magnitude.max():
        return v - proximal_linfinity(v, radius)
    level, cut = _water_level(magnitude, radius)
    return np.sign(v) * np.maximum(0.0, (magnitude - level) + cut)


def projection_l2(v: np.ndarray, lambda_: float) -> np.ndarray:
    """Euclidean projection onto a ball of radius lambda_ centered at zero."""
    _check_radius(lambda_)
    return _project_l2(np.asarray(v, dtype=float), lambda_)


def projection_linfinity(v: np.ndarray, radius: float) -> np.ndarray:
    """Clip each coordinate to the interval [-radius, radius]."""
    _check_radius(radius)
    return np.clip(np.asarray(v, dtype=float), -radius, radius)


def projection_box_l2(
    v: np.ndarray,
    x_minus: np.ndarray | float,
    x_plus: np.ndarray | float,
    c: np.ndarray,
    lambda_: float,
    config: ProximalConfig | None = None,
) -> tuple[np.ndarray, int]:
    """Project onto a box and an L2 ball of radius lambda_ centered at c.

    Dykstra feasibility and correction-state checks certify convergence;
    repeating intermediate projections alone does not. Returns (x, 1) on
    success (the historical success code), or (last_iterate, -1) on
    infeasibility or iteration exhaustion. A failed candidate is not a
    successful projection. A zero radius fixes x to c.
    """
    v = _projection_vector(v)
    c = _projection_vector(c)
    config = _projection_config(config)
    if c.shape != v.shape or not np.isfinite(lambda_) or lambda_ < 0:
        raise ValueError("L2 projection needs a matching center and a finite nonnegative radius")
    projectors, possible = _linear_projectors(v, config, lb=x_minus, ub=x_plus)

    def ball_projection(x):
        return _project_l2(x, lambda_, c)

    projectors.append(ball_projection)
    x, status = _dykstra_projection(v, projectors, config) if possible else (v.copy(), -1)
    return x, 1 if status == 0 else -1

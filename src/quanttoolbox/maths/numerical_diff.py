"""Numerical gradients, Jacobians, and Hessians with magnitude-scaled steps.

Use ``numerical_gradient`` for a scalar-valued function and
``numerical_jacobian`` for a vector-valued function. Step sizes scale with
``max(abs(x0_i), 0.01) * sign(x0_i)``, with a fixed direction at zero.
Forward differences are the default; central differences are also available.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _step_size(x0: np.ndarray, dh: float) -> np.ndarray:
    ax0 = np.abs(x0)
    dax0 = np.where(x0 != 0, x0 / np.where(ax0 == 0, 1, ax0), 1.0)
    dx = np.maximum(ax0, 1e-2)
    return dh * dx * dax0


def numerical_gradient(
    fun: Callable[[np.ndarray], float], x0: np.ndarray, dh: float = 1e-8, method: str = "forward"
) -> np.ndarray:
    """Numerical gradient of a scalar-valued function fun at x0 (each
    parameter perturbed one at a time, holding the others fixed).
    """
    x0 = np.asarray(x0, dtype=float).flatten()
    p = x0.shape[0]
    f0 = float(fun(x0))

    step = _step_size(x0, dh)
    x1, x2 = x0 - step, x0 + step
    dx1, dx2 = x0 - x1, x2 - x0

    f1 = np.zeros(p)
    f2 = np.zeros(p)
    for i in range(p):
        xi2 = x0.copy()
        xi2[i] = x2[i]
        f2[i] = float(fun(xi2))
        if method == "central":
            xi1 = x0.copy()
            xi1[i] = x1[i]
            f1[i] = float(fun(xi1))

    if method == "central":
        dx = dx1 + dx2
        return (f2 - f1) / dx
    return (f2 - f0) / dx2


def numerical_jacobian(
    fun: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    dh: float = 1e-8,
    method: str = "forward",
) -> np.ndarray:
    """Numerical Jacobian of a vector-valued function fun at x0: fun(x0) has
    shape (n,), x0 has shape (p,), result has shape (n, p).
    """
    x0 = np.asarray(x0, dtype=float).flatten()
    p = x0.shape[0]
    f0 = np.atleast_1d(fun(x0))
    n = f0.shape[0]

    step = _step_size(x0, dh)
    x1, x2 = x0 - step, x0 + step
    dx1, dx2 = x0 - x1, x2 - x0

    f1 = np.zeros((n, p))
    f2 = np.zeros((n, p))
    for i in range(p):
        xi2 = x0.copy()
        xi2[i] = x2[i]
        f2[:, i] = np.atleast_1d(fun(xi2))
        if method == "central":
            xi1 = x0.copy()
            xi1[i] = x1[i]
            f1[:, i] = np.atleast_1d(fun(xi1))

    if method == "central":
        dx = dx1 + dx2
        return (f2 - f1) / dx[None, :]
    return (f2 - f0[:, None]) / dx2[None, :]


def numerical_hessian(
    fun: Callable[[np.ndarray], float], x0: np.ndarray, dh: float = 6e-5
) -> np.ndarray:
    """Numerical Hessian of a scalar-valued function fun at x0, via
    second-order finite differences.
    """
    x0 = np.asarray(x0, dtype=float).flatten()
    p = x0.shape[0]
    f0 = float(fun(x0))

    step = _step_size(x0, dh)
    x1 = x0 + step
    dx = x1 - x0
    e = np.diag(dx)

    f1 = np.array([fun(x0 + e[:, i]) for i in range(p)])

    f2 = np.zeros((p, p))
    for i in range(p):
        for j in range(i, p):
            f2[i, j] = fun(x0 + e[:, i] + e[:, j])
            if i != j:
                f2[j, i] = f2[i, j]

    return ((f2 - f1[:, None]) - f1[None, :] + f0) / np.outer(dx, dx)


def sign_operator(x: np.ndarray) -> np.ndarray:
    """Sign function: 1 if x > 0, -1 if x < 0, and 0 if x == 0.

    Equivalent to ``numpy.sign``.
    """
    x = np.asarray(x)
    return (x > 0).astype(float) - (x < 0).astype(float)

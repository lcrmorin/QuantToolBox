"""Scalar (or elementwise-vectorized) bisection root-finding, and linear
constraint explicit<->implicit (null-space) parametrization conversion.

Ported from QuantToolBox/optim/{bisection,bisection2,explicit2implicit,
implicit2explicit}.m

Translation notes:

- Both bisection variants are vectorized in the original (operating on
  arrays ``a``/``b`` elementwise, not just scalars) -- preserved here via
  plain NumPy elementwise operations.
- ``bisection2`` carries an auxiliary state variable ``z`` through the
  function evaluations (useful when ``fhandle`` also needs to return some
  side computation to warm-start the next evaluation); the Python
  signature keeps the same ``(y, z) = fhandle(x, z)`` calling convention.
- ``explicit2implicit``/``implicit2explicit`` convert between an explicit
  linear-constraint representation (``C @ x = c``) and an implicit
  null-space parametrization (``x = R @ r`` for free parameter r) --
  MATLAB's ``null(...)`` maps to ``scipy.linalg.null_space``.
- MATLAB's ``global BISECTION_Tol`` is replaced by
  ``quanttoolbox.config.BisectionConfig``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import linalg

from quanttoolbox.config import BisectionConfig


def _bisect_root(fhandle, a, b, config):
    """Maintain a separate sign-changing bracket for every element."""
    if not np.isfinite(config.tol) or config.tol <= 0 or config.max_iters < 1:
        raise ValueError("Bisection needs a finite positive tolerance and max_iters >= 1")
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    ya, yb = np.asarray(fhandle(a), dtype=float), np.asarray(fhandle(b), dtype=float)
    a, b, ya, yb = np.broadcast_arrays(a, b, ya, yb)
    finite_bounds = np.isfinite(a) & np.isfinite(b)
    at_a, at_b = finite_bounds & (ya == 0), finite_bounds & (yb == 0)
    roots = np.where(at_a, a, np.where(at_b, b, np.nan))
    active = (
        finite_bounds
        & np.isfinite(ya)
        & np.isfinite(yb)
        & (np.signbit(ya) != np.signbit(yb))
        & ~(at_a | at_b)
    )

    for _ in range(config.max_iters):
        # Halving before subtraction/addition avoids overflow for large bounds.
        midpoint = a / 2 + b / 2
        narrow = (np.abs(a / 2 - b / 2) <= config.tol / 2) | (midpoint == a) | (midpoint == b)
        roots = np.where(active & narrow, midpoint, roots)
        active = active & ~narrow
        if not np.any(active):
            break
        x = np.where(np.isfinite(roots), roots, midpoint)
        yc = np.broadcast_to(np.asarray(fhandle(x), dtype=float), a.shape)
        exact = active & (yc == 0)
        roots = np.where(exact, x, roots)
        active = active & np.isfinite(yc) & ~exact
        same_sign = np.signbit(yc) == np.signbit(ya)
        replace_a = active & same_sign
        a = np.where(replace_a, x, a)
        ya = np.where(replace_a, yc, ya)
        b = np.where(active & ~same_sign, x, b)

    # The final permitted iteration may have narrowed a bracket sufficiently.
    midpoint = a / 2 + b / 2
    narrow = (np.abs(a / 2 - b / 2) <= config.tol / 2) | (midpoint == a) | (midpoint == b)
    roots = np.where(active & narrow, midpoint, roots)
    return float(roots) if roots.ndim == 0 else roots


def bisection(
    fhandle: Callable[[np.ndarray], np.ndarray],
    a: np.ndarray | float,
    b: np.ndarray | float,
    config: BisectionConfig | None = None,
) -> np.ndarray | float:
    """Find roots in independent, broadcast-compatible brackets ``[a, b]``.

    Endpoint roots are returned exactly. An unbracketed root, nonfinite
    function value or exhausted iteration budget returns NaN only for the
    affected element. Opposite endpoint signs establish the bracket; a
    continuous function is required for the usual root guarantee.

    Original: optim/bisection.m
    """
    return _bisect_root(fhandle, a, b, config or BisectionConfig())


def bisection2(
    fhandle: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    a: np.ndarray | float,
    b: np.ndarray | float,
    z0: np.ndarray,
    config: BisectionConfig | None = None,
) -> tuple[np.ndarray | float, np.ndarray]:
    """Bisect independent brackets while threading auxiliary state through calls.

    ``fhandle(x, z)`` returns ``(y, next_z)``. Root and failure handling
    match :func:`bisection`. After successful elements converge, a final
    evaluation at those roots updates the returned state. Failed elements
    use their original lower bound in that final evaluation; their state
    entries must not be interpreted as successful root results.

    Original: optim/bisection2.m
    """
    state = z0

    def objective(x):
        nonlocal state
        y, state = fhandle(x, state)
        return y

    roots = _bisect_root(objective, a, b, config or BisectionConfig())
    if np.any(np.isfinite(roots)):
        x = np.where(np.isfinite(roots), roots, np.broadcast_to(a, np.shape(roots)))
        _, state = fhandle(x, state)
    return roots, state


def explicit_to_implicit(cc: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert an explicit linear-constraint system (CC @ x = c) into an
    implicit null-space parametrization x = RR @ r + r0, returning (RR, r0).

    Original: optim/explicit2implicit.m
    """
    cc = np.asarray(cc, dtype=float)
    c = np.asarray(c, dtype=float).flatten()

    if cc.shape[0] != c.shape[0] or cc.shape[0] >= cc.shape[1]:
        raise ValueError("explicit_to_implicit: wrong size of CC and c")

    rr = linalg.null_space(cc)
    mx = np.max(np.abs(rr), axis=0)
    mx = mx + (mx == 0)
    rr = rr / mx

    r = np.linalg.pinv(cc.T @ cc) @ cc.T @ c
    return rr, r


def implicit_to_explicit(rr: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert an implicit null-space parametrization (x = RR @ r) back into
    an explicit linear-constraint system (CC @ x = c).

    Original: optim/implicit2explicit.m
    """
    rr = np.asarray(rr, dtype=float)
    r = np.asarray(r, dtype=float).flatten()

    if rr.shape[0] != r.shape[0] or rr.shape[0] <= rr.shape[1]:
        raise ValueError("implicit_to_explicit: wrong size of RR and r")

    cc = linalg.null_space(rr.T).T
    mx = np.max(np.abs(cc), axis=1)
    mx = mx + (mx == 0)
    cc = cc / mx[:, None]

    c = cc @ r
    return cc, c

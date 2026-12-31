"""Cumulative emissions under specified trajectories.

Carbon budgets integrate emissions over ``[t0, t]`` for linear,
compound-decline, GDP-adjusted, and piecewise-linear paths. Functions return
closed-form values; tests check them against numerical quadrature.

For a linear reduction proportional to initial emissions, use
``carbon_budget(t0, t, ce_t0, r=reduction * ce_t0, method=1)``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import exprel


def carbon_budget_linear(t0: float, t: float, beta0: float, beta1: float) -> float:
    """Cumulative emissions over [t0, t] under a linear emissions trend
    CE(s) = beta0 + beta1 * s.
    """
    return beta0 * (t - t0) + 0.5 * beta1 * (t**2 - t0**2)


def carbon_budget(t0: float, t: float, ce_t0: float, r: float, method: int = 1) -> float:
    """Cumulative emissions over [t0, t] starting from CE(t0), declining (or
    growing) at rate `r` under one of three conventions:

    - method=1 (default, "linear rate"): CE(s) = CE(t0) - r * (s - t0)
    - method=2 ("compound rate"): CE(s) = CE(t0) * (1 - r)^(s - t0)
    - method=3 ("growth rate"): CE(s) = CE(t0) * exp(-r * (s - t0))

    The linear rate is an absolute change per year. The other rates are
    fractional, with negative values indicating growth. Method 2 requires
    r < 1. At zero rate all methods integrate a constant emissions flow.
    """
    if method not in (1, 2, 3):
        raise ValueError("method must be 1 (linear), 2 (compound) or 3 (exponential)")
    if not np.all(np.isfinite(r)):
        raise ValueError("r must be finite")
    dt = t - t0
    if method == 1:
        return dt * ce_t0 - 0.5 * dt**2 * r
    if method == 2 and np.any(r >= 1):
        raise ValueError("compound reduction rate must be less than 1")
    log_factor = np.log1p(-r) if method == 2 else -r
    # exprel(x) evaluates expm1(x) / x accurately, including its limit at zero.
    return ce_t0 * dt * exprel(dt * log_factor)


def carbon_budget_piecewise(t0: float, t: float, t_k: np.ndarray, ce_k: np.ndarray) -> float:
    """Cumulative emissions over [t0, t], for a piecewise-linear-interpolated
    emissions trajectory given at knots (`t_k`, `ce_k`).
    """
    t_k = np.asarray(t_k, dtype=float)
    ce_k = np.asarray(ce_k, dtype=float)

    ce_t0 = float(np.interp(t0, t_k, ce_k))
    ce_t = float(np.interp(t, t_k, ce_k))

    mask = (t_k >= t0) & (t_k <= t)
    t_k = t_k[mask]
    ce_k = ce_k[mask]

    if t_k.shape[0] == 0 or t_k[0] != t0:
        t_k = np.concatenate(([t0], t_k))
        ce_k = np.concatenate(([ce_t0], ce_k))
    if t_k[-1] != t:
        t_k = np.concatenate((t_k, [t]))
        ce_k = np.concatenate((ce_k, [ce_t]))

    t_k1, t_k2 = t_k[:-1], t_k[1:]
    ce_k1, ce_k2 = ce_k[:-1], ce_k[1:]
    dt_k = t_k2 - t_k1

    beta0 = (t_k2 / dt_k) * ce_k1 - (t_k1 / dt_k) * ce_k2
    beta1 = (ce_k2 - ce_k1) / dt_k

    segments = beta0 * (t_k2 - t_k1) + 0.5 * beta1 * (t_k2**2 - t_k1**2)
    return float(np.sum(segments))


def carbon_budget_compound_reduction(
    t0: float,
    t: float,
    delta_r: float,
    r_minus: float,
    ce_t0: float,
    g_y: float | None = None,
    discrete: bool = False,
) -> float:
    """Cumulative emissions over [t0, t], for CE(s) declining at compound
    rate `delta_r` from an initial level ``CE(t0) * (1 - r_minus)``,
    optionally compounded against a GDP growth rate `g_y` (CE(s) then
    grows/shrinks at the net rate of decarbonization vs. growth).

    `discrete=False` (default) treats `CE(s)` as
    continuous and integrates the closed-form geometric series over
    ``[t0, t]``. `discrete=True` instead sums `CE(s)` at each integer year
    ``s = t0, t0+1, ..., t`` (``t0`` and `t` must be integers) -- added for
    callers that budget year-by-year rather than continuously (e.g.
    HSF-Notebooks chapter 11g); the two conventions can differ by several
    percent on the same inputs, so this is a real modeling choice, not a
    numerical-precision detail.
    """
    growth = 0.0 if g_y is None else g_y
    if not np.isfinite([t0, t, delta_r, r_minus, ce_t0, growth]).all():
        raise ValueError("carbon-budget inputs must be finite")
    if t < t0 or not 0 <= delta_r < 1 or not 0 <= r_minus <= 1 or ce_t0 < 0 or growth <= -1:
        raise ValueError(
            "require t >= t0, rates in [0,1), initial cut in [0,1], emissions >= 0 and growth > -1"
        )
    initial = ce_t0 * (1 - r_minus)
    dt = t - t0
    log_factor = np.log1p(-delta_r) + np.log1p(growth)
    if discrete:
        if t0 != int(t0) or t != int(t):
            raise ValueError("discrete budgets require integer years")
        if initial == 0:
            return 0.0
        value = initial * np.exp(log_factor * np.arange(int(dt) + 1)).sum()
    else:
        if initial == 0:
            return 0.0
        # expm1 retains accuracy when decarbonization almost offsets growth.
        value = initial * (dt if log_factor == 0 else np.expm1(dt * log_factor) / log_factor)
    if not np.isfinite(value):
        raise OverflowError("carbon budget exceeds floating-point range")
    return float(value)


def reduction_rate_for_budget(
    t0: float,
    t: float,
    target_budget: float,
    ce_t0: float,
    *,
    r_minus: float = 0.0,
    g_y: float = 0.0,
    bracket: tuple[float, float] = (0.0, 0.99),
    discrete: bool = False,
) -> float:
    """Find the annual compound reduction meeting a cumulative budget.

    Use the same emissions units and continuous/inclusive-integer convention as
    ``carbon_budget_compound_reduction``. The increasing bracket must lie in
    [0, 1). Endpoint roots are returned exactly. An unattainable target or a
    rate-independent budget raises ``ValueError`` instead of silently returning
    NaN or an arbitrary rate. A positive baseline and horizon identify the rate.
    """
    from scipy.optimize import brentq

    bounds = np.asarray(bracket, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 <= bounds[0] < bounds[1] < 1:
        raise ValueError("bracket must contain two increasing rates in [0, 1)")
    if not np.isfinite(target_budget) or target_budget < 0:
        raise ValueError("target_budget must be finite and nonnegative")
    if t <= t0 or ce_t0 <= 0 or r_minus >= 1:
        raise ValueError("positive horizon and initial emissions after the cut are required")

    def objective(rate):
        return (
            carbon_budget_compound_reduction(t0, t, rate, r_minus, ce_t0, g_y, discrete)
            - target_budget
        )

    lower, upper = (float(v) for v in bounds)
    f_lower, f_upper = objective(lower), objective(upper)
    if f_lower == 0:
        return lower
    if f_upper == 0:
        return upper
    if f_lower < 0 or f_upper > 0:
        raise ValueError("target budget is unattainable within the supplied bracket")
    return float(brentq(objective, lower, upper, xtol=1e-13))

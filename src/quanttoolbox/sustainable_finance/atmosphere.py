"""Parameterized atmospheric impulse responses and integrated pulse forcing.

No gas calibration is implicit. Times and lifetimes share a unit, typically
 years. Efficiencies use forcing per unit emitted mass; integrals add one time
unit. Infinite lifetime represents a permanent airborne fraction.
"""

from __future__ import annotations

import numpy as np


def _response_inputs(time, fractions, lifetimes):
    time = np.asarray(time, dtype=float)
    fractions = np.asarray(fractions, dtype=float)
    lifetimes = np.asarray(lifetimes, dtype=float)
    if not np.isfinite(time).all() or np.any(time < 0):
        raise ValueError("time or horizon must be finite and nonnegative")
    if fractions.ndim != 1 or not fractions.size or lifetimes.shape != fractions.shape:
        raise ValueError("fractions and lifetimes must be matching nonempty vectors")
    if (
        not np.isfinite(fractions).all()
        or np.any(fractions < 0)
        or not np.isclose(fractions.sum(), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("fractions must be finite, nonnegative and sum to one")
    if np.any(np.isnan(lifetimes)) or np.any(lifetimes <= 0):
        raise ValueError("lifetimes must be positive, with +infinity allowed")
    return time, fractions, lifetimes


def atmospheric_impulse_response(time, fractions, lifetimes):
    """Remaining fraction sum(a_i * exp(-time/tau_i)) of a unit pulse.

    fractions sum to one. A positive infinite lifetime contributes a constant
    fraction. Returns an array with the shape of time (a scalar for scalar input).
    """
    time, fractions, lifetimes = _response_inputs(time, fractions, lifetimes)
    return np.sum(fractions * np.exp(-time[..., None] / lifetimes), axis=-1)


def atmospheric_decay_rate(time, fractions, lifetimes):
    """Positive loss rate of the airborne fraction, in inverse time units.

    This is minus the derivative of ``atmospheric_impulse_response``. Permanent
    pools contribute zero; the integral equals one minus the remaining fraction.
    """
    time, fractions, lifetimes = _response_inputs(time, fractions, lifetimes)
    return np.sum(fractions / lifetimes * np.exp(-time[..., None] / lifetimes), axis=-1)


def _efficiency(value):
    if not np.isscalar(value) or not np.isfinite(value) or value < 0:
        raise ValueError("radiative_efficiency must be a finite nonnegative scalar")
    return float(value)


def radiative_forcing(time, radiative_efficiency, fractions, lifetimes):
    """Forcing per unit pulse mass: efficiency times remaining fraction.

    Supply the efficiency in a common forcing/mass unit when comparing gases.
    Coefficients and time units belong to the caller's named calibration.
    """
    return _efficiency(radiative_efficiency) * atmospheric_impulse_response(
        time, fractions, lifetimes
    )


def integrated_radiative_forcing(horizon, radiative_efficiency, fractions, lifetimes):
    """Integral of pulse forcing from zero to each horizon (absolute GWP).

    Uses analytic exponential integrals, including the permanent pool's linear
    contribution and exact zero horizon. Units are efficiency times time.
    The ratio of two gases is meaningful only with matching mass and time units.
    """
    horizon, fractions, lifetimes = _response_inputs(horizon, fractions, lifetimes)
    efficiency = _efficiency(radiative_efficiency)
    finite = np.isfinite(lifetimes)
    integrated = np.zeros(horizon.shape + (len(lifetimes),))
    integrated[..., finite] = -lifetimes[finite] * np.expm1(-horizon[..., None] / lifetimes[finite])
    integrated[..., ~finite] = horizon[..., None]
    return efficiency * np.sum(fractions * integrated, axis=-1)

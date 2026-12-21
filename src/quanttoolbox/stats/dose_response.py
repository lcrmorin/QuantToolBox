"""Dose-response curves for toxicology and ecotoxicology.

The six closed forms cover log-logistic, log-normal, Weibull, and hormetic
responses. ``alpha`` controls the dose location, ``beta`` the slope, and
``y_min`` and ``y_max`` the response asymptotes. ``gamma_`` and ``delta``
control the low-dose stimulatory term in the hormetic variants.
"""

from __future__ import annotations

import numpy as np

from quanttoolbox.stats.distributions import normal_cdf


def drc_log_logistic(
    x: np.ndarray, alpha: float, beta: float, y_min: float, y_max: float
) -> np.ndarray:
    """Log-logistic dose-response curve."""
    x = np.asarray(x, dtype=float)
    y = 1.0 + np.exp(-beta * (np.log(x) - np.log(alpha)))
    return y_min + (y_max - y_min) / y


def drc_log_normal(
    x: np.ndarray, alpha: float, beta: float, y_min: float, y_max: float
) -> np.ndarray:
    """Log-normal dose-response curve."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(normal_cdf(beta * (np.log(x) - np.log(alpha))))
    return y_min + (y_max - y_min) * y


def drc_weibull1(
    x: np.ndarray, alpha: float, beta: float, y_min: float, y_max: float
) -> np.ndarray:
    """Weibull (type I) dose-response curve."""
    x = np.asarray(x, dtype=float)
    y = np.exp(-np.exp(beta * (np.log(x) - np.log(alpha))))
    return y_min + (y_max - y_min) * y


def drc_weibull2(
    x: np.ndarray, alpha: float, beta: float, y_min: float, y_max: float
) -> np.ndarray:
    """Weibull (type II) dose-response curve."""
    x = np.asarray(x, dtype=float)
    y = 1.0 - np.exp(-np.exp(beta * (np.log(x) - np.log(alpha))))
    return y_min + (y_max - y_min) * y


def drc_hormetic1(
    x: np.ndarray, alpha: float, beta: float, y_min: float, y_max: float, gamma_: float
) -> np.ndarray:
    """Hormetic (type I) dose-response curve: adds a linear-in-dose
    stimulatory term ``gamma_ * x`` to the log-logistic curve's numerator,
    producing a low-dose "hump" before the usual sigmoidal decline.
    """
    x = np.asarray(x, dtype=float)
    y = 1.0 + np.exp(-beta * (np.log(x) - np.log(alpha)))
    return y_min + (y_max - y_min + gamma_ * x) / y


def drc_hormetic2(
    x: np.ndarray,
    alpha: float,
    beta: float,
    y_min: float,
    y_max: float,
    gamma_: float,
    delta: float,
) -> np.ndarray:
    """Hormetic (type II) dose-response curve: like `drc_hormetic1`, but
    the stimulatory term decays as ``exp(-1 / x**delta)`` instead of
    growing linearly in `x`.
    """
    x = np.asarray(x, dtype=float)
    y = 1.0 + np.exp(-beta * (np.log(x) - np.log(alpha)))
    return y_min + (y_max - y_min + gamma_ * np.exp(-1.0 / x**delta)) / y

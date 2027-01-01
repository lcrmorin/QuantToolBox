"""Kendall's tau, Spearman's rho, and empirical dependograms.

The module includes the Debye and dilogarithm functions used by the closed
forms. ``spearman_rho_numeric`` evaluates
``12 * integral_0^1 integral_0^1 C(u, v) du dv - 3`` using SciPy quadrature.
It accepts any suitable copula CDF; ``clayton_rho`` and ``gumbel_rho`` use
this integration. Frank and Gaussian Spearman correlations use closed forms.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.integrate import dblquad, quad
from scipy.special import exprel, spence, zeta
from scipy.stats import rankdata


def debye_function(x: np.ndarray | float, k: int) -> np.ndarray:
    """The Debye function ``D_k(x) = (k / x^k) * integral_0^x t^k / (e^t
    - 1) dt``, extended to `x < 0` via the reflection identity ``D_k(-x)
    = D_k(x) + k*x / (k+1)``. Used by `frank_tau`/`frank_rho`.
    """
    if k <= 0:
        raise ValueError("Debye order must be positive")
    x_arr = np.asarray(x, dtype=float)
    out = np.empty_like(x_arr)

    def positive_argument(a):
        if a == 0:
            return 1.0
        if a > 50 and k in (1, 2):
            # The omitted tail of the Bose integral is below double precision.
            return (zeta(2) / a) if k == 1 else (4 * zeta(3) / a / a)
        # Scale the integration interval to avoid cancellation and underflow
        # near zero. exprel(t) = expm1(t) / t, including its limit at zero.
        value, _ = quad(lambda u: k * u ** (k - 1) / exprel(a * u), 0.0, 1.0)
        return value

    for idx, xx in np.ndenumerate(x_arr):
        out[idx] = positive_argument(abs(xx))
        if xx < 0:
            out[idx] -= xx * (k / (k + 1))
    return out[()]


def dilog_function(x: np.ndarray | float) -> np.ndarray:
    """Integrate `log(t) / (1 - t)` from x to 1 for real x >= 0.

    SciPy's Spence function uses the opposite integration direction.
    """
    return -spence(np.asarray(x, dtype=float))


def clayton_tau(theta: np.ndarray | float) -> np.ndarray:
    """Kendall's tau of the Clayton copula: ``theta / (theta + 2)``
    (verified to match `statsmodels`).
    """
    theta = np.asarray(theta, dtype=float)
    return theta / (theta + 2.0)


def frank_tau(theta: np.ndarray | float) -> np.ndarray:
    """Kendall's tau for the Frank copula, including independence at zero."""
    theta = np.asarray(theta, dtype=float)
    a = np.abs(theta)
    small = a < 0.05
    # The Debye formula subtracts nearly equal terms around independence.
    t = a[small]
    out = np.empty_like(a)
    out[small] = t * (1 / 9 - t**2 * (1 / 900 - t**2 * (1 / 52920 - t**2 / 2721600)))
    t = a[~small]
    out[~small] = 1 - 4 * (1 - debye_function(t, 1)) / t
    return np.copysign(out, theta)


def gumbel_tau(theta: np.ndarray | float) -> np.ndarray:
    """Kendall's tau of the Gumbel copula: ``1 - 1/theta`` (verified to
    match `statsmodels`).
    """
    theta = np.asarray(theta, dtype=float)
    return 1.0 - 1.0 / theta


def gaussian_tau(rho: np.ndarray | float) -> np.ndarray:
    """Kendall's tau of the Gaussian copula: ``2 * asin(rho) / pi``
    (verified to match `statsmodels`).
    """
    rho = np.asarray(rho, dtype=float)
    return 2.0 * np.arcsin(rho) / np.pi


def spearman_rho_numeric(cdf_fn: Callable[[float, float], float]) -> float:
    """Spearman's rho of an arbitrary bivariate copula `cdf_fn(u1, u2)`,
    via the generic identity ``rho = 12 * integral_0^1 integral_0^1
    C(u1, u2) du1 du2 - 3``. Works for any copula CDF, not just the ones
    with a Python wrapper below -- see module docstring.
    """
    integral, _ = dblquad(lambda u2, u1: cdf_fn(u1, u2), 0.0, 1.0, 0.0, 1.0)
    return 12.0 * integral - 3.0


def clayton_rho(theta: float) -> float:
    """Spearman's rho of the Clayton copula (no closed form -- numeric
    integration via `spearman_rho_numeric`).
    """
    from quanttoolbox.copula.families import clayton_cdf

    return spearman_rho_numeric(lambda u1, u2: float(clayton_cdf(u1, u2, theta)))


def gumbel_rho(theta: float) -> float:
    """Spearman's rho of the Gumbel copula (no closed form -- numeric
    integration via `spearman_rho_numeric`).
    """
    from quanttoolbox.copula.families import gumbel_cdf

    return spearman_rho_numeric(lambda u1, u2: float(gumbel_cdf(u1, u2, theta)))


def frank_rho(theta: np.ndarray | float) -> np.ndarray:
    """Spearman's rho for the Frank copula, including independence at zero."""
    theta = np.asarray(theta, dtype=float)
    a = np.abs(theta)
    small = a < 0.05
    # Expand 1 - 12 * (D1 - D2) / theta before taking the difference.
    t = a[small]
    out = np.empty_like(a)
    out[small] = t * (1 / 6 - t**2 * (1 / 450 - t**2 * (1 / 23520 - t**2 / 1134000)))
    t = a[~small]
    out[~small] = 1 - 12 * (debye_function(t, 1) - debye_function(t, 2)) / t
    return np.copysign(out, theta)


def gaussian_rho(rho: np.ndarray | float) -> np.ndarray:
    """Spearman's rho of the Gaussian copula: ``6 * asin(rho/2) / pi``."""
    rho = np.asarray(rho, dtype=float)
    return 6.0 * np.arcsin(rho / 2.0) / np.pi


def dependogram(data: np.ndarray) -> np.ndarray:
    """Pseudo-observations of the empirical copula: each column of
    `data` (shape ``(n_obs, n_dim)``) replaced by its marginal ranks
    (ties averaged), scaled to ``(0, 1)`` by ``rank / (n_obs + 1)``.
    """
    data = np.asarray(data, dtype=float)
    n = data.shape[0]
    ranks = np.apply_along_axis(rankdata, 0, data)
    return ranks / (n + 1.0)

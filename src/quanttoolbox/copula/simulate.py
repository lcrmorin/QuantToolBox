"""Simulate copula draws and transform them to empirical marginal distributions.

AMH and Frank use closed-form conditional quantile inversions. The generic
``simulate_from_conditional_cdf`` draws ``u1, v2`` uniformly and solves
``conditional_cdf(u1, u2) = v2`` by vectorized bisection. It works with any
supported bivariate conditional CDF, including Gumbel.

Gaussian and Student-t simulation use Cholesky factors. The empirical-quantile
transform maps uniform copula draws to an observed marginal sample.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import norm as normdist
from scipy.stats import t as tdist

from quanttoolbox.config import BisectionConfig
from quanttoolbox.optim.bisection import bisection


def simulate_from_conditional_cdf(
    conditional_cdf: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n_samples: int,
    random_state: object = None,
    config: BisectionConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate `n_samples` draws `(u1, u2)` from a bivariate copula given
    only its conditional CDF ``conditional_cdf(u1, u2) = dC(u1, u2) /
    du1``: draws `u1, v2 ~ U(0,1)` and solves ``conditional_cdf(u1, u2) =
    v2`` for `u2` by bisection. Works for any family exposing a
    conditional CDF (`families.amh_conditional_cdf`,
    `families.gaussian_copula_conditional_cdf`, a hand-written one for a
    family not in `families.py` at all, ...), not just Gumbel -- see
    module docstring.
    """
    if config is None:
        config = BisectionConfig()
    rng = np.random.default_rng(random_state)
    u1 = rng.random(n_samples)
    v2 = rng.random(n_samples)

    eps = np.finfo(float).eps
    a = np.full(n_samples, eps)
    b = np.full(n_samples, 1.0 - eps)
    u2 = bisection(lambda u: conditional_cdf(u1, u) - v2, a, b, config)
    return u1, np.asarray(u2)


def simulate_gumbel(
    theta: float, n_samples: int, random_state: object = None, config: BisectionConfig | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate from the Gumbel copula via `simulate_from_conditional_cdf`
    (no closed-form quantile inversion exists for Gumbel).
    """

    def conditional_cdf(u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
        u1t = -np.log(u1)
        u2t = -np.log(u2)
        w = u1t**theta + u2t**theta
        beta = 1.0 / theta
        return np.exp(-(w**beta)) * (1.0 + (u2t / u1t) ** theta) ** (beta - 1.0) / u1

    return simulate_from_conditional_cdf(conditional_cdf, n_samples, random_state, config)


def simulate_amh(
    theta: float, n_samples: int, random_state: object = None
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate from the AMH copula via its closed-form conditional-CDF
    inversion. ``theta`` must be finite and in ``[-1, 1]``; zero gives
    independent uniforms. The quadratic root is evaluated without the
    cancellation that otherwise occurs near independence.
    """
    if not np.isfinite(theta) or not -1.0 <= theta <= 1.0:
        raise ValueError("AMH theta must be finite and in [-1, 1]")
    rng = np.random.default_rng(random_state)
    u1 = rng.random(n_samples)
    v = rng.random(n_samples)
    if theta == 0.0:
        return u1, v

    a = v * theta**2 * (1.0 - u1) ** 2 - theta
    b = 2.0 * theta * v * (1.0 - theta + theta * u1) * (1.0 - u1) - (1.0 - theta)
    c = v * (1.0 - theta + theta * u1) ** 2
    # This equivalent sum of squares avoids cancellation in the discriminant.
    root_delta = np.sqrt((1.0 - v) * (1.0 - theta) ** 2 + v * (1.0 - theta + 2.0 * theta * u1) ** 2)
    u2 = np.empty_like(u1)
    rationalized = b < 0
    u2[rationalized] = 2.0 * c[rationalized] / (root_delta[rationalized] - b[rationalized])
    u2[~rationalized] = (-b[~rationalized] - root_delta[~rationalized]) / (2.0 * a[~rationalized])
    return u1, u2


def simulate_frank(
    theta: float, n_samples: int, random_state: object = None
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate from the Frank copula via its closed-form conditional-CDF
    inversion for any finite ``theta``. Zero gives independent uniforms;
    log-space evaluation supports strong positive or negative dependence.
    """
    if not np.isfinite(theta):
        raise ValueError("Frank theta must be finite")
    rng = np.random.default_rng(random_state)
    u1 = rng.random(n_samples)
    v2 = rng.random(n_samples)

    if theta == 0.0:
        return u1, v2
    if abs(theta) < 1e-8:
        # The omitted term is O(theta**2), below double precision here.
        u2 = v2 + 0.5 * theta * v2 * (1.0 - v2) * (2.0 * u1 - 1.0)
        return u1, u2

    # Reflect the second coordinate for negative dependence. Reflecting the
    # conditional probability too preserves the inverse-CDF random stream.
    positive_theta = abs(theta)
    v = v2 if theta > 0 else 1.0 - v2
    if positive_theta < 1.0:
        denominator = v + (1.0 - v) * np.exp(-positive_theta * u1)
        u2 = -np.log1p(v * np.expm1(-positive_theta) / denominator) / positive_theta
    else:
        with np.errstate(divide="ignore"):
            log_v, log_one_minus_v = np.log(v), np.log1p(-v)
        log_numerator = np.logaddexp(log_v - positive_theta, log_one_minus_v - positive_theta * u1)
        log_denominator = np.logaddexp(log_v, log_one_minus_v - positive_theta * u1)
        u2 = (log_denominator - log_numerator) / positive_theta
    if theta < 0:
        u2 = 1.0 - u2
    return u1, u2


def simulate_gaussian_copula(
    corr: np.ndarray, n_samples: int, random_state: object = None
) -> np.ndarray:
    """Simulate from the Gaussian copula with correlation matrix `corr`
    (``k_dim x k_dim``, ``k_dim >= 2``): Cholesky-correlate standard
    normal draws, then map through the standard normal CDF.
    """
    corr = np.asarray(corr, dtype=float)
    rng = np.random.default_rng(random_state)
    z = rng.standard_normal((n_samples, corr.shape[0]))
    correlated = z @ np.linalg.cholesky(corr).T
    return normdist.cdf(correlated)


def simulate_student_copula(
    corr: np.ndarray, nu: float, n_samples: int, random_state: object = None
) -> np.ndarray:
    """Simulate from the Student-t copula with correlation matrix `corr`
    and `nu` degrees of freedom: Cholesky-correlate standard normal
    draws, scale by an independent chi-squared draw, then map through
    the Student-t CDF.
    """
    corr = np.asarray(corr, dtype=float)
    rng = np.random.default_rng(random_state)
    n = rng.standard_normal((n_samples, corr.shape[0]))
    chi2 = rng.chisquare(nu, size=n_samples)

    correlated = n @ np.linalg.cholesky(corr).T
    scaled = correlated / np.sqrt(chi2 / nu)[:, None]
    return tdist.cdf(scaled, nu)


def empirical_quantile_transform(u: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Interpolate observed margins at copula probabilities in [0, 1].

    Each column of `u` holds draws for one variable. Supply a separate
    reference sample per column of `x` or a single 1D sample shared by all
    columns. Sorted observation i lies at probability i/n, starting at zero.
    The largest observation applies throughout the final interval, including 1.
    """
    u = np.asarray(u, dtype=float)
    x = np.asarray(x, dtype=float)
    if u.ndim != 2 or not np.all((0 <= u) & (u <= 1)):
        raise ValueError("u must be a matrix of probabilities in [0, 1]")
    if x.ndim not in (1, 2) or not len(x) or (x.ndim == 2 and x.shape[1] != u.shape[1]):
        raise ValueError("x must be a nonempty vector or a matrix with one column per margin")
    grid = np.arange(len(x)) / len(x)
    sorted_x = np.sort(x, axis=0)
    y = np.empty_like(u)
    for i in range(u.shape[1]):
        sample = sorted_x if x.ndim == 1 else sorted_x[:, i]
        y[:, i] = np.interp(u[:, i], grid, sample)
    return y

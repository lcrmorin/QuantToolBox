"""Single-factor Gaussian credit thresholds and Vasicek default-rate measures.

``invcdf_default_rate`` and ``vasicek_density`` use the Vasicek (2002)
large-homogeneous-portfolio formulas for the limiting default-rate distribution.

``thresholds_from_matrix`` uses finite outer thresholds of +/-10 by default.
Smaller ``inf_limit`` values truncate more probability mass, so implied
probabilities can differ from the normalized input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class SingleFactorThresholdsResult:
    """Gaussian thresholds for each origin/destination rating pair.

    ``z1`` and ``z2`` bound each destination bucket; ``p_ij`` contains the
    row-normalized transition probabilities. ``Phi(z2) - Phi(z1)`` recovers
    those probabilities up to finite-tail truncation and rounding error.
    """

    z1: np.ndarray
    z2: np.ndarray
    p_ij: np.ndarray


def thresholds_from_matrix(p: np.ndarray, inf_limit: float = 10.0) -> SingleFactorThresholdsResult:
    """Convert a row-stochastic rating-transition matrix `p` into
    single-factor Gaussian-copula conditioning thresholds bracketing each
    destination rating.

    Cumulative-probability thresholds ``z_ij = Phi^-1(cumsum(p_ij))`` are
    clipped to +/- `inf_limit`, including interior cutoffs. This preserves
    bucket ordering even for a small cap. The implied bucket probabilities
    retain only mass inside those finite limits; ``p_ij`` is the original
    row-normalized matrix. Input rows must have positive mass and contain
    finite nonnegative entries; ``inf_limit`` must be finite and positive.
    """
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or p.shape[0] == 0:
        raise ValueError("p must be a nonempty square matrix")
    if np.any(~np.isfinite(p)) or np.any(p < 0):
        raise ValueError("Transition probabilities must be finite and nonnegative")
    row_sums = p.sum(axis=1, keepdims=True)
    if np.any(~np.isfinite(row_sums)) or np.any(row_sums <= 0):
        raise ValueError("Each transition row must have finite positive mass")
    if not np.isfinite(inf_limit) or inf_limit <= 0:
        raise ValueError("inf_limit must be finite and positive")
    k = p.shape[0]
    p_ij = p / row_sums
    p_cum = np.clip(np.cumsum(p_ij, axis=1), 0.0, 1.0)
    z_ij = np.clip(norm.ppf(p_cum), -inf_limit, inf_limit)

    z1 = np.hstack([-inf_limit * np.ones((k, 1)), z_ij[:, :-1]])
    z2 = np.hstack([z_ij[:, :-1], inf_limit * np.ones((k, 1))])
    return SingleFactorThresholdsResult(z1=z1, z2=z2, p_ij=p_ij)


def invcdf_default_rate(
    alpha: np.ndarray | float, default_prob: np.ndarray | float, rho: np.ndarray | float
) -> np.ndarray | float:
    """Vasicek single-factor / large-homogeneous-portfolio default-rate
    quantile at confidence level `alpha` (the Basel IRB "worst-case
    default rate"), given an obligor-level unconditional default
    probability `default_prob` and asset correlation `rho`.
    """
    return norm.cdf((norm.ppf(default_prob) + np.sqrt(rho) * norm.ppf(alpha)) / np.sqrt(1 - rho))


def vasicek_density(
    d: np.ndarray | float, default_prob: np.ndarray | float, rho: np.ndarray | float
) -> np.ndarray | float:
    """Closed-form limiting density of the single-factor Vasicek
    portfolio default rate `d`, given obligor-level unconditional default
    probability `default_prob` and asset correlation `rho`.
    """
    x = norm.ppf(d)
    return np.sqrt((1 - rho) / rho) * np.exp(
        0.5 * x**2 - (np.sqrt(1 - rho) * x - norm.ppf(default_prob)) ** 2 / (2 * rho)
    )


def finite_default_pmf(n, probability, correlation, *, epsabs=1e-10, epsrel=1e-9):
    """Default-count probabilities for n homogeneous Gaussian-factor obligors.

    Returns n+1 probabilities for counts 0,...,n. Conditional defaults are
    independent with probability Phi((Phi^-1(p)-sqrt(rho)*factor)/sqrt(1-rho)).
    Integrates over the entire normal factor support, with subdivision near the
    transition for correlations close to one. rho=0 is binomial; rho=1 puts all
    mass at zero and n. Probability endpoints and n=0 are exact.
    Quadrature failure raises ``RuntimeError``; results are not renormalized.
    """
    from scipy.integrate import quad_vec
    from scipy.stats import binom

    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    if (
        not np.isfinite([probability, correlation]).all()
        or not 0 <= probability <= 1
        or not 0 <= correlation <= 1
    ):
        raise ValueError("probability and correlation must lie in [0, 1]")
    if not np.isfinite([epsabs, epsrel]).all() or epsabs <= 0 or epsrel <= 0:
        raise ValueError("quadrature tolerances must be finite and positive")
    k = np.arange(n + 1)
    if n == 0 or probability in (0, 1) or correlation == 0:
        return binom.pmf(k, n, probability)
    if correlation == 1:
        mass = np.zeros(n + 1)
        mass[0], mass[-1] = 1 - probability, probability
        return mass
    threshold = norm.ppf(probability)
    scale = np.sqrt(1 - correlation)
    loading = np.sqrt(correlation)

    def integrand(factor):
        conditional = norm.cdf((threshold - loading * factor) / scale)
        return binom.pmf(k, n, conditional) * norm.pdf(factor)

    center, width = threshold / loading, scale / loading
    points = [center - 8 * width, center, center + 8 * width] if correlation > 0.5 else None
    mass, _, info = quad_vec(
        integrand,
        -np.inf,
        np.inf,
        epsabs=epsabs,
        epsrel=epsrel,
        points=points,
        norm="max",
        full_output=True,
    )
    if not info.success or not np.isfinite(mass).all():
        raise RuntimeError(f"Default-count quadrature failed: {info.message}")
    return mass


def conditional_transition_probabilities(p, factor, correlation, *, inf_limit=None):
    """Conditional Gaussian rating-bucket probabilities for supplied scenarios.

    ``factor`` and ``correlation`` broadcast to a scenario shape; the result has
    shape ``scenario_shape + (origins, destinations)``. Larger factors shift the
    latent value toward higher-index destinations (usually default). Correlations
    are in [0,1); factor realizations are finite. Rows of p are normalized using
    ``thresholds_from_matrix``. By default outer thresholds are infinite, so rows
    sum to one. A positive finite ``inf_limit`` explicitly truncates all cutoffs;
    conditional row mass can then be below one and is not renormalized.
    """
    thresholds = thresholds_from_matrix(p, inf_limit=10.0 if inf_limit is None else inf_limit)
    if inf_limit is None:
        cumulative = np.clip(np.cumsum(thresholds.p_ij, axis=1)[:, :-1], 0, 1)
        cutoffs = norm.ppf(cumulative)
        k = len(thresholds.p_ij)
        z1 = np.column_stack((np.full(k, -np.inf), cutoffs))
        z2 = np.column_stack((cutoffs, np.full(k, np.inf)))
    else:
        z1, z2 = thresholds.z1, thresholds.z2
    factor, rho = np.broadcast_arrays(
        np.asarray(factor, dtype=float), np.asarray(correlation, dtype=float)
    )
    if (
        not np.isfinite(factor).all()
        or not np.isfinite(rho).all()
        or np.any((rho < 0) | (rho >= 1))
    ):
        raise ValueError("factors must be finite and correlations in [0,1)")
    shift = (np.sqrt(rho) * factor)[..., None, None]
    scale = np.sqrt(1 - rho)[..., None, None]
    lower, upper = (z1 - shift) / scale, (z2 - shift) / scale
    return np.where(lower > 0, norm.sf(lower) - norm.sf(upper), norm.cdf(upper) - norm.cdf(lower))

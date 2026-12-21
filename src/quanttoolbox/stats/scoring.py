"""Scoring transforms and aggregation.

Quantile and standardized-score transforms share a consistent interface.
``bz_score`` accepts caller-supplied beta shape parameters, including the
symmetric Beta(2, 2) and asymmetric Beta(2.5, 1.5) cases.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as scipy_stats

from quanttoolbox.stats.distributions import normal_cdf, normal_ppf


def qscore(x: np.ndarray, scaling: float = 1.0) -> np.ndarray:
    """Rescaled-rank score: rank(x) / (n + 1), times `scaling`."""
    x = np.asarray(x, dtype=float)
    q = scipy_stats.rankdata(x) / (len(x) + 1)
    return scaling * q


def zscore(x: np.ndarray) -> np.ndarray:
    """Standard z-score: (x - mean(x)) / std(x)."""
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / x.std()


def aggregate(s1: np.ndarray, s2: np.ndarray, w1: float, w2: float) -> np.ndarray:
    """Weighted aggregation of two already-computed scores: w1*s1 + w2*s2."""
    return w1 * np.asarray(s1) + w2 * np.asarray(s2)


def qz_score(x: np.ndarray, scaling: float = 1.0) -> np.ndarray | float:
    """z-score mapped through the normal CDF, times `scaling`."""
    return scaling * normal_cdf(zscore(x))


def zq_score(x: np.ndarray) -> np.ndarray | float:
    """q-score (scaling=1) mapped through the normal quantile function."""
    return normal_ppf(qscore(x, 1.0))


def bz_score(x: np.ndarray, a: float = 2.0, b: float = 2.0) -> np.ndarray:
    """z-score -> normal CDF -> Beta(a, b) quantile function."""
    u = normal_cdf(zscore(x))
    return scipy_stats.beta.ppf(u, a, b)

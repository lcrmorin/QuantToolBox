"""Species-area relationships, abundance, rarefaction, and extinction dynamics.

Area relationships accept individual species counts or an abundance histogram.
``species_abundance_distribution`` supports unique counts, Preston octave
classes, and custom breakpoints. Bins follow NumPy's half-open convention;
octave indices use ``floor(log2(n))``.

Hurlbert rarefaction offers a direct binomial-coefficient calculation and a
log-gamma calculation. The latter avoids coefficient overflow for large samples.
"""

from __future__ import annotations

import numpy as np
from scipy.special import comb, gammaln


def species_area_relationship(
    n_i: np.ndarray, s_j: np.ndarray | None, area_total: float, area: np.ndarray | float
) -> np.ndarray:
    """Expected number of species found in a sub-area `area` out of a total
    surveyed area `area_total`, given either per-species individual counts
    `n_i` (`s_j=None`), or a species-abundance histogram `s_j` (number of
    species with exactly `j` = 1, 2, ... individuals).
    """
    area = np.asarray(area, dtype=float)
    ratio = 1.0 - area / area_total

    if s_j is None:
        n_i = np.asarray(n_i, dtype=float)
        total_species = n_i.shape[0]
        term = np.sum(ratio[..., None] ** n_i, axis=-1)
        return total_species - term

    s_j = np.asarray(s_j, dtype=float)
    total_species = np.sum(s_j)
    j = np.arange(1, s_j.shape[0] + 1)
    term = np.sum(s_j * ratio[..., None] ** j, axis=-1)
    return total_species - term


def endemics_area_relationship(
    n_i: np.ndarray, s_j: np.ndarray | None, area_total: float, area: np.ndarray | float
) -> np.ndarray:
    """Expected number of species confined entirely within a sub-area
    `area` out of a total surveyed area `area_total` ("endemics"), given
    either per-species individual counts `n_i` (`s_j=None`), or a
    species-abundance histogram `s_j`.
    """
    area = np.asarray(area, dtype=float)
    ratio = area / area_total

    if s_j is None:
        n_i = np.asarray(n_i, dtype=float)
        return np.sum(ratio[..., None] ** n_i, axis=-1)

    s_j = np.asarray(s_j, dtype=float)
    j = np.arange(1, s_j.shape[0] + 1)
    return np.sum(s_j * ratio[..., None] ** j, axis=-1)


def species_abundance_distribution(
    n_i: np.ndarray, breaks: np.ndarray | str | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Bin per-species individual counts `n_i` into a species-abundance
    histogram: `s[k]` species fall into abundance class `j[k]`.

    - `breaks=None` (default): one class per distinct count value in `n_i`.
    - `breaks="octave"`: Preston's log2 "octave" classes, class `k`
      (`k=0,1,2,...`) covering `2**k <= n < 2**(k+1)` (so `k=0` is `n=1`;
      `k=1` is `n` in `{2,3}`; `k=2` is `n` in `{4,...,7}`; etc.), assigned
      via `k = floor(log2(n))`.
    - `breaks=<array>`: custom upper breakpoints; classes are the
      `numpy.histogram` bins of `n_i` over `[0, *breaks]` (all classes
      half-open `[lower, upper)` except the last, which is closed at both
      ends); `j[k]` is the midpoint of class `k`'s range.

    Returns `(j, s, breaks)` -- `breaks` is `None` for the default mode.

    Note: the `"octave"` and `<array>` modes' bucket-assignment rule below
    was corrected to this numpy-native `np.histogram`/`floor(log2(n))`
    convention from an earlier, non-numpy-native inclusive rule (each
    class taken as `(prev_break, this_break]`, closed at the top and open
    at the bottom, with the first class starting from `n=1`/`n=0` rather
    than a numpy-style half-open `[0, this_break)`). On real survey data
    with non-integer abundance counts (Whittaker's Siskiyou Mountains tree
    survey), the two conventions disagree: HSF-Notebooks chapter 05c's
    independent reimplementation of this function -- built and used
    without reference to this toolbox version -- was cross-checked against
    it and found to classify some individual counts into different
    buckets. This toolbox's binning was corrected to match the notebook's
    (and numpy's own) convention exactly; see
    `tests/sustainable_finance/test_ecology.py` for the real-data
    cross-check.
    """
    n_i = np.asarray(n_i, dtype=float)

    if breaks is None:
        j = np.unique(n_i)
        s = np.array([np.sum(n_i == jj) for jj in j], dtype=float)
        return j, s, None

    if isinstance(breaks, str):
        if breaks.lower() != "octave":
            raise ValueError("breaks must be None, 'octave', or an array of breakpoints")
        k = np.floor(np.log2(n_i)).astype(int)
        k_max = int(k.max())
        octaves = np.arange(0, k_max + 1)
        s = np.array([np.sum(k == kk) for kk in octaves], dtype=float)
        octave_breaks = 2.0 ** (octaves + 1)
        return octaves.astype(float), s, octave_breaks

    breaks = np.asarray(breaks, dtype=float)
    edges = np.concatenate([[0.0], breaks])
    s, _ = np.histogram(n_i, bins=edges)
    j = 0.5 * (edges[:-1] + edges[1:])
    return j, s.astype(float), breaks


def hurlbert(n_i: np.ndarray, m: int, method: int = 1) -> float:
    """Hurlbert's rarefaction estimator: expected number of species present
    in a random sample of `m` individuals drawn (without replacement) from
    a community with per-species counts `n_i`.

    `method=2` uses a log-gamma formulation (via `scipy.special.gammaln`)
    for numerical stability at large sample sizes; `method=1` (default)
    computes the binomial-coefficient ratio directly.
    """
    n_i = np.asarray(n_i, dtype=float)
    n = np.sum(n_i)

    sac = 0.0
    for n_s in n_i:
        if (n - n_s) >= m:
            if method == 2:
                log_q = (
                    gammaln(n - n_s + 1)
                    + gammaln(n - m + 1)
                    - (gammaln(n + 1) + gammaln(n - n_s - m + 1))
                )
                q = np.exp(log_q)
            else:
                q = comb(n - n_s, m) / comb(n, m)
            sac += 1.0 - q
        else:
            sac += 1.0

    return float(sac)


def _fn_lambda_t(S_t: np.ndarray | float, lambda_0: float, beta1: float, S_s: float) -> np.ndarray:
    """Colonization rate `lambda(S)`: `=lambda_0` at `S=0`, decaying to `0`
    at `S=S_s` (a saturating island); `=0` for `S>S_s`. Internal helper for
    `fn_delta_t`.
    """
    S_t = np.asarray(S_t, dtype=float)
    lambda_t = (
        lambda_0
        * (np.exp(-((S_t / S_s) ** (beta1 * lambda_0))) - np.exp(-1.0))
        / (1.0 - np.exp(-1.0))
    )
    lambda_s = 0.0
    e = S_t <= S_s
    return np.where(e, lambda_t, lambda_s)


def _fn_mu_long_t(S_t: np.ndarray | float, mu_s: float, beta2: float, S_s: float) -> np.ndarray:
    """Long-term extinction rate `mu^long(S)`: `=0` at `S=0`, rising to
    `mu_s` at `S=S_s`; `=mu_s` for `S>S_s`. Internal helper for
    `fn_delta_t`.
    """
    S_t = np.asarray(S_t, dtype=float)
    mu_long_t = mu_s * (np.exp((S_t / S_s) ** (beta2 * mu_s)) - 1.0) / (np.exp(1.0) - 1.0)
    e = S_t <= S_s
    return np.where(e, mu_long_t, mu_s)


def _fn_mu_short_t(
    S_t: np.ndarray | float,
    lambda_t: np.ndarray | float,
    beta3: float,
    beta4: float,
    S_s: float,
) -> np.ndarray:
    """Short-term extinction rate `mu^short(S) = beta3*lambda(S)*exp(-beta4*S)`
    -- proportional to the colonization rate (recently-arrived species are
    more extinction-prone); `=0` for `S>S_s`. Internal helper for
    `fn_delta_t`.
    """
    S_t = np.asarray(S_t, dtype=float)
    mu_short_t = beta3 * lambda_t * np.exp(-beta4 * S_t)
    eta_s = 0.0
    e = S_t <= S_s
    return np.where(e, mu_short_t, eta_s)


def fn_delta_t(
    S_t: np.ndarray | float,
    lambda_0: float,
    beta1: float,
    mu_s: float,
    beta2: float,
    beta3: float,
    beta4: float,
    S_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Net species-richness growth rate `delta(S) = lambda(S) - mu(S)` of a
    colonization-extinction equilibrium model (the theory of island
    biogeography, TIB), where `mu(S) = mu^long(S) + mu^short(S)`:

    - `lambda(S)`: colonization rate, `=lambda_0` at `S=0`, decaying to
      `0` at the saturation richness `S=S_s`.
    - `mu^long(S)`: long-term extinction rate, `=0` at `S=0`, rising to
      `mu_s` at `S=S_s`.
    - `mu^short(S) = beta3*lambda(S)*exp(-beta4*S)`: a short-term
      extinction component proportional to the colonization rate
      (recently-arrived species are more extinction-prone).

    `S_t` is clipped to `S_t = max(0, S_t)` before evaluation, so the
    ODE/root-finder driving `dS/dt = delta(S)` never evaluates the model
    at a negative richness -- this clip protects only this one function
    evaluation, not the ODE trajectory as a whole (an unclipped `S(t)` can
    still run negative between evaluations if `delta(S)` stays negative
    all the way down).

    Returns `(delta_t, lambda_t, mu_long_t, mu_short_t, mu_t)`. Used for
    equilibrium root-finding (`delta_t == 0`), ODE trajectory integration
    (`dS/dt = delta_t`), and comparative-statics sweeps over the model
    parameters.
    """
    S_t = np.maximum(0.0, np.asarray(S_t, dtype=float))
    lambda_t = _fn_lambda_t(S_t, lambda_0, beta1, S_s)
    mu_long_t = _fn_mu_long_t(S_t, mu_s, beta2, S_s)
    mu_short_t = _fn_mu_short_t(S_t, lambda_t, beta3, beta4, S_s)
    mu_t = mu_long_t + mu_short_t
    delta_t = lambda_t - mu_t
    return delta_t, lambda_t, mu_long_t, mu_short_t, mu_t


def chao2_bias_corrected(incidences, n_units):
    """Bias-corrected incidence-based Chao2 richness estimate.

    incidences counts occupied sampling units per species, not individuals.
    Integers from zero through n_units are allowed; n_units is a positive integer.
    Returns S_obs + (m-1)/m * Q1*(Q1-1)/(2*(Q2+1)), with Q1/Q2 counting species
    in exactly one/two units. Empty or all-zero incidences return zero. The one-unit
    correction is zero; that does not imply the pool is exhaustively sampled.
    """
    if (
        isinstance(n_units, (bool, np.bool_))
        or not isinstance(n_units, (int, np.integer))
        or n_units <= 0
    ):
        raise ValueError("n_units must be a positive integer")
    counts = np.asarray(incidences, dtype=float)
    if (
        counts.ndim != 1
        or not np.isfinite(counts).all()
        or np.any(counts != np.floor(counts))
        or np.any((counts < 0) | (counts > n_units))
    ):
        raise ValueError("incidences must be integer counts between zero and n_units")
    observed = np.count_nonzero(counts)
    q1, q2 = np.count_nonzero(counts == 1), np.count_nonzero(counts == 2)
    return float(observed + (n_units - 1) / n_units * q1 * (q1 - 1) / (2 * (q2 + 1)))

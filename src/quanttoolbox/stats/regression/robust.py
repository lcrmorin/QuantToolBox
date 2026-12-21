"""Robust M-estimation with iteratively reweighted least squares.

The named losses follow the MATLAB toolbox's public API, with corrected
Huber loss and inference. Huber's cutoff is in response units: residuals
are not automatically standardized and no scale parameter is fitted.

Smooth-score fits use an empirical HC1 sandwich covariance, conditional
on a fixed full-rank design and independent observations. This permits
heteroskedasticity but does not adjust for serial or clustered dependence.
Coefficient p-values use the asymptotic normal approximation; ``t_stat``
retains its legacy name for the coefficient/standard-error ratio. Classical
OLS F tests do not apply to a general M-estimator, so ``f_stat`` and
``f_pvalue`` are unavailable (NaN).

LAD and quantile wrappers retain approximate IRLS fitting. Their nonsmooth
scores require additional density estimation for inference, which this module
does not supply: covariance, standard errors, and p-values are NaN, with
``inference_available=False``. For exact quantile fitting, use the separate
``quantile.quantile_regression`` linear-programming implementation.

Original: ects/{robust_regression,robust_huber_regression,
robust_lad_regression,robust_quantile_regression,
robust_inverse_quantile_regression}.m
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class RobustRegressionConfig:
    """Absolute coefficient-change tolerance and maximum IRLS iterations."""

    eps: float = 1e-6
    max_iters: int = 500


@dataclass
class RobustRegressionResult:
    beta: np.ndarray
    stderr: np.ndarray
    vcv: np.ndarray
    residuals: np.ndarray
    converged: bool
    n_iters: int
    weights: np.ndarray
    t_stat: np.ndarray
    p_value: np.ndarray
    r_squared: float
    r_squared_adj: float
    r_squared_centered: float
    r_squared_centered_adj: float
    sigma2: float
    sigma: float
    rss: float
    tss: float
    tss_centered: float
    ess: float
    ess_centered: float
    f_stat: float
    f_pvalue: float
    df_residual: int
    n_obs: int
    n_obs_valid: int
    n_obs_missing: int
    inference_available: bool = False
    covariance_method: str = "unavailable"


def robust_regression(
    y: np.ndarray,
    x: np.ndarray,
    rho: Callable[[np.ndarray], np.ndarray],
    rho_prime: Callable[[np.ndarray], np.ndarray] | None = None,
    config: RobustRegressionConfig | None = None,
    *,
    rho_second: Callable[[np.ndarray], np.ndarray] | None = None,
    covariance: bool = True,
) -> RobustRegressionResult:
    """Fit a residual M-estimator with nonnegative IRLS weights.

    ``rho_prime`` is the residual score psi, not the derivative with respect
    to coefficients. IRLS requires psi(u)/u >= 0. Near-zero residuals are
    evaluated at a small sign-preserving floor to avoid negative or infinite
    weights. This makes nonsmooth fits approximate; inspect ``converged``.

    ``rho_second`` supplies psi' for the covariance; otherwise it is computed
    by central differences. Set ``covariance=False`` for nonsmooth scores
    such as LAD/quantile unless an appropriate sensitivity estimator has
    been provided. Inference also remains unavailable for unfinished fits
    or a singular sensitivity matrix.

    The HC1 covariance is n/(n-p) * A^-1 B A^-1, with
    A = X' diag(psi'(u)) X and B = X' diag(psi(u)^2) X. For quadratic loss
    this is the HC1 OLS sandwich, not the homoskedastic OLS covariance.
    Multiplying the loss by a positive constant leaves inference unchanged.
    RSS, residual mean square, and R-squared fields are descriptive fit
    summaries; they do not establish prediction quality or a classical F test.

    Rows containing NaN are omitted. The remaining design must be full rank
    with more observations than coefficients. Infinities are rejected.
    """
    if config is None:
        config = RobustRegressionConfig()
    if not np.isfinite(config.eps) or config.eps <= 0 or config.max_iters < 1:
        raise ValueError("eps must be positive and finite, and max_iters must be positive")

    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] != y.size or x.shape[1] == 0:
        raise ValueError("x must be a nonempty two-dimensional design matching y")
    if np.isinf(y).any() or np.isinf(x).any():
        raise ValueError("y and x must not contain infinite values")
    n_obs, n_params = x.shape
    valid = ~np.isnan(y) & ~np.isnan(x).any(axis=1)
    valid_idx = np.flatnonzero(valid)
    y_v, x_v = y[valid], x[valid]
    n_valid = y_v.size
    if n_valid <= n_params or np.linalg.matrix_rank(x_v) < n_params:
        raise ValueError(
            "the valid design must be full rank with positive residual degrees of freedom"
        )

    def derivative(fun, u):
        h = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(u))
        return (fun(u + h) - fun(u - h)) / (2 * h)

    if rho_prime is None:

        def rho_prime(u):
            return derivative(rho, u)

    # Preserve the residual sign; adding epsilon to u can reverse weights
    # for small negative residuals and no longer defines weighted least squares.
    floor = np.sqrt(np.finfo(float).eps) * max(1.0, float(np.std(y_v)))

    def irls_weights(u):
        u_safe = np.where(np.abs(u) < floor, np.where(u < 0, -floor, floor), u)
        weights = np.asarray(rho_prime(u_safe), dtype=float) / u_safe
        if not np.isfinite(weights).all() or np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError("the score must produce finite, nonnegative IRLS weights")
        return weights

    beta = np.linalg.lstsq(x_v, y_v, rcond=None)[0]
    converged = False
    n_iter = 0
    for _ in range(config.max_iters):
        n_iter += 1
        u = y_v - x_v @ beta
        w = irls_weights(u)
        # Normalization changes neither the weighted least-squares solution
        # nor the score equation, and removes arbitrary loss scaling.
        sqrt_w = np.sqrt(w / np.max(w))
        weighted_x = x_v * sqrt_w[:, None]
        if np.linalg.matrix_rank(weighted_x) < n_params:
            raise ValueError("IRLS weights leave a rank-deficient design")
        new_beta = np.linalg.lstsq(weighted_x, y_v * sqrt_w, rcond=None)[0]
        diff = np.max(np.abs(new_beta - beta))
        beta = new_beta
        if diff <= config.eps:
            converged = True
            break
    u = y_v - x_v @ beta
    w = irls_weights(u)

    df_u = n_valid - n_params
    rss = float(u @ u)
    sigma2 = rss / df_u
    sigma = np.sqrt(sigma2)
    vcv = np.full((n_params, n_params), np.nan)
    inference_available = False
    covariance_method = "unavailable: covariance disabled for this score"
    if covariance:
        covariance_method = "unavailable: fit did not converge"
        if converged:
            psi = np.asarray(rho_prime(u), dtype=float)
            dpsi = np.broadcast_to(
                np.asarray(rho_second(u) if rho_second is not None else derivative(rho_prime, u)),
                u.shape,
            )
            bread = x_v.T @ (dpsi[:, None] * x_v)
            meat = x_v.T @ (psi[:, None] ** 2 * x_v)
            covariance_method = "unavailable: singular or nonfinite score sensitivity"
            if (
                np.isfinite(bread).all()
                and np.isfinite(meat).all()
                and np.linalg.matrix_rank(bread) == n_params
            ):
                left = np.linalg.solve(bread, meat)
                sandwich = np.linalg.solve(bread, left.T).T
                vcv = (n_valid / df_u) * (sandwich + sandwich.T) / 2
                inference_available = True
                covariance_method = "HC1 M-estimator sandwich"
    stderr = np.sqrt(np.maximum(np.diag(vcv), 0.0))
    t_stat = np.divide(beta, stderr, out=np.full(n_params, np.nan), where=stderr > 0)
    p_value = 2 * norm.sf(np.abs(t_stat))

    tss = float(y_v @ y_v)
    yc = y_v - y_v.mean()
    tss_c = float(yc @ yc)
    r_squared = 1 - rss / tss if tss > 0 else np.nan
    r_squared_c = 1 - rss / tss_c if tss_c > 0 else np.nan
    r_squared_adj = 1 - (rss / df_u) / (tss / (n_valid - 1)) if tss > 0 else np.nan
    r_squared_c_adj = 1 - (rss / df_u) / (tss_c / (n_valid - 1)) if tss_c > 0 else np.nan
    residuals = np.full(n_obs, np.nan)
    residuals[valid_idx] = u

    return RobustRegressionResult(
        beta=beta,
        stderr=stderr,
        vcv=vcv,
        residuals=residuals,
        converged=converged,
        n_iters=n_iter,
        weights=w,
        t_stat=t_stat,
        p_value=p_value,
        r_squared=r_squared,
        r_squared_adj=r_squared_adj,
        r_squared_centered=r_squared_c,
        r_squared_centered_adj=r_squared_c_adj,
        sigma2=sigma2,
        sigma=sigma,
        rss=rss,
        tss=tss,
        tss_centered=tss_c,
        ess=tss - rss,
        ess_centered=tss_c - rss,
        f_stat=np.nan,
        f_pvalue=np.nan,
        df_residual=df_u,
        n_obs=n_obs,
        n_obs_valid=n_valid,
        n_obs_missing=n_obs - n_valid,
        inference_available=inference_available,
        covariance_method=covariance_method,
    )


def huber_regression(
    y: np.ndarray,
    x: np.ndarray,
    c: float = 1.345,
    config: RobustRegressionConfig | None = None,
) -> RobustRegressionResult:
    """Huber regression with cutoff ``c`` in the response's units.

    The loss is u^2/2 for |u| <= c and c*|u| - c^2/2 otherwise, with
    continuous clipped score. Residuals are not standardized automatically.
    The conventional c=1.345 efficiency statement assumes unit-scale normal
    errors; for a different known scale s, use c=1.345*s. If fitting a
    standardized response instead, transform fitted coefficients and
    covariance back to the original response units.

    Inference uses the fixed-cutoff HC1 sandwich described in
    ``robust_regression``; it does not account for an estimated cutoff.
    """
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c must be positive and finite")

    def rho(u: np.ndarray) -> np.ndarray:
        return np.where(np.abs(u) <= c, 0.5 * u**2, c * np.abs(u) - 0.5 * c**2)

    def rho_prime(u: np.ndarray) -> np.ndarray:
        return np.clip(u, -c, c)

    def rho_second(u: np.ndarray) -> np.ndarray:
        return (np.abs(u) < c).astype(float)

    return robust_regression(y, x, rho, rho_prime, config, rho_second=rho_second)


def lad_regression(
    y: np.ndarray, x: np.ndarray, config: RobustRegressionConfig | None = None
) -> RobustRegressionResult:
    """Approximate least absolute deviations (median) regression via IRLS.

    Reciprocal-residual weights use a sign-preserving floor, so the fit is
    an approximation to nonsmooth LAD. Check convergence and compare absolute
    loss with the exact median-regression LP when precision matters.
    Inference is unavailable without an additional residual-density estimator.

    Original: ects/robust_lad_regression.m
    """
    if config is None:
        config = RobustRegressionConfig()

    def rho(u: np.ndarray) -> np.ndarray:
        return np.abs(u)

    def rho_prime(u: np.ndarray) -> np.ndarray:
        return np.sign(u)

    return robust_regression(y, x, rho, rho_prime, config, covariance=False)


def quantile_m_regression(
    y: np.ndarray,
    x: np.ndarray,
    alpha: float,
    config: RobustRegressionConfig | None = None,
) -> RobustRegressionResult:
    """Quantile regression at level alpha via IRLS M-estimation (see module
    docstring for how this differs from the exact LP-based
    ``quantile.quantile_regression``). Covariance and p-values are unavailable
    because no residual-density estimator is supplied for this nonsmooth score.

    Original: ects/robust_quantile_regression.m
    """
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if config is None:
        config = RobustRegressionConfig()

    def rho(u: np.ndarray) -> np.ndarray:
        return u * (alpha - (u < 0))

    def rho_prime(u: np.ndarray) -> np.ndarray:
        return alpha - (u < 0).astype(float)

    return robust_regression(y, x, rho, rho_prime, config, covariance=False)


def inverse_quantile_m_regression(
    y: np.ndarray,
    x: np.ndarray,
    alpha: float,
    config: RobustRegressionConfig | None = None,
) -> RobustRegressionResult:
    """Fit inverse quantile regression.

    Weight the loss by the residual's sign, complementary to
    ``quantile_m_regression``. Covariance and p-values are unavailable for
    this nonsmooth score.

    Original: ects/robust_inverse_quantile_regression.m
    """
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if config is None:
        config = RobustRegressionConfig()

    def rho(u: np.ndarray) -> np.ndarray:
        return u * ((u > 0).astype(float) - alpha)

    def rho_prime(u: np.ndarray) -> np.ndarray:
        return (u > 0).astype(float) - alpha

    return robust_regression(y, x, rho, rho_prime, config, covariance=False)

"""Constrained OLS, GMM, and Maximum Likelihood estimation with linear
parameter restrictions.

Ported from QuantToolBox/ects/{ols_estimation,ols_constrained_estimation,
gmm_estimation,gmm_constrained_estimation,ml_estimation,
ml_constrained_estimation}.m

Translation notes:

- All three estimators share the same "linear restriction" pattern: the
  full parameter vector theta = RR @ gamma + r for a free parameter gamma,
  where RR/r default to the identity/zero (i.e. no restriction). This is
  ported as-is via an optional ``restriction=(RR, r)`` argument.
- The unconstrained convenience wrappers (ols_estimation.m,
  gmm_estimation.m, ml_estimation.m -- each just a nargin-dispatch stub
  calling the "_constrained_" version with default arguments) are not
  ported as separate functions; call the functions below with
  ``restriction=None`` for the same effect.
- GMM/ML optimization: MATLAB's ``fminunc``/``fmincon`` (with a
  trust-region-vs-quasi-Newton branch depending on whether analytical
  gradients/Hessians were supplied) is replaced throughout by
  ``scipy.optimize.minimize`` (BFGS by default, Newton-CG if an
  analytical Hessian is supplied) -- both are standard local optimizers
  for smooth objectives and the choice of exact algorithm doesn't change
  what's being estimated.
- GMM's iteratively-updated efficient weighting matrix uses a
  Bartlett-kernel (Newey-West-style) HAC covariance of the moments,
  ported directly (``_bartlett_covariance``).
- ML's three covariance estimator options (Hessian-based, OPG, and
  heteroskedasticity-consistent "sandwich") are all ported, selected via
  ``cov="hessian"|"opg"|"hc"``.
- MATLAB's ``global Print_Results``/``GMM_*``/``ML_*`` blocks are replaced
  by ``quanttoolbox.config.EstimationConfig``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2, f, t

from quanttoolbox.config import EstimationConfig


def _default_restriction(n_params: int) -> tuple[np.ndarray, np.ndarray]:
    return np.eye(n_params), np.zeros(n_params)


@dataclass
class OLSEstimationResult:
    """Weighted/restricted fit with separate centered and uncentered R-squared.

    ``has_intercept`` indicates a constant direction in the effective free
    design, not an intercept fixed by an affine offset. ``f_test_available``
    is false when no supported omnibus comparison is defined.
    """

    beta: np.ndarray
    stderr: np.ndarray
    vcv: np.ndarray
    residuals: np.ndarray
    t_stat: np.ndarray
    p_value: np.ndarray
    r_squared: float
    r_squared_adj: float
    r_squared_centered: float
    r_squared_centered_adj: float
    sigma: float
    sigma2: float
    f_stat: float
    f_pvalue: float
    df_residual: int
    n_obs: int
    n_obs_valid: int
    has_intercept: bool | None = None
    df_model: int | None = None
    f_test_available: bool = False


def ols_estimation(
    y: np.ndarray,
    x: np.ndarray,
    restriction: tuple[np.ndarray, np.ndarray] | None = None,
    weights: np.ndarray | None = None,
) -> OLSEstimationResult:
    """Weighted, linearly-restricted OLS with ``beta = RR @ gamma + r``.

    Estimate free coefficients from the square-root-weighted design using
    least squares, without forming normal equations. Weights must be finite
    and nonnegative; zero-weight and NaN-data rows are excluded. No intercept
    is added. The free design must have full column rank and positive residual
    degrees of freedom; otherwise ``ValueError`` reports unsupported inference.
    Covariance retains ``weighted SSE / (n_valid - n_free)`` normalization,
    evaluated with an SVD factor and mapped through RR into coefficient space.

    ``r_squared`` and ``r_squared_adj`` use the uncentered response sum of
    squares (baseline degrees of freedom n_valid); their ``_centered``
    counterparts use the weighted response mean (baseline n_valid - 1).
    For unrestricted or homogeneous restrictions (r is zero), the omnibus F
    test uses the centered baseline if a constant is in the effective free
    design's column space, otherwise the zero-response baseline. Its model
    degrees of freedom are n_free minus that intercept indicator. Nonzero
    affine offsets, no model degrees of freedom, or zero baseline variation
    leave F and its p-value unavailable rather than assuming a comparison null.

    Original: ects/{ols_estimation,ols_constrained_estimation}.m
    """
    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] != y.size or x.shape[1] == 0:
        raise ValueError("ols_estimation requires a 2-D design with one row per response")
    n_obs, n_params = x.shape

    rr, r = _default_restriction(n_params) if restriction is None else restriction
    rr = np.asarray(rr, dtype=float)
    r = np.asarray(r, dtype=float).flatten()
    if rr.ndim != 2 or rr.shape[0] != n_params or r.size != n_params:
        raise ValueError("restriction must have RR.shape=(n_params, n_free) and r.size=n_params")
    if not np.isfinite(rr).all() or not np.isfinite(r).all():
        raise ValueError("restriction values must be finite")
    n_free = rr.shape[1]

    w = np.ones(n_obs) if weights is None else np.asarray(weights, dtype=float).flatten()
    if w.size != n_obs or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("weights must have one finite nonnegative value per observation")
    valid = ~np.isnan(y) & ~np.isnan(x).any(axis=1) & (w > 0)
    valid_idx = np.where(valid)[0]
    y_v, x_v, w_v = y[valid], x[valid], w[valid]
    n_valid = y_v.shape[0]
    if n_valid == 0:
        raise ValueError("ols_estimation requires at least one valid positive-weight observation")
    if not np.isfinite(y_v).all() or not np.isfinite(x_v).all():
        raise ValueError("ols_estimation does not accept infinite observations")

    root_w = np.sqrt(w_v)
    design = root_w[:, None] * (x_v @ rr)
    response = root_w * (y_v - x_v @ r)
    gamma, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    if rank != n_free:
        raise ValueError(
            "ols_estimation free parameters are not identifiable: rank-deficient design"
        )
    df_u = n_valid - n_free
    if df_u <= 0:
        raise ValueError("ols_estimation requires positive residual degrees of freedom")
    beta = rr @ gamma + r
    u = y_v - x_v @ beta
    rss = float(np.sum(w_v * u**2))

    sigma2 = rss / df_u
    sigma = np.sqrt(sigma2)
    left_vectors, singular_values, vh = np.linalg.svd(design, full_matrices=False)
    inverse_factor = rr @ (vh.T / singular_values)
    vcv = sigma2 * (inverse_factor @ inverse_factor.T)
    stderr = np.sqrt(np.diag(vcv))

    # A constant may be represented by several nonconstant columns. Inspect
    # the effective weighted column space, rather than only raw constant columns.
    constant_residual = root_w - left_vectors @ (left_vectors.T @ root_w)
    constant_tolerance = 10 * np.finfo(float).eps * max(design.shape) * np.linalg.norm(root_w)
    has_intercept = bool(n_free > 0 and np.linalg.norm(constant_residual) <= constant_tolerance)
    df_model = n_free - int(has_intercept)

    t_stat = beta / np.where(stderr == 0, np.nan, stderr)
    p_value = 2 * t.sf(np.abs(t_stat), df_u)

    tss = float(np.sum(w_v * y_v**2))
    y_bar = np.sum(w_v * y_v) / np.sum(w_v)
    tss_c = float(np.sum(w_v * (y_v - y_bar) ** 2))
    r_squared = 1 - rss / tss if tss > 0 else np.nan
    r_squared_adj = 1 - (rss / df_u) / (tss / n_valid) if tss > 0 else np.nan
    r_squared_c = 1 - rss / tss_c if tss_c > 0 else np.nan
    r_squared_c_adj = (
        1 - (rss / df_u) / (tss_c / (n_valid - 1)) if tss_c > 0 and n_valid > 1 else np.nan
    )

    baseline_tss = tss_c if has_intercept else tss
    f_test_available = bool(np.all(r == 0) and df_model > 0 and baseline_tss > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_stat = (
            float(np.divide((baseline_tss - rss) / df_model, rss / df_u))
            if f_test_available
            else np.nan
        )
    f_pvalue = f.sf(f_stat, df_model, df_u) if f_test_available else np.nan

    residuals = np.full(n_obs, np.nan)
    residuals[valid_idx] = u

    return OLSEstimationResult(
        beta=beta,
        stderr=stderr,
        vcv=vcv,
        residuals=residuals,
        t_stat=t_stat,
        p_value=p_value,
        r_squared=r_squared,
        r_squared_adj=r_squared_adj,
        r_squared_centered=r_squared_c,
        r_squared_centered_adj=r_squared_c_adj,
        sigma=sigma,
        sigma2=sigma2,
        f_stat=f_stat,
        f_pvalue=f_pvalue,
        df_residual=df_u,
        n_obs=n_obs,
        n_obs_valid=n_valid,
        has_intercept=has_intercept,
        df_model=df_model,
        f_test_available=f_test_available,
    )


def _bartlett_covariance(h: np.ndarray, n_lags: int) -> np.ndarray:
    """Bartlett-kernel (Newey-West-style) HAC covariance of moment
    conditions h (n_obs, n_moments).
    """
    n = h.shape[0]
    vcv = (h.T @ h) / n
    w = vcv.copy()
    for lag in range(1, n_lags + 1):
        lagged_h = np.vstack([np.full((lag, h.shape[1]), np.nan), h[:-lag]])
        valid = ~np.isnan(lagged_h).any(axis=1)
        cov_lag = (h[valid].T @ lagged_h[valid]) / n
        w = w + (1 - lag / (n_lags + 1)) * (cov_lag + cov_lag.T)
    return w


@dataclass
class GMMEstimationResult:
    theta: np.ndarray
    stderr: np.ndarray
    vcv: np.ndarray
    q_min: float
    jacobian: np.ndarray
    j_test: float
    j_test_pvalue: float
    df: int
    n_obs: int
    n_obs_valid: int
    converged: bool
    n_iters: int


def gmm_estimation(
    moments_fn: Callable[[np.ndarray], np.ndarray],
    sv: np.ndarray,
    restriction: tuple[np.ndarray, np.ndarray] | None = None,
    weights: np.ndarray | float = 1.0,
    jacobian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    weight_matrix: np.ndarray | None = None,
    n_lags: int = 0,
    config: EstimationConfig | None = None,
) -> GMMEstimationResult:
    """Estimate linearly restricted parameters by iterated efficient GMM.

    ``theta = RR @ gamma + r``. The criterion is ``g.T @ A @ g``, where
    ``g`` is the average of the observation-weighted moments. By default,
    A is updated to the inverse Bartlett/HAC moment covariance. A supplied
    ``weight_matrix`` is used directly as the fixed criterion weight A.
    Standard errors use the general sandwich covariance at the final fit,
    including when A is fixed or the initial parameters already minimize
    the criterion. ``jacobian_fn`` differentiates the weighted average g.

    Rows containing NaN at the initial parameters are treated as fixed
    missing observations. Subsequent trials must keep all retained moments
    finite. Convergence also requires successful inner optimization.

    Original: ects/{gmm_estimation,gmm_constrained_estimation}.m
    """
    if config is None:
        config = EstimationConfig()

    sv = np.asarray(sv, dtype=float).flatten()
    rr, r = _default_restriction(sv.size) if restriction is None else restriction
    rr = np.asarray(rr, dtype=float)
    r = np.asarray(r, dtype=float).flatten()
    n_free = rr.shape[1]

    h0 = np.asarray(moments_fn(rr @ sv + r), dtype=float)
    if h0.ndim == 1:
        h0 = h0[:, None]
    if h0.ndim != 2 or h0.shape[0] == 0:
        raise ValueError("gmm_estimation: moments must be a nonempty observation-by-moment array")
    n_obs, m = h0.shape
    w = np.broadcast_to(np.asarray(weights, dtype=float), (n_obs,))
    if not np.isfinite(w).all():
        raise ValueError("gmm_estimation: weights must be finite")
    valid = ~np.isnan(h0).any(axis=1)
    n_valid = int(valid.sum())
    if n_valid == 0 or not np.isfinite(h0[valid]).all():
        raise ValueError("gmm_estimation: initial moments need finite observed rows")
    df = n_valid - n_free

    if m < n_free:
        nan_p = np.full(rr.shape[0], np.nan)
        return GMMEstimationResult(
            theta=nan_p,
            stderr=nan_p,
            vcv=np.full((rr.shape[0], rr.shape[0]), np.nan),
            q_min=np.nan,
            jacobian=np.full((m, n_free), np.nan),
            j_test=np.nan,
            j_test_pvalue=np.nan,
            df=df,
            n_obs=n_obs,
            n_obs_valid=n_valid,
            converged=False,
            n_iters=0,
        )

    inv_w = np.eye(m) if weight_matrix is None else np.asarray(weight_matrix, dtype=float)
    if inv_w.shape != (m, m) or not np.isfinite(inv_w).all():
        raise ValueError("gmm_estimation: weight_matrix must be a finite square moment matrix")

    def _sample_moments(theta: np.ndarray) -> np.ndarray:
        h = np.asarray(moments_fn(theta), dtype=float)
        if h.ndim == 1:
            h = h[:, None]
        if h.shape != h0.shape:
            raise ValueError("gmm_estimation: moment dimensions changed during optimization")
        return w[valid, None] * h[valid]

    def _avg_moments(theta: np.ndarray) -> np.ndarray:
        h = _sample_moments(theta)
        return h.mean(axis=0) if np.isfinite(h).all() else np.full(m, np.nan)

    def _jacobian(theta: np.ndarray) -> np.ndarray:
        d = (
            np.asarray(jacobian_fn(theta), dtype=float)
            if jacobian_fn is not None
            else _numerical_jacobian(_avg_moments, theta)
        )
        return d @ rr

    def _objective(gamma: np.ndarray) -> float:
        g = _avg_moments(rr @ gamma + r)
        return float(g @ inv_w @ g) if np.isfinite(g).all() else np.inf

    def _gradient(gamma: np.ndarray) -> np.ndarray:
        theta = rr @ gamma + r
        return 2 * _jacobian(theta).T @ inv_w @ _avg_moments(theta)

    gamma = sv.copy()
    converged = False
    n_iter = 0
    for n_iter in range(1, config.max_iters + 1):  # noqa: B007 (returned below)
        result = minimize(
            _objective,
            gamma,
            method="BFGS",
            jac=_gradient,
            options={"gtol": config.tol, "maxiter": config.max_iters},
        )
        gamma_new = result.x
        h = _sample_moments(rr @ gamma_new + r)
        if not np.isfinite(h).all():
            break
        next_weight = (
            np.linalg.pinv(_bartlett_covariance(h, n_lags)) if weight_matrix is None else inv_w
        )
        parameters_stable = np.max(np.abs(gamma_new - gamma)) < config.tol
        weights_stable = np.allclose(next_weight, inv_w, rtol=config.tol, atol=config.tol)
        gamma = gamma_new
        inv_w = next_weight
        if not result.success:
            break
        if weight_matrix is not None or (parameters_stable and weights_stable):
            converged = True
            break

    theta = rr @ gamma + r
    h = _sample_moments(theta)
    moment_cov = _bartlett_covariance(h, n_lags)
    g_final = h.mean(axis=0)
    q_min = float(g_final @ inv_w @ g_final)
    d = _jacobian(theta)

    try:
        bread = np.linalg.inv(d.T @ inv_w @ d)
        influence = bread @ d.T @ inv_w
        vcv_gamma = influence @ moment_cov @ influence.T
    except np.linalg.LinAlgError:
        vcv_gamma = np.full((n_free, n_free), np.nan)
    vcv = rr @ vcv_gamma @ rr.T / n_valid
    vcv = (vcv + vcv.T) / 2
    stderr = np.sqrt(np.diag(vcv))

    if m > n_free:
        j_test = n_valid * q_min
        j_test_pvalue = float(chi2.sf(j_test, m - n_free))
    else:
        j_test, j_test_pvalue = 0.0, 0.0

    return GMMEstimationResult(
        theta=theta,
        stderr=stderr,
        vcv=vcv,
        q_min=q_min,
        jacobian=d,
        j_test=j_test,
        j_test_pvalue=j_test_pvalue,
        df=df,
        n_obs=n_obs,
        n_obs_valid=n_valid,
        converged=converged,
        n_iters=n_iter,
    )


def _numerical_jacobian(
    fn: Callable[[np.ndarray], np.ndarray], theta: np.ndarray, h: float = 1e-6
) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    f0 = np.atleast_1d(fn(theta))
    jac = np.zeros((f0.shape[0], theta.shape[0]))
    for i in range(theta.shape[0]):
        step = np.zeros_like(theta)
        step[i] = h
        jac[:, i] = (np.atleast_1d(fn(theta + step)) - np.atleast_1d(fn(theta - step))) / (2 * h)
    return jac


def _numerical_hessian(
    fn: Callable[[np.ndarray], float], theta: np.ndarray, h: float = 1e-4
) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    n = theta.shape[0]
    hess = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            step_i, step_j = np.zeros(n), np.zeros(n)
            step_i[i], step_j[j] = h, h
            f_pp = fn(theta + step_i + step_j)
            f_pm = fn(theta + step_i - step_j)
            f_mp = fn(theta - step_i + step_j)
            f_mm = fn(theta - step_i - step_j)
            hess[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * h * h)
    return hess


@dataclass
class MLEstimationResult:
    theta: np.ndarray
    stderr: np.ndarray
    vcv: np.ndarray
    log_l: np.ndarray
    sum_log_l: float
    df: int
    n_obs: int
    n_obs_valid: int
    cov_type: str
    converged: bool


def ml_estimation(
    logpdf_fn: Callable[[np.ndarray], np.ndarray],
    sv: np.ndarray,
    restriction: tuple[np.ndarray, np.ndarray] | None = None,
    weights: np.ndarray | float = 1.0,
    jacobian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    hessian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    cov: str = "hessian",
    config: EstimationConfig | None = None,
) -> MLEstimationResult:
    """Estimate parameters by maximizing the weighted log likelihood.

    ``theta = RR @ gamma + r``; ``logpdf_fn`` returns one log density per
    observation. Rows that are NaN at the initial parameters remain excluded
    throughout the fit. Zero-weight rows are also excluded. The initial fit
    must have at least one finite, positively weighted observation. Later
    parameter trials with nonfinite retained densities are rejected, rather
    than silently shrinking the sample. A returned invalid optimum cannot
    have ``converged=True`` or usable covariance estimates.

    ``cov="hessian"`` uses the numerical or supplied total log-likelihood
    Hessian; ``"opg"`` uses the outer product of scores; ``"hc"`` uses
    their sandwich combination. ``sum_log_l`` is the weighted objective.

    Original: ects/{ml_estimation,ml_constrained_estimation}.m
    """
    if config is None:
        config = EstimationConfig()
    if cov not in {"hessian", "opg", "hc"}:
        raise ValueError("ml_estimation: cov must be 'hessian', 'opg', or 'hc'")

    sv = np.asarray(sv, dtype=float).flatten()
    rr, r = _default_restriction(sv.size) if restriction is None else restriction
    rr = np.asarray(rr, dtype=float)
    r = np.asarray(r, dtype=float).flatten()
    n_free = rr.shape[1]
    logl0 = np.atleast_1d(np.asarray(logpdf_fn(rr @ sv + r), dtype=float))
    if logl0.ndim != 1:
        raise ValueError("ml_estimation: logpdf_fn must return one value per observation")
    n_obs = logl0.size
    w = np.broadcast_to(np.asarray(weights, dtype=float), (n_obs,))
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("ml_estimation: weights must be finite and nonnegative")
    observed = ~np.isnan(logl0) & (w > 0)
    if not observed.any() or not np.isfinite(logl0[observed]).all():
        raise ValueError("ml_estimation: initial likelihood needs finite observed values")

    def _logpdf(theta: np.ndarray) -> np.ndarray:
        ll = np.atleast_1d(np.asarray(logpdf_fn(theta), dtype=float))
        if ll.shape != logl0.shape:
            raise ValueError("ml_estimation: observation count changed during optimization")
        return ll

    def _neg_sum_logl_full(theta: np.ndarray) -> float:
        ll = _logpdf(theta)[observed]
        if not np.isfinite(ll).all():
            return np.inf
        return float(-np.dot(w[observed], ll))

    def _neg_sum_logl(gamma: np.ndarray) -> float:
        return _neg_sum_logl_full(rr @ gamma + r)

    def jac_for_opt(gamma: np.ndarray) -> np.ndarray:
        theta = rr @ gamma + r
        base = _neg_sum_logl_full(theta)
        if not np.isfinite(base):
            return np.full(n_free, np.nan)
        if jacobian_fn is not None:
            j = np.atleast_2d(jacobian_fn(theta))[observed] @ rr
            return -np.sum(w[observed, None] * j, axis=0)
        # Avoid numerical differentiation of infinite rejected objectives.
        # Use a one-sided difference if just one neighboring point is valid.
        gradient = np.full(n_free, np.nan)
        for j in range(n_free):
            step = np.zeros(n_free)
            step[j] = np.cbrt(np.finfo(float).eps) * max(1.0, abs(gamma[j]))
            plus = _neg_sum_logl(gamma + step)
            minus = _neg_sum_logl(gamma - step)
            if np.isfinite(plus) and np.isfinite(minus):
                gradient[j] = (plus - minus) / (2 * step[j])
            elif np.isfinite(plus):
                gradient[j] = (plus - base) / step[j]
            elif np.isfinite(minus):
                gradient[j] = (base - minus) / step[j]
        return gradient

    result = minimize(
        _neg_sum_logl, sv, method="BFGS", jac=jac_for_opt, options={"maxiter": config.max_iters}
    )
    theta = rr @ result.x + r
    logl = _logpdf(theta)
    valid = observed & np.isfinite(logl)
    n_valid = int(valid.sum())
    valid_fit = bool(np.isfinite(_neg_sum_logl_full(theta)))
    sum_logl = -_neg_sum_logl_full(theta)
    vcv_free = np.full((n_free, n_free), np.nan)

    if valid_fit:
        if cov in ("opg", "hc"):
            g = (
                np.asarray(jacobian_fn(theta))
                if jacobian_fn is not None
                else _numerical_jacobian(_logpdf, theta)
            )
            g_valid = (w[observed, None] * g[observed]) @ rr
            gg_valid = g_valid.T @ g_valid
        if cov == "opg":
            try:
                vcv_free = np.linalg.inv(gg_valid)
            except np.linalg.LinAlgError:
                pass
        else:
            h = (
                hessian_fn(theta)
                if hessian_fn is not None
                else -_numerical_hessian(_neg_sum_logl_full, theta)
            )
            h_valid = rr.T @ h @ rr
            try:
                inv_h_valid = np.linalg.inv(h_valid)
            except np.linalg.LinAlgError:
                inv_h_valid = np.full((n_free, n_free), np.nan)
            vcv_free = inv_h_valid @ gg_valid @ inv_h_valid if cov == "hc" else -inv_h_valid

    vcv = rr @ vcv_free @ rr.T
    stderr = np.sqrt(np.diag(vcv))
    residuals_full = np.full(n_obs, np.nan)
    residuals_full[observed] = logl[observed]
    return MLEstimationResult(
        theta=theta,
        stderr=stderr,
        vcv=vcv,
        log_l=residuals_full,
        sum_log_l=sum_logl,
        df=n_valid - n_free,
        n_obs=n_obs,
        n_obs_valid=n_valid,
        cov_type=cov,
        converged=bool(result.success and valid_fit),
    )


@dataclass
class WaldTestResult:
    chi2_stat: float
    chi2_pvalue: float
    f_stat: float
    f_pvalue: float


def wald_test(
    constraint_fn: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    vcv: np.ndarray,
    n_obs: int,
) -> WaldTestResult:
    """Wald test of the (possibly nonlinear) hypothesis constraint_fn(theta) == 0.

    Original: ects/wald_test.m
    """
    theta = np.asarray(theta, dtype=float).flatten()
    vcv = np.asarray(vcv, dtype=float)
    c0 = np.atleast_1d(constraint_fn(theta))
    g = c0.shape[0]

    jac = _numerical_jacobian(constraint_fn, theta)

    chi2_stat = float(c0 @ np.linalg.inv(jac @ vcv @ jac.T) @ c0)
    chi2_pvalue = float(chi2.sf(chi2_stat, g))

    f_stat = chi2_stat / g
    f_pvalue = float(f.sf(f_stat, g, n_obs))

    return WaldTestResult(
        chi2_stat=chi2_stat, chi2_pvalue=chi2_pvalue, f_stat=f_stat, f_pvalue=f_pvalue
    )

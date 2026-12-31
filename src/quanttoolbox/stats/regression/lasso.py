"""Lasso fitting and explicit coordinate-descent and ADMM algorithms.

Use ``lasso_fit`` and ``elastic_net_fit`` for routine penalized regression.
Mixed/L1 penalties use scikit-learn; zero penalty uses least squares and
the pure-ridge endpoint uses the shared SVD solver. Install ``quanttoolbox[sklearn]``
for the library-backed fit or path. The named ``lasso_ccd``, ``lasso_admm``,
and ``elastic_net_ccd`` functions expose their algorithms and iteration
histories for teaching.

Penalized lasso minimizes half the residual sum of squares plus
``lambda_ * ||beta||_1``. Scikit-learn uses ``alpha = lambda_ / n_samples``
for the same objective, with matching intercept and preprocessing choices.
The separate budget form imposes ``||beta||_1 <= tau``;
``lasso_tau_constrained`` searches for a penalty that matches this budget.

``elastic_net_ccd`` adds ``0.5 * lambda * (1-alpha) * ||beta||_2**2`` and
``lambda * alpha * ||beta||_1`` to half the residual sum of squares.
``lasso_regularization_path`` preserves the supplied grid order and returns
coefficient and complexity summaries. Its default backend is ``ccd``;
select ``backend="sklearn"`` for library fitting. ADMM settings use
``ADMMConfig``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from quanttoolbox.config import ADMMConfig


@dataclass
class LassoFitResult:
    """A converged fit in the toolbox's unnormalised objective convention.

    ``dual_gap`` has the same units as ``objective`` (half-SSE plus lambda
    times the L1 norm), rather than scikit-learn's per-observation units.
    At zero penalty the minimum-norm least-squares fit has ``n_iters=0``.
    """

    beta: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    objective: float
    n_iters: int
    dual_gap: float


@dataclass
class ElasticNetFitResult:
    """Elastic-net fit and diagnostics in half-SSE objective units.

    ``dual_gap`` includes the L1 and L2 penalties and is rescaled from
    scikit-learn's per-observation units. Direct least-squares/ridge endpoint
    solves report ``n_iters=0`` and ``dual_gap=0``.
    """

    beta: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    objective: float
    n_iters: int
    dual_gap: float


def _lasso_inputs(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("x must be a nonempty two-dimensional design matrix")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("y must contain one response per row of x")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x and y must contain only finite values")
    return y, x


def _fit_controls(tol: float, max_iter: int) -> None:
    if np.ndim(tol) != 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a finite positive scalar")
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, np.integer))
        or max_iter <= 0
    ):
        raise ValueError("max_iter must be a positive integer")


def lasso_fit(
    y: np.ndarray,
    x: np.ndarray,
    lambda_: float,
    *,
    tol: float = 1e-8,
    max_iter: int = 10000,
) -> LassoFitResult:
    """Fit ``0.5 * ||y - X @ beta||² + lambda_ * ||beta||₁``.

    Positive penalties use ``sklearn.linear_model.Lasso`` with
    ``alpha=lambda_/n``, ``fit_intercept=False`` and cyclic selection.
    No intercept is added and columns are not standardized. Center and scale
    the training data explicitly when that is the intended model. Zero
    penalty uses NumPy's minimum-norm least-squares solution, including for
    rank-deficient designs, without requiring scikit-learn.

    ``tol`` and ``max_iter`` are scikit-learn's convergence controls. An
    unconverged or nonfinite fit raises ``RuntimeError``; it is never returned
    as a successful estimate. For coordinate iterates or ADMM diagnostics,
    use the explicitly named teaching functions instead.
    """
    y, x = _lasso_inputs(y, x)
    if np.ndim(lambda_) != 0 or not np.isfinite(lambda_) or lambda_ < 0:
        raise ValueError("lambda_ must be a finite nonnegative scalar")
    _fit_controls(tol, max_iter)
    if lambda_ == 0:
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        n_iters, dual_gap = 0, 0.0
    else:
        try:
            from sklearn.exceptions import ConvergenceWarning
            from sklearn.linear_model import Lasso
        except ImportError as exc:
            raise ImportError(
                "lasso_fit requires scikit-learn; install quanttoolbox[sklearn]"
            ) from exc
        model = Lasso(
            alpha=float(lambda_) / len(y),
            fit_intercept=False,
            tol=float(tol),
            max_iter=int(max_iter),
            selection="cyclic",
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(x, y)
        except ConvergenceWarning as exc:
            raise RuntimeError(
                "Lasso did not converge; increase max_iter or rescale the design"
            ) from exc
        beta = np.asarray(model.coef_, dtype=float).copy()
        n_iters = int(model.n_iter_)
        dual_gap = float(model.dual_gap_) * len(y)
    fitted = x @ beta
    residuals = y - fitted
    objective = float(0.5 * (residuals @ residuals) + lambda_ * np.sum(np.abs(beta)))
    if not np.all(np.isfinite(beta)) or not np.isfinite(objective) or not np.isfinite(dual_gap):
        raise RuntimeError("Lasso returned a nonfinite fit")
    return LassoFitResult(beta, fitted, residuals, objective, n_iters, dual_gap)


def elastic_net_fit(
    y: np.ndarray,
    x: np.ndarray,
    lambda_: float,
    alpha: float,
    *,
    tol: float = 1e-8,
    max_iter: int = 10000,
) -> ElasticNetFitResult:
    """Fit half-SSE plus elastic-net penalties, without implicit preprocessing.

    The objective is ``0.5 * ||y - X @ beta||² + lambda_ * alpha * ||beta||₁
    + 0.5 * lambda_ * (1-alpha) * ||beta||²``. The mixing fraction ``alpha``
    lies in [0, 1]; it is scikit-learn's ``l1_ratio``, not its overall penalty.
    Mixed fits use ``sklearn.linear_model.ElasticNet(alpha=lambda_/n,
    l1_ratio=alpha, fit_intercept=False)``. No intercept is added and columns
    are not centered or standardized.

    Zero penalty uses minimum-norm least squares. At ``alpha=0``, the shared
    ridge SVD solver handles the pure L2 objective without an iterative
    coordinate-descent fit. Neither endpoint requires scikit-learn.
    ``alpha=1`` uses ``lasso_fit``. An unconverged or nonfinite fit raises
    ``RuntimeError``. Use ``elastic_net_ccd`` for teaching iteration histories.
    """
    y, x = _lasso_inputs(y, x)
    if np.ndim(lambda_) != 0 or not np.isfinite(lambda_) or lambda_ < 0:
        raise ValueError("lambda_ must be a finite nonnegative scalar")
    if np.ndim(alpha) != 0 or not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be a finite mixing fraction between 0 and 1")
    _fit_controls(tol, max_iter)
    if lambda_ == 0:
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        n_iters, dual_gap = 0, 0.0
    elif alpha == 0:
        from quanttoolbox.stats.regression.ridge import ridge

        beta = ridge(y, x, lambda_)[0]
        n_iters, dual_gap = 0, 0.0
    elif alpha == 1:
        result = lasso_fit(y, x, lambda_, tol=tol, max_iter=max_iter)
        beta, n_iters, dual_gap = result.beta, result.n_iters, result.dual_gap
    else:
        try:
            from sklearn.exceptions import ConvergenceWarning
            from sklearn.linear_model import ElasticNet
        except ImportError as exc:
            raise ImportError(
                "elastic_net_fit requires scikit-learn; install quanttoolbox[sklearn]"
            ) from exc
        model = ElasticNet(
            alpha=float(lambda_) / len(y),
            l1_ratio=float(alpha),
            fit_intercept=False,
            tol=float(tol),
            max_iter=int(max_iter),
            selection="cyclic",
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(x, y)
        except ConvergenceWarning as exc:
            raise RuntimeError(
                "Elastic net did not converge; increase max_iter or rescale the design"
            ) from exc
        beta = np.asarray(model.coef_, dtype=float).copy()
        n_iters = int(model.n_iter_)
        dual_gap = float(model.dual_gap_) * len(y)
    fitted = x @ beta
    residuals = y - fitted
    objective = float(
        0.5 * (residuals @ residuals)
        + lambda_ * alpha * np.sum(np.abs(beta))
        + 0.5 * lambda_ * (1 - alpha) * (beta @ beta)
    )
    if not np.all(np.isfinite(beta)) or not np.isfinite(objective) or not np.isfinite(dual_gap):
        raise RuntimeError("Elastic net returned a nonfinite fit")
    return ElasticNetFitResult(beta, fitted, residuals, objective, n_iters, dual_gap)


def soft_threshold(v: np.ndarray, threshold: float) -> np.ndarray:
    """Elementwise soft-thresholding operator: sign(v) * max(|v| - threshold, 0)."""
    return np.sign(v) * np.maximum(np.abs(v) - threshold, 0.0)


def _initial_beta(y: np.ndarray, x: np.ndarray, beta_init: np.ndarray | None) -> np.ndarray:
    if beta_init is not None and np.size(beta_init) == x.shape[1]:
        return np.asarray(beta_init, dtype=float).flatten()
    return np.linalg.lstsq(x, y, rcond=None)[0]


def _coordinate_descent(y, x, l1_penalty, l2_penalty, beta_init, n_iters):
    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)
    beta = _initial_beta(y, x, beta_init)
    denominator = np.sum(x**2, axis=0) + l2_penalty
    beta_path = np.empty((n_iters, x.shape[1]))
    for it in range(n_iters):
        beta_path[it] = beta
        residual = y - x @ beta
        for j, column in enumerate(x.T):
            if denominator[j] == 0:
                # A zero column cannot change any fitted value.
                beta[j] = 0.0
                continue
            residual += column * beta[j]
            score = column @ residual
            beta[j] = np.sign(score) * max(abs(score) - l1_penalty, 0.0) / denominator[j]
            residual -= column * beta[j]
    return beta, beta_path


def lasso_ccd(
    y: np.ndarray,
    x: np.ndarray,
    lambda_: float,
    beta_init: np.ndarray | None = None,
    n_iters: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Lasso via cyclical coordinate descent (penalized form).

    Minimizes ``0.5 * ||y - X @ beta||_2**2 + lambda_ * ||beta||_1``.
    No intercept is added and columns are not standardized automatically.
    Iterations start from minimum-norm least squares unless beta_init is
    provided. With duplicate columns the fitted values can be unique even
    when the coefficients are not.
    """
    return _coordinate_descent(y, x, lambda_, 0.0, beta_init, n_iters)


@dataclass
class LassoPathResult:
    lambda_grid: np.ndarray
    beta: np.ndarray
    l1_norm: np.ndarray
    df: np.ndarray
    complexity: np.ndarray


def lasso_regularization_path(
    y: np.ndarray,
    x: np.ndarray,
    lambda_grid: np.ndarray,
    n_iters: int = 1000,
    *,
    backend: str = "ccd",
    tol: float = 1e-8,
) -> LassoPathResult:
    """Fit a lasso path, preserving the supplied penalty order and duplicates.

    ``backend="ccd"`` uses the teaching algorithm and fixed iteration count.
    The sklearn backend fits distinct positive penalties from largest to
    smallest in one ``sklearn.linear_model.lasso_path`` call, reusing the
    preceding solution. Results are restored to the supplied order, including
    duplicates; zero penalties use minimum-norm least squares. It raises if
    any fit fails to converge and needs ``quanttoolbox[sklearn]`` for positive
    penalties. Neither backend adds an intercept or rescales data. On a
    non-unique Lasso problem, warm starts may choose different coefficients
    with the same predictions and objective as independent fits.

    At each lambda, records the fitted coefficients, their L1 norm, the
    number of nonzero coefficients (degrees of freedom), and the resulting
    model complexity (``1 / df``).

    Parameters
    ----------
    y : response vector, shape (n,).
    x : design matrix, shape (n, p).
    lambda_grid : penalty values to solve at, shape (n_lambda,).
    n_iters : coordinate-descent iterations passed through to
        ``lasso_ccd`` at each lambda, or maximum iterations for sklearn.
    backend : ``"ccd"`` (compatibility default) or ``"sklearn"``.
    tol : convergence tolerance for the sklearn backend only.

    Returns
    -------
    LassoPathResult with, for each lambda in ``lambda_grid``:

        - ``beta``: coefficient matrix, shape (n_lambda, p).
        - ``l1_norm``: ``sum(abs(beta))`` per row.
        - ``df``: count of coefficients with ``abs(beta) >= 1e-6`` per row.
        - ``complexity``: ``1 / df`` per row (``+inf`` where every
          coefficient has been shrunk to zero -- expected at heavy enough
          penalization, not an error).
    """
    if backend not in {"ccd", "sklearn"}:
        raise ValueError("backend must be 'ccd' or 'sklearn'")
    y, x = _lasso_inputs(y, x)
    lambda_grid = np.atleast_1d(np.asarray(lambda_grid, dtype=float))
    if lambda_grid.ndim != 1 or not np.all(np.isfinite(lambda_grid)) or np.any(lambda_grid < 0):
        raise ValueError(
            "lambda_grid must be a one-dimensional array of finite nonnegative penalties"
        )
    n_lambda = len(lambda_grid)
    p = x.shape[1]

    beta = np.zeros((n_lambda, p))
    if backend == "sklearn":
        _fit_controls(tol, n_iters)
        penalties, inverse = np.unique(lambda_grid, return_inverse=True)
        unique_beta = np.zeros((len(penalties), p))
        zero = penalties == 0
        if zero.any():
            unique_beta[zero] = np.linalg.lstsq(x, y, rcond=None)[0]
        positive = penalties > 0
        if positive.any():
            try:
                from sklearn.exceptions import ConvergenceWarning
                from sklearn.linear_model import lasso_path
            except ImportError as exc:
                raise ImportError(
                    "lasso_regularization_path requires scikit-learn; install quanttoolbox[sklearn]"
                ) from exc
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    _, coefficients, dual_gaps = lasso_path(
                        x,
                        y,
                        alphas=penalties[positive][::-1] / len(y),
                        precompute=False,
                        max_iter=int(n_iters),
                        tol=float(tol),
                        selection="cyclic",
                    )
            except ConvergenceWarning as exc:
                raise RuntimeError(
                    "Lasso path did not converge; increase n_iters or rescale the design"
                ) from exc
            if not np.all(np.isfinite(coefficients)) or not np.all(np.isfinite(dual_gaps)):
                raise RuntimeError("Lasso path returned a nonfinite fit")
            unique_beta[positive] = coefficients[:, ::-1].T
        beta = unique_beta[inverse]
    else:
        for i, lam in enumerate(lambda_grid):
            b, _ = lasso_ccd(y, x, lam, n_iters=n_iters)
            beta[i, :] = b

    l1_norm = np.sum(np.abs(beta), axis=1)
    df = np.sum(np.abs(beta) >= 1e-6, axis=1)
    # At heavy enough shrinkage all coefficients are zeroed (df=0); complexity=1/df is
    # then +inf at that boundary case, which is expected, not an error.
    with np.errstate(divide="ignore"):
        complexity = 1.0 / df

    return LassoPathResult(
        lambda_grid=lambda_grid, beta=beta, l1_norm=l1_norm, df=df, complexity=complexity
    )


def lasso_admm(
    y: np.ndarray,
    x: np.ndarray,
    lambda_: float,
    beta_init: np.ndarray | None = None,
    config: ADMMConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Lasso via ADMM (penalized form) with a fixed step-size (varphi).

    This implementation uses a fixed ``varphi``. Adaptive residual-balancing
    updates are not supported.

    Returns
    -------
    beta : final coefficient estimate.
    beta_path : (n_iters_run, n_vars) iterate history.
    converged : whether the convergence tolerance was reached.
    n_iters_run : number of iterations actually performed.
    """
    if config is None:
        config = ADMMConfig()

    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)
    n, p = x.shape

    xx = x.T @ x
    xy = x.T @ y
    identity = np.eye(p)

    beta = _initial_beta(y, x, beta_init)
    varphi = config.varphi
    if not np.isfinite(varphi) or varphi <= 0:
        raise ValueError("ADMM varphi must be finite and positive")
    # The fixed step makes the same system positive definite at every iteration.
    factor = cho_factor(xx + varphi * identity)
    beta_prev = beta.copy()
    beta_bar = beta.copy()
    beta_bar_prev = beta_bar.copy()
    u = np.zeros(p)

    beta_path = np.full((config.max_iters, p), np.nan)
    converged = False
    n_iters_run = config.max_iters

    for it in range(config.max_iters):
        beta_path[it] = beta

        v = beta_bar - u
        beta = cho_solve(factor, xy + varphi * v)

        v = beta + u
        beta_bar = soft_threshold(v, lambda_ / varphi)

        r = beta - beta_bar
        u = u + r

        cvg1 = np.sum((beta - beta_prev) ** 2)
        cvg2 = np.sum(r**2)
        cvg3 = np.sum((beta_bar - beta_bar_prev) ** 2)
        cvg = max(cvg1, cvg2, cvg3)
        if cvg <= config.tol:
            converged = True
            n_iters_run = it + 1
            break

        beta_prev = beta.copy()
        beta_bar_prev = beta_bar.copy()

    return beta, beta_path[:n_iters_run], converged, n_iters_run


def lasso_tau_constrained(
    y: np.ndarray,
    x: np.ndarray,
    tau: float,
    lambda_search: np.ndarray | None = None,
    n_iters: int = 200,
) -> tuple[np.ndarray, float, int]:
    """Lasso in budget-constrained form: minimize ||y - X*beta||^2 subject to
    ||beta||_1 <= tau, found via bisection on the penalized-form lambda.

    Reproduces the tau-based interface of stats/regLasso.m and
    stats/selectLasso.m without needing a QP solver.

    Returns
    -------
    beta : coefficients whose L1 norm is closest to tau.
    lambda_matched : the lambda value that achieved it.
    df : number of non-zero coefficients.
    """
    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)

    beta_ols = np.linalg.lstsq(x, y, rcond=None)[0]
    if np.sum(np.abs(beta_ols)) <= tau:
        # unconstrained OLS already satisfies the budget
        df = int(np.sum(np.abs(beta_ols) >= 1e-10))
        return beta_ols, 0.0, df

    lo, hi = 0.0, np.max(np.abs(x.T @ y)) * 2  # hi large enough to drive beta to 0
    beta = beta_ols
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        beta, _ = lasso_ccd(y, x, mid, beta_init=beta.copy(), n_iters=50)
        l1_norm = np.sum(np.abs(beta))
        if l1_norm > tau:
            lo = mid
        else:
            hi = mid
        if abs(l1_norm - tau) < 1e-6:
            break

    df = int(np.sum(np.abs(beta) >= 1e-10))
    return beta, mid, df


def elastic_net_ccd(
    y: np.ndarray,
    x: np.ndarray,
    lambda_: float,
    alpha: float,
    beta_init: np.ndarray | None = None,
    n_iters: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Elastic net via cyclical coordinate descent.

    Minimizes ``0.5 * ||y - X*beta||² + 0.5 * lambda_ * (1-alpha) * ||beta||²
    + lambda_ * alpha * ||beta||₁``. No intercept or automatic scaling is added.
    """
    return _coordinate_descent(y, x, lambda_ * alpha, lambda_ * (1 - alpha), beta_init, n_iters)

"""General lasso fitting and explicit coordinate-descent / ADMM algorithms.

Use ``lasso_fit`` for routine penalized regression; it delegates positive
penalties to scikit-learn and uses least squares at zero penalty. The named
``lasso_ccd``, ``lasso_admm`` and ``elastic_net_ccd`` functions retain their
explicit algorithms and iterate histories for teaching. Install
``quanttoolbox[sklearn]`` to use the library-backed fit or path.

Ported from QuantToolBox/stats/{regLassoCCD,regLassoADMM,regLassoADMM2,
regLasso,regElasticNet,selectLasso,regLasso2}.m

Translation notes:

- The original MATLAB toolbox has *two* Lasso parameterizations that are
  easy to conflate:
    1. **Penalized form** (``regLassoCCD.m``, ``regLassoADMM.m``):
       minimize 0.5 * ||y - X*beta||^2 + lambda * ||beta||_1. This is what
       coordinate descent and ADMM solve directly, and what
       ``scikit-learn``'s own ``Lasso`` (also coordinate-descent-based)
       solves too, with ``alpha = lambda / n_samples`` and matching
       intercept/preprocessing choices in scikit-learn.
    2. **Constrained/budget form** (``regLasso.m``, ``selectLasso.m``,
       via ``quadprog``): minimize ||y - X*beta||^2 subject to
       ||beta||_1 <= tau.
  These are Lagrangian duals of each other but need different solvers.
  The named teaching functions port coordinate descent and ADMM using
  NumPy and need no scikit-learn dependency. ``lasso_tau_constrained``
  recovers the budget-form behavior of
  ``regLasso.m``/``selectLasso.m`` by bisecting on lambda until the
  resulting L1 norm matches the target tau, rather than porting the
  original's ``quadprog``-based QP formulation.
- ``regElasticNet.m``'s alpha/lambda parameterization
  (``0.5*lambda*(1-alpha)*L2_squared + lambda*alpha*L1`` alongside half-SSE) is preserved in
  ``elastic_net_ccd`` for call-site compatibility, rather than switching
  to scikit-learn's ``l1_ratio`` naming.
- MATLAB's ``global ADMM_*`` settings blocks are replaced by the
  ``quanttoolbox.config.ADMMConfig`` dataclass.
- ``regLasso2.m`` builds a regularization path by looping its solver over a
  vector of lambdas, returning ``[beta, tau, df, complexity]``. It uses
  ``quadprog`` on a doubled positive/negative-part formulation of beta
  (like ``regLasso.m``/``selectLasso.m``); this is ported as
  ``lasso_regularization_path``. Its compatibility default loops
  ``lasso_ccd``; the explicit ``backend="sklearn"`` option uses the
  library-backed fit while preserving grid order and path diagnostics.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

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
    if np.ndim(tol) != 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a finite positive scalar")
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, np.integer))
        or max_iter <= 0
    ):
        raise ValueError("max_iter must be a positive integer")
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


def soft_threshold(v: np.ndarray, threshold: float) -> np.ndarray:
    """Elementwise soft-thresholding operator: sign(v) * max(|v| - threshold, 0).

    Original: optim/soft_thresholding.m (used by regLassoADMM.m)
    """
    return np.sign(v) * np.maximum(np.abs(v) - threshold, 0.0)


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

    Original: stats/regLassoCCD.m
    """
    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)
    n, p = x.shape

    beta = (
        np.linalg.inv(x.T @ x) @ (x.T @ y)
        if beta_init is None or np.asarray(beta_init).shape[0] != p
        else np.asarray(beta_init, dtype=float).copy()
    )

    beta_path = np.zeros((p, n_iters))
    for it in range(n_iters):
        beta_path[:, it] = beta
        for j in range(p):
            x_j = x[:, j]
            x_minus_j = x.copy()
            x_minus_j[:, j] = 0.0
            v = x_j @ (y - x_minus_j @ beta)
            denom = x_j @ x_j
            if lambda_ > 0:
                beta[j] = np.sign(v) * max(abs(v) - lambda_, 0.0) / denom
            else:
                beta[j] = v / denom

    return beta, beta_path.T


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

    ``backend="ccd"`` retains the original teaching algorithm and fixed
    iteration count. Choose ``backend="sklearn"`` for general use: each
    point calls ``lasso_fit`` with ``max_iter=n_iters`` and ``tol=tol``.
    This backend raises on nonconvergence and needs ``quanttoolbox[sklearn]``
    for positive penalties. Neither backend adds an intercept or rescales data.

    At each lambda, records the fitted coefficients, their L1 norm, the
    number of nonzero coefficients (degrees of freedom), and the resulting
    model complexity (``1 / df``).

    Original: stats/regLasso2.m, whose QP formulation produces the same
    ``[beta, tau, df, complexity]`` summaries. The grid-loop interface was
    promoted from HSF-Notebooks chapter 15b (``reg_lasso2``); that dedicated
    teaching notebook continues to request the explicit CCD backend.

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
    for i, lam in enumerate(lambda_grid):
        if backend == "sklearn":
            b = lasso_fit(y, x, lam, tol=tol, max_iter=n_iters).beta
        else:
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

    Note: the original MATLAB also supported an adaptive-varphi mode
    (``ADMM_varphi_mtd == 2``, residual-balancing per Boyd et al. 2011);
    that branch is not ported here -- only the fixed-varphi path, which
    is what the default config uses anyway. Add adaptive step-size
    updates here if convergence speed on your problem needs it.

    Original: stats/regLassoADMM.m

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

    beta = (
        np.linalg.inv(xx) @ xy
        if beta_init is None or np.asarray(beta_init).shape[0] != p
        else np.asarray(beta_init, dtype=float).copy()
    )

    varphi = config.varphi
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
        beta = np.linalg.inv(xx + varphi * identity) @ (xy + varphi * v)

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

    beta_ols = np.linalg.inv(x.T @ x) @ (x.T @ y)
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

    Original: stats/regElasticNet.m (ported as CCD rather than the
    original's quadprog QP formulation -- see module docstring.)
    """
    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)
    n, p = x.shape

    beta = (
        np.linalg.inv(x.T @ x) @ (x.T @ y)
        if beta_init is None or np.asarray(beta_init).shape[0] != p
        else np.asarray(beta_init, dtype=float).copy()
    )

    l1_penalty = lambda_ * alpha
    l2_penalty = lambda_ * (1 - alpha)

    beta_path = np.zeros((p, n_iters))
    for it in range(n_iters):
        beta_path[:, it] = beta
        for j in range(p):
            x_j = x[:, j]
            x_minus_j = x.copy()
            x_minus_j[:, j] = 0.0
            v = x_j @ (y - x_minus_j @ beta)
            denom = x_j @ x_j + l2_penalty
            beta[j] = np.sign(v) * max(abs(v) - l1_penalty, 0.0) / denom

    return beta, beta_path.T

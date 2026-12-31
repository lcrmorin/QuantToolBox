"""Support vector machines for classification and regression.

``svm_classification`` and ``svm_regression`` delegate ordinary linear
hinge/epsilon-insensitive fitting to scikit-learn. Explicit functions retain QP formulations
for teaching, hard margins, and other losses. These use ``solve_qp`` with the
objective convention ``0.5 * x'Qx - R'x``. Numerical settings use ``SVMConfig``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from quanttoolbox.config import SVMConfig
from quanttoolbox.optim.quadprog import solve_qp


@dataclass
class SVMClassificationResult:
    """Linear classifier coefficients, hinge slacks and optional dual data.

    ``margin`` is the legacy squared geometric half-margin, ``1/||beta||²``.
    For ``svm_classification``, ``alpha`` has one entry per training row and
    ``support_vectors`` includes all positive dual coefficients, including
    coefficients at the box bound. The legacy dual teaching function instead
    returns the free support observations used to estimate its intercept.
    """

    beta0: float
    beta: np.ndarray
    xi: np.ndarray
    margin: float
    alpha: np.ndarray | None = None  # library classifier and dual teaching formulation
    support_vectors: np.ndarray | None = None  # training-row indices, 0-indexed


def svm_classification(
    y: np.ndarray,
    x: np.ndarray,
    c: float = 1.0,
    *,
    tol: float = 1e-8,
    max_iter: int = 100000,
) -> SVMClassificationResult:
    """Fit a linear soft-margin classifier using scikit-learn's ``SVC``.

    Minimizes ``0.5 * ||beta||² + c * sum(max(0, 1-y*score))`` with a free
    intercept and ``score = beta0 + X @ beta``. The response must contain
    both labels -1 and +1. Features are not standardized automatically.
    ``c`` is the summed-loss penalty, not a per-observation average penalty.

    Install ``quanttoolbox[sklearn]`` to use this API. Iteration exhaustion or
    a nonfinite fit raises ``RuntimeError``. Hard margins, squared hinge loss
    and least-squares SVM remain in the explicitly named teaching functions;
    they are not silently approximated by changing ``c`` here.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("x must be a nonempty two-dimensional design matrix")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("y must contain one label per row of x")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x and y must contain only finite values")
    if not np.array_equal(np.unique(y), [-1.0, 1.0]):
        raise ValueError("y must contain both labels -1 and +1, and no other labels")
    if np.ndim(c) != 0 or not np.isfinite(c) or c <= 0:
        raise ValueError("c must be a finite positive scalar")
    if np.ndim(tol) != 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a finite positive scalar")
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, np.integer))
        or max_iter <= 0
    ):
        raise ValueError("max_iter must be a positive integer")
    try:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.svm import SVC
    except ImportError as exc:
        raise ImportError(
            "svm_classification requires scikit-learn; install quanttoolbox[sklearn]"
        ) from exc
    model = SVC(kernel="linear", C=float(c), tol=float(tol), max_iter=int(max_iter))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x, y)
    except ConvergenceWarning as exc:
        raise RuntimeError("SVM did not converge; increase max_iter or rescale the design") from exc
    if model.fit_status_ != 0:
        raise RuntimeError("SVM did not converge; increase max_iter or rescale the design")
    beta = np.asarray(model.coef_[0], dtype=float).copy()
    beta0 = float(model.intercept_[0])
    support_vectors = np.asarray(model.support_, dtype=int).copy()
    alpha = np.zeros(len(y))
    alpha[support_vectors] = np.abs(model.dual_coef_[0])
    xi = np.maximum(0.0, 1.0 - y * (beta0 + x @ beta))
    if (
        not np.all(np.isfinite(beta))
        or not np.isfinite(beta0)
        or not np.all(np.isfinite(xi))
        or not np.all(np.isfinite(alpha))
    ):
        raise RuntimeError("SVM returned a nonfinite fit")
    squared_norm = float(beta @ beta)
    margin = 1.0 / squared_norm if squared_norm > 0 else np.inf
    return SVMClassificationResult(beta0, beta, xi, margin, alpha, support_vectors)


def svm_classification_dual(
    y: np.ndarray,
    x: np.ndarray,
    c: float | None = None,
    loss: str = "hinge",
    random_start: bool = False,
    config: SVMConfig | None = None,
) -> SVMClassificationResult:
    """SVM classification, dual (kernel-ready) formulation.

    c=None (default): hard margin. loss="hinge" (default): standard
    soft-margin hinge loss (box-constrained dual, alpha in [0, c]).
    loss="squared_hinge": squared hinge loss (ridge-regularized dual,
    alpha in [0, inf)). When no box-constrained coefficient is free,
    the intercept is the midpoint of the admissible interval implied by
    the margin inequalities. The free support index array is then empty.
    """
    if config is None:
        config = SVMConfig()

    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)
    n = x.shape[0]

    ydx = y[:, None] * x
    q = ydx @ ydx.T
    r = np.ones(n)
    a_eq = y[None, :]
    b_eq = np.array([0.0])

    hard_margin = c is None or (isinstance(c, float) and np.isnan(c))

    if not np.array_equal(np.unique(y), [-1.0, 1.0]):
        raise ValueError("y must contain both labels -1 and +1, and no other labels")
    if c is not None and not hard_margin and (not np.isfinite(c) or c <= 0):
        raise ValueError("c must be a finite positive scalar")

    if hard_margin:
        lb, ub = np.zeros(n), None
    elif loss == "squared_hinge":
        assert c is not None
        q = q + np.eye(n) / (2 * c)
        lb, ub = np.zeros(n), None
    else:
        assert c is not None
        lb, ub = np.zeros(n), np.full(n, c)

    alpha = solve_qp(q, r, a_eq=a_eq, b_eq=b_eq, lb=lb, ub=ub)
    if ub is not None:
        assert c is not None
        # The QP solver's feasibility tolerance is larger than machine epsilon.
        tol = min(0.25 * c, max(config.macheps, 1e-8))
        alpha = np.where(alpha <= tol, 0.0, alpha)
        alpha = np.where(alpha >= c - tol, c, alpha)
        sv = np.flatnonzero((alpha > 0) & (alpha < c))
    else:
        alpha = np.where(alpha >= config.macheps, alpha, 0.0)
        sv = np.flatnonzero(alpha > 0)

    beta = ydx.T @ alpha
    intercepts = y - x @ beta
    if sv.size:
        if not hard_margin and loss == "squared_hinge":
            assert c is not None
            intercepts -= y * alpha / (2 * c)
        beta0 = float(np.mean(intercepts[sv]))
    elif ub is not None:
        # At alpha=0, y*score >= 1. At alpha=c the inequality reverses.
        lower = (y > 0) == (alpha == 0)
        if lower.all() or not lower.any():
            raise RuntimeError("The dual solution does not bound the SVM intercept")
        lo = intercepts[lower].max()
        hi = intercepts[~lower].min()
        if lo > hi + 1e-7:
            raise RuntimeError("The dual solution has inconsistent SVM margin bounds")
        beta0 = float((lo + hi) / 2)
    else:
        raise RuntimeError("The dual solution has no positive support coefficients")
    xi = np.maximum(0, 1 - y * (beta0 + x @ beta))
    xi = np.where(np.abs(xi) >= config.macheps, xi, 0.0)
    norm_sq = float(beta @ beta)
    margin = 1.0 / norm_sq if norm_sq > 0 else np.inf

    return SVMClassificationResult(
        beta0=beta0, beta=beta, xi=xi, margin=margin, alpha=alpha, support_vectors=sv
    )


def svm_classification_primal(
    y: np.ndarray, x: np.ndarray, c: float | None = None, loss: str = "hinge"
) -> SVMClassificationResult:
    """SVM classification, primal formulation.

    Same c/loss semantics as ``svm_classification_dual``.
    """
    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)
    n, k = x.shape

    hard_margin = c is None or (isinstance(c, float) and np.isnan(c))

    if hard_margin:
        q = np.zeros((k + 1, k + 1))
        q[1:, 1:] = np.eye(k)
        r = np.zeros(k + 1)
        c_ineq = -(y[:, None] * np.column_stack([np.ones(n), x]))
        d_ineq = -np.ones(n)
        theta = solve_qp(q, r, c_ineq=c_ineq, d_ineq=d_ineq)
        beta0, beta = theta[0], theta[1 : k + 1]
        xi = np.full(n, np.nan)

    elif loss == "squared_hinge":
        assert c is not None
        q = np.zeros((1 + k + n, 1 + k + n))
        q[1 : k + 1, 1 : k + 1] = np.eye(k)
        q[k + 1 :, k + 1 :] = 2 * c * np.eye(n)
        r = np.zeros(1 + k + n)
        c_block = y[:, None] * np.column_stack([np.ones(n), x])
        c_ineq = -np.hstack([c_block, np.eye(n)])
        d_ineq = -np.ones(n)
        lb = np.concatenate([np.full(1 + k, -np.inf), np.zeros(n)])
        theta = solve_qp(q, r, c_ineq=c_ineq, d_ineq=d_ineq, lb=lb)
        beta0, beta = theta[0], theta[1 : k + 1]
        xi = theta[k + 1 :]

    else:
        assert c is not None
        q = np.zeros((1 + k + n, 1 + k + n))
        q[1 : k + 1, 1 : k + 1] = np.eye(k)
        r = np.concatenate([np.zeros(k + 1), -c * np.ones(n)])
        c_ineq = -np.hstack([y[:, None], y[:, None] * x, np.eye(n)])
        d_ineq = -np.ones(n)
        lb = np.concatenate([np.full(k + 1, -np.inf), np.zeros(n)])
        theta = solve_qp(q, r, c_ineq=c_ineq, d_ineq=d_ineq, lb=lb)
        beta0, beta = theta[0], theta[1 : k + 1]
        xi = theta[k + 1 :]

    norm_sq = float(beta @ beta)
    margin = 1.0 / norm_sq if norm_sq > 0 else np.inf
    return SVMClassificationResult(beta0=float(beta0), beta=beta, xi=xi, margin=margin)


@dataclass
class SVMRegressionResult:
    beta0: float
    beta: np.ndarray
    xi: np.ndarray
    margin: float
    alpha: np.ndarray | None = None  # signed dual coefficients for the general fit


def svm_regression(
    y: np.ndarray,
    x: np.ndarray,
    c: float = 1.0,
    epsilon: float = 0.1,
    *,
    tol: float = 1e-8,
    max_iter: int = 100000,
) -> SVMRegressionResult:
    """Fit linear epsilon-insensitive regression with scikit-learn's SVR.

    Minimizes ``0.5 * ||beta||² + c * sum(max(abs(y-prediction)-epsilon, 0))``
    with a free intercept. Features are not standardized. ``epsilon=0`` is
    absolute-error regression with a quadratic coefficient penalty, not
    least-squares SVM. Use the named primal/dual APIs for teaching or that
    separate least-squares objective.

    ``xi`` contains total epsilon-insensitive slack per observation; ``alpha``
    contains signed dual coefficients in original row order (zero off support).
    ``margin`` retains the result convention ``1 / ||beta||²``. Nonfinite
    inputs are rejected; iteration exhaustion raises ``RuntimeError``.
    Requires the optional ``quanttoolbox[sklearn]`` installation.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("x must be a nonempty two-dimensional design matrix")
    if y.ndim != 1 or len(y) != len(x):
        raise ValueError("y must contain one response per row of x")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must contain only finite values")
    for name, value in (("c", c), ("tol", tol)):
        if np.ndim(value) != 0 or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive scalar")
    if np.ndim(epsilon) != 0 or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be a finite nonnegative scalar")
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, np.integer))
        or max_iter <= 0
    ):
        raise ValueError("max_iter must be a positive integer")
    try:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.svm import SVR
    except ImportError as exc:
        raise ImportError("svm_regression requires quanttoolbox[sklearn]") from exc
    model = SVR(
        kernel="linear", C=float(c), epsilon=float(epsilon), tol=float(tol), max_iter=int(max_iter)
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x, y)
    except ConvergenceWarning as exc:
        raise RuntimeError("SVR did not converge; increase max_iter or rescale the design") from exc
    if model.fit_status_ != 0:
        raise RuntimeError("SVR did not converge")
    beta = np.asarray(model.coef_[0], dtype=float).copy()
    beta0 = float(model.intercept_[0])
    alpha = np.zeros(len(y))
    alpha[model.support_] = model.dual_coef_[0]
    xi = np.maximum(np.abs(y - (beta0 + x @ beta)) - epsilon, 0.0)
    if not all(np.isfinite(v).all() for v in (beta, beta0, alpha, xi)):
        raise RuntimeError("SVR returned a nonfinite fit")
    norm2 = float(beta @ beta)
    return SVMRegressionResult(beta0, beta, xi, 1 / norm2 if norm2 else np.inf, alpha)


def svm_regression_dual(
    y: np.ndarray,
    x: np.ndarray,
    c: float,
    epsilon: float | None = None,
    config: SVMConfig | None = None,
) -> SVMRegressionResult:
    """SVM regression, dual (kernel-ready) formulation.

    epsilon=None (default, or a negative value): Least-Squares SVM
    (ridge-regularized). epsilon=0: epsilon-SVM with epsilon-tube width 0
    (box-constrained dual). epsilon>0: standard epsilon-insensitive SVM
    regression.
    """
    if config is None:
        config = SVMConfig()

    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)
    n = x.shape[0]

    q = x @ x.T

    if epsilon is None or epsilon < 0:
        c_eff = np.finfo(np.float32).eps if c == 0 else c
        q = q + np.eye(n) / (2 * c_eff)
        r = y
        a_eq = np.ones((1, n))
        b_eq = np.array([0.0])

        alpha = solve_qp(q, r, a_eq=a_eq, b_eq=b_eq)
        beta = x.T @ alpha
        beta0 = float(np.mean(y - x @ beta))
        xi = y - beta0 - x @ beta
        alpha = np.where(np.abs(alpha) >= config.macheps, alpha, 0.0)

        return SVMRegressionResult(
            beta0=beta0, beta=beta, xi=xi, margin=float(1.0 / (beta @ beta)), alpha=alpha
        )

    if epsilon == 0:
        r = y
        a_eq = np.ones((1, n))
        b_eq = np.array([0.0])
        lb, ub = np.full(n, -c), np.full(n, c)

        delta = solve_qp(q, r, a_eq=a_eq, b_eq=b_eq, lb=lb, ub=ub)
        beta = x.T @ delta

        near_c = np.abs(delta - c) <= config.macheps
        delta = np.where(near_c, c, delta)
        near_neg_c = np.abs(delta + c) <= config.macheps
        delta = np.where(near_neg_c, -c, delta)

        u = y - x @ beta
        sv_mask = (delta > -c) & (delta < c)
        beta0 = float(np.mean(u[sv_mask])) if np.any(sv_mask) else 0.0

        u = y - beta0 - x @ beta
        xi_minus = np.where(delta == -c, np.maximum(-u, 0), 0.0)
        xi_plus = np.where(delta == c, np.maximum(u, 0), 0.0)
        xi = np.column_stack([xi_minus, xi_plus])

        return SVMRegressionResult(
            beta0=beta0, beta=beta, xi=xi, margin=float(1.0 / (beta @ beta)), alpha=delta
        )

    # standard epsilon-insensitive SVM regression
    q_big = np.block([[q, -q], [-q, q]])
    # the block structure [[Q,-Q],[-Q,Q]] is PSD but rank-deficient (rank
    # <= n, not 2n), which can make general QP solvers struggle to
    # converge; a small ridge regularization on the diagonal is a standard
    # fix and doesn't change the solution in any way that matters (the
    # true optimum is unaffected to numerical precision).
    q_big = q_big + 1e-8 * np.eye(2 * n)
    r_big = np.concatenate([-(y + epsilon), y - epsilon])
    a_eq = np.concatenate([np.ones(n), -np.ones(n)])[None, :]
    b_eq = np.array([0.0])
    lb, ub = np.zeros(2 * n), np.full(2 * n, c)

    alpha_stacked = solve_qp(q_big, r_big, a_eq=a_eq, b_eq=b_eq, lb=lb, ub=ub)
    alpha_minus, alpha_plus = alpha_stacked[:n], alpha_stacked[n:]
    alpha_minus = np.where(np.abs(alpha_minus) >= config.macheps, alpha_minus, 0.0)
    alpha_plus = np.where(np.abs(alpha_plus) >= config.macheps, alpha_plus, 0.0)
    alpha_minus = np.where(np.abs(alpha_minus - c) <= config.macheps, c, alpha_minus)
    alpha_plus = np.where(np.abs(alpha_plus - c) <= config.macheps, c, alpha_plus)

    beta = x.T @ (alpha_plus - alpha_minus)
    u_minus = y + epsilon - x @ beta
    u_plus = y - epsilon - x @ beta

    sv_minus = np.where((alpha_minus > 0) & (alpha_minus < c))[0]
    sv_plus = np.where((alpha_plus > 0) & (alpha_plus < c))[0]

    if sv_minus.size == 0 and sv_plus.size > 0:
        beta0 = float(np.mean(u_plus[sv_plus]))
    elif sv_plus.size == 0 and sv_minus.size > 0:
        beta0 = float(np.mean(u_minus[sv_minus]))
    elif sv_minus.size > 0 and sv_plus.size > 0:
        beta0 = float(np.mean(np.concatenate([u_minus[sv_minus], u_plus[sv_plus]])))
    else:
        beta0 = 0.0

    u_minus = y + epsilon - beta0 - x @ beta
    u_plus = y - epsilon - beta0 - x @ beta
    xi_minus = -((alpha_minus == c).astype(float) * u_minus)
    xi_plus = (alpha_plus == c) * u_plus
    xi = np.column_stack([xi_minus, xi_plus])
    alpha = np.column_stack([alpha_minus, alpha_plus])

    return SVMRegressionResult(
        beta0=beta0, beta=beta, xi=xi, margin=float(1.0 / (beta @ beta)), alpha=alpha
    )


def svm_regression_primal(
    y: np.ndarray, x: np.ndarray, c: float, epsilon: float | None = None
) -> SVMRegressionResult:
    """SVM regression, primal formulation.

    Uses the same c/epsilon convention as ``svm_regression_dual``.
    Only epsilon < 0 (LS-SVM) and epsilon > 0 are formulated directly;
    epsilon = 0 has no separate primal branch.
    """
    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float)
    n, k = x.shape

    if epsilon is None or epsilon < 0:
        q = np.zeros((1 + k + n, 1 + k + n))
        q[1 : k + 1, 1 : k + 1] = np.eye(k)
        q[k + 1 :, k + 1 :] = 2 * c * np.eye(n)
        r = np.zeros(1 + k + n)
        a_eq = np.hstack([np.ones((n, 1)), x, np.eye(n)])
        b_eq = y

        theta = solve_qp(q, r, a_eq=a_eq, b_eq=b_eq)
        beta0, beta, xi = theta[0], theta[1 : k + 1], theta[k + 1 :]

    else:
        eps_vec = epsilon * np.ones(n)
        q = np.zeros((1 + k + 2 * n, 1 + k + 2 * n))
        q[1 : k + 1, 1 : k + 1] = np.eye(k)
        r = np.concatenate([np.zeros(1 + k), -c * np.ones(2 * n)])

        top = np.hstack([np.ones((n, 1)), x, -np.eye(n), np.zeros((n, n))])
        bottom = np.hstack([-np.ones((n, 1)), -x, np.zeros((n, n)), -np.eye(n)])
        c_ineq = np.vstack([top, bottom])
        d_ineq = np.concatenate([y + eps_vec, -y + eps_vec])
        lb = np.concatenate([np.full(1 + k, -1e10), np.zeros(2 * n)])

        theta = solve_qp(q, r, c_ineq=c_ineq, d_ineq=d_ineq, lb=lb)
        beta0, beta = theta[0], theta[1 : k + 1]
        xi = np.column_stack([theta[k + 1 : k + 1 + n], theta[k + 1 + n :]])

    margin = float(1.0 / (beta @ beta))
    return SVMRegressionResult(beta0=float(beta0), beta=beta, xi=xi, margin=margin)

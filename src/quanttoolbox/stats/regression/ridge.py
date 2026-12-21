"""Ridge regression with a fixed penalty or a target L2 budget.

A single singular-value decomposition serves every penalty in a call.
``ridge_tau_targeted`` selects the closest coefficient-norm budget on the
supplied grid; it does not solve an exact budget-constrained problem.
"""

from __future__ import annotations

import numpy as np


def _ridge_decomposition(y: np.ndarray, x: np.ndarray):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("x must be a nonempty two-dimensional design matrix")
    if y.ndim == 2 and 1 in y.shape:
        y = y.reshape(-1)
    if y.ndim != 1 or len(y) != x.shape[0]:
        raise ValueError("y must contain one response per row of x")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x and y must contain only finite values")
    u, singular_values, vt = np.linalg.svd(x, full_matrices=False)
    cutoff = np.finfo(float).eps * max(x.shape) * singular_values[0]
    keep = singular_values > cutoff
    return singular_values[keep], u[:, keep].T @ y, vt[keep]


def _nonnegative_grid(value, name: str, *, allow_empty: bool = True) -> np.ndarray:
    grid = np.atleast_1d(np.asarray(value, dtype=float))
    if (
        grid.ndim != 1
        or (not allow_empty and grid.size == 0)
        or not np.all(np.isfinite(grid))
        or np.any(grid < 0)
    ):
        raise ValueError(f"{name} must be a one-dimensional array of finite nonnegative values")
    return grid


def _ridge_path(decomposition, penalties: np.ndarray):
    singular_values, projected_y, vt = decomposition
    # hypot avoids overflowing s**2 for large but finite design values.
    denominator = np.hypot(singular_values[None, :], np.sqrt(penalties[:, None]))
    shrinkage = singular_values[None, :] / denominator
    beta = ((shrinkage / denominator) * projected_y) @ vt
    df = np.sum(shrinkage**2, axis=1)
    complexity = np.full(df.shape, np.inf)
    np.divide(1.0, df, out=complexity, where=df > 0)
    return beta, df, complexity


def ridge(
    y: np.ndarray, x: np.ndarray, lambda_: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimize ``||y - X @ beta||² + lambda_ * ||beta||²`` on a penalty grid.

    No intercept is added and columns are not standardized. Zero penalty
    gives the minimum-norm least-squares solution, including for a wide or
    rank-deficient design. Singular values below the usual least-squares
    cutoff ``eps * max(x.shape) * largest_singular_value`` are treated as zero.
    One decomposition is reused across penalties; their order is preserved.

    Returns
    -------
    beta : (n_lambda, n_vars) array, or (n_vars,) for a one-value grid.
    df : effective model degrees of freedom at each lambda; rank at zero.
    complexity : 1 / df, or +inf when the design has zero effective rank.
    """
    penalties = _nonnegative_grid(lambda_, "lambda_")
    beta, df, complexity = _ridge_path(_ridge_decomposition(y, x), penalties)
    if len(penalties) == 1:
        return beta[0], df[0], complexity[0]
    return beta, df, complexity


def ridge_tau_targeted(
    y: np.ndarray,
    x: np.ndarray,
    tau: np.ndarray | float,
    lambda_search: np.ndarray | None = None,
    relative: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Choose the grid penalty closest to each squared-coefficient budget.

    The default penalty grid is ``np.arange(0, 100, 0.01)``. All grid fits
    share one SVD; ties select the first supplied penalty. A target outside
    the achieved norm range selects the closest grid point, so the returned
    norm need not equal ``tau`` or satisfy it as an inequality.

    With ``relative=True``, budgets are divided by the squared norm of the
    minimum-norm least-squares coefficients. A zero reference norm makes
    this ratio undefined and raises ``ValueError``. Rank and preprocessing
    conventions match ``ridge``.

    Returns
    -------
    beta : (n_tau, n_vars) array, or (n_vars,) for a one-value target grid.
    lambda_out : selected penalty for each target.
    df : effective degrees of freedom at each selection.
    complexity : 1 / df, or +inf for a zero-rank design.
    """
    penalties = _nonnegative_grid(
        np.arange(0, 100, 0.01) if lambda_search is None else lambda_search,
        "lambda_search",
        allow_empty=False,
    )
    targets = _nonnegative_grid(tau, "tau")
    decomposition = _ridge_decomposition(y, x)
    all_beta, all_df, all_complexity = _ridge_path(decomposition, penalties)
    reference_norm = 1.0
    if relative:
        least_squares_beta = _ridge_path(decomposition, np.array([0.0]))[0][0]
        reference_norm = float(least_squares_beta @ least_squares_beta)
        if reference_norm == 0:
            raise ValueError("relative budgets are undefined when the least-squares norm is zero")
    achieved_norms = np.sum(all_beta**2, axis=1) / reference_norm
    indices = np.array([np.argmin(np.abs(achieved_norms - t)) for t in targets], dtype=int)
    beta, chosen_penalties = all_beta[indices], penalties[indices]
    df, complexity = all_df[indices], all_complexity[indices]
    if len(targets) == 1:
        return beta[0], chosen_penalties[0], df[0], complexity[0]
    return beta, chosen_penalties, df, complexity

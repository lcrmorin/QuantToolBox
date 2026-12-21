"""Mean-variance, minimum-variance, and most-diversified portfolios.

Mean-variance optimization uses ``optim.quadprog.solve_qp``. Its ``gamma``
parameter weights expected return relative to variance: zero gives the
minimum-variance portfolio; larger values give return more weight.
Target matching bisects on this parameter over ``[0, gamma_max]`` by default,
using the same upper limit for both boundary checks and root finding.
An explicit ``gamma_bracket`` can restrict or override the search interval.

Most-diversified portfolios use SLSQP for the nonlinear diversification
objective. See ``docs/migration_map.md`` for source mappings and
``docs/matlab_bugs_found.md`` for known source issues.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from quanttoolbox.optim.bisection import bisection
from quanttoolbox.optim.quadprog import solve_qp
from quanttoolbox.portfolio._qp import portfolio_qp


@dataclass
class PortfolioResult:
    """Portfolio weights, expected return, and volatility."""

    weights: np.ndarray
    expected_return: float
    volatility: float


@dataclass
class MVOTargetResult(PortfolioResult):
    """Target-matched portfolio with its return-weight parameter, gamma."""

    gamma: float


def mvo_portfolio(
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    gamma: float = 1.0,
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    c_ineq: np.ndarray | None = None,
    d_ineq: np.ndarray | None = None,
    lb: np.ndarray | float | None = None,
    ub: np.ndarray | float | None = None,
    ridge_penalty: tuple[np.ndarray | float, np.ndarray] | None = None,
    lasso_penalty: tuple[np.ndarray | float, np.ndarray] | None = None,
) -> PortfolioResult:
    """Mean-variance optimal portfolio: maximize gamma*mu'x - 0.5*x'Cov*x
    subject to a budget constraint (sum(x)=1 by default) and any other
    given constraints.

    gamma=0 gives the minimum-variance portfolio; larger gamma weights
    expected return more heavily relative to risk.
    """
    mu = np.asarray(mu, dtype=float).flatten()
    cov_matrix = np.asarray(cov_matrix, dtype=float)

    x = solve_qp(
        cov_matrix,
        gamma * mu,
        a_eq=a_eq,
        b_eq=b_eq,
        c_ineq=c_ineq,
        d_ineq=d_ineq,
        lb=lb,
        ub=ub,
        ridge_penalty=ridge_penalty,
        lasso_penalty=lasso_penalty,
        default_budget_constraint=a_eq is None,
    )
    return PortfolioResult(
        weights=x, expected_return=float(x @ mu), volatility=float(np.sqrt(x @ cov_matrix @ x))
    )


def mvo_frontier(
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    gamma_values: np.ndarray,
    **kwargs,
) -> list[PortfolioResult]:
    """Evaluate the frontier at each return-weight value in ``gamma_values``.

    The covariance, constraints and penalty terms are fixed for the whole
    call. A single QP is compiled and its linear return term is updated for
    each gamma, preserving the supplied order (including duplicates).
    Each result owns its weights. Infeasible or failed solves raise rather
    than returning a previous solution or a partial frontier.

    See ``mvo_target_portfolio`` for return or volatility target matching.
    """
    gammas = np.atleast_1d(gamma_values)
    if len(gammas) == 0:
        return []
    solve_gamma = _mvo_solver(mu, cov_matrix, **kwargs)
    return [solve_gamma(float(g)) for g in gammas]


def _mvo_solver(
    mu,
    cov_matrix,
    a_eq=None,
    b_eq=None,
    c_ineq=None,
    d_ineq=None,
    lb=None,
    ub=None,
    ridge_penalty=None,
    lasso_penalty=None,
):
    """Create a solve-local QP for a fixed portfolio structure."""
    mu = np.asarray(mu, dtype=float).flatten()
    cov_matrix = np.asarray(cov_matrix, dtype=float)
    qp = portfolio_qp(
        cov_matrix,
        a_eq=a_eq,
        b_eq=b_eq,
        c_ineq=c_ineq,
        d_ineq=d_ineq,
        lb=lb,
        ub=ub,
        ridge_penalty=ridge_penalty,
        lasso_penalty=lasso_penalty,
    )

    def solve_gamma(gamma, *, warm_start=True):
        x = qp.solve(gamma * mu, warm_start=warm_start)
        return PortfolioResult(
            weights=x,
            expected_return=float(x @ mu),
            volatility=float(np.sqrt(x @ cov_matrix @ x)),
        )

    return solve_gamma


def mvo_target_portfolio(
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    targets: np.ndarray | float,
    problem: str = "sigma",
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    c_ineq: np.ndarray | None = None,
    d_ineq: np.ndarray | None = None,
    lb: np.ndarray | float | None = None,
    ub: np.ndarray | float | None = None,
    gamma_bracket: tuple[float, float] | None = None,
    gamma_max: float = 100.0,
) -> list[MVOTargetResult]:
    """Match target portfolio returns or volatilities by bisection on gamma.

    For each value in ``targets``, find the return-weight parameter whose
    ``mvo_portfolio`` solution achieves the expected return (``problem="mu"``)
    or volatility (``problem="sigma"``).

    For each target, first the gamma=0 and gamma=``gamma_max`` solutions
    are used to bracket what's achievable:

    - ``problem="sigma"``: a target below the gamma=0 volatility is
      unreachable (NaN weights); a target at or above the gamma=gamma_max
      volatility returns that portfolio directly; otherwise gamma is
      bisected within ``gamma_bracket``.
    - ``problem="mu"``: a target at or below the gamma=0 return returns
      that portfolio directly; a target above the gamma=gamma_max return
      is unreachable (NaN weights); a target exactly at the gamma=gamma_max
      return returns that portfolio directly; otherwise gamma is bisected
      within ``gamma_bracket``.

    Boundary checks and the default bisection interval both use
    ``gamma_max`` (100 by default). Pass ``gamma_bracket`` explicitly to
    search a different interval; an interval that excludes the target
    returns NaN weights. The boundary rules still use ``gamma_max``.
    Boundary portfolios record their actual gamma, including ``gamma_max``;
    an above-limit volatility target returns that capped portfolio rather
    than claiming an exact match to the requested target.

    The fixed covariance and constraints share one compiled QP throughout
    the target search. Boundary solves start cold; interior solves reuse
    solver state. No solver state is shared between separate function calls.
    """
    if problem not in ("mu", "sigma"):
        raise ValueError('problem must be "mu" or "sigma"')
    if not np.isfinite(gamma_max) or gamma_max <= 0:
        raise ValueError("gamma_max must be finite and positive")
    if gamma_bracket is None:
        gamma_bracket = (0.0, gamma_max)
    if (
        len(gamma_bracket) != 2
        or not np.isfinite(gamma_bracket).all()
        or not 0 <= gamma_bracket[0] < gamma_bracket[1]
    ):
        raise ValueError("gamma_bracket must contain two finite increasing nonnegative values")

    mu = np.asarray(mu, dtype=float).flatten()
    cov_matrix = np.asarray(cov_matrix, dtype=float)
    kwargs = dict(a_eq=a_eq, b_eq=b_eq, c_ineq=c_ineq, d_ineq=d_ineq, lb=lb, ub=ub)

    solve_gamma = _mvo_solver(mu, cov_matrix, **kwargs)
    r_min = solve_gamma(0.0, warm_start=False)
    r_max = solve_gamma(gamma_max, warm_start=False)

    def nan_result() -> MVOTargetResult:
        return MVOTargetResult(
            weights=np.full_like(mu, np.nan),
            expected_return=np.nan,
            volatility=np.nan,
            gamma=np.nan,
        )

    def as_target_result(r: PortfolioResult, gamma: float) -> MVOTargetResult:
        return MVOTargetResult(
            weights=r.weights,
            expected_return=r.expected_return,
            volatility=r.volatility,
            gamma=gamma,
        )

    def achieved(gamma: float) -> float:
        r = solve_gamma(float(gamma))
        return r.expected_return if problem == "mu" else r.volatility

    results = []
    for target in np.atleast_1d(np.asarray(targets, dtype=float)):
        target = float(target)

        if problem == "sigma":
            if target < r_min.volatility:
                results.append(nan_result())
                continue
            if target == r_min.volatility:
                results.append(as_target_result(r_min, 0.0))
                continue
            if target >= r_max.volatility:
                results.append(as_target_result(r_max, gamma_max))
                continue
        else:  # mu-problem
            if target <= r_min.expected_return:
                results.append(as_target_result(r_min, 0.0))
                continue
            if target > r_max.expected_return:
                results.append(nan_result())
                continue
            if target == r_max.expected_return:
                results.append(as_target_result(r_max, gamma_max))
                continue

        def objective(gamma: float, target: float = target) -> float:
            return achieved(gamma) - target

        gamma_star = bisection(objective, gamma_bracket[0], gamma_bracket[1])
        if np.isnan(gamma_star):
            results.append(nan_result())
        else:
            results.append(as_target_result(solve_gamma(float(gamma_star)), gamma_star))

    return results


def minvar_portfolio(
    cov_matrix: np.ndarray,
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    c_ineq: np.ndarray | None = None,
    d_ineq: np.ndarray | None = None,
    lb: np.ndarray | float | None = None,
    ub: np.ndarray | float | None = None,
) -> PortfolioResult:
    """Minimum-variance portfolio (mean-variance optimal with gamma=0)."""
    cov_matrix = np.asarray(cov_matrix, dtype=float)
    n = cov_matrix.shape[0]
    return mvo_portfolio(
        np.zeros(n),
        cov_matrix,
        gamma=0.0,
        a_eq=a_eq,
        b_eq=b_eq,
        c_ineq=c_ineq,
        d_ineq=d_ineq,
        lb=lb,
        ub=ub,
    )


@dataclass
class MDPResult:
    weights: np.ndarray
    volatility: float
    diversification_ratio: float
    converged: bool


def mdp_portfolio(
    cov_matrix: np.ndarray,
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    c_ineq: np.ndarray | None = None,
    d_ineq: np.ndarray | None = None,
    lb: np.ndarray | float | None = None,
    ub: np.ndarray | float | None = None,
    x0: np.ndarray | None = None,
) -> MDPResult:
    """Most Diversified Portfolio: maximize the diversification ratio
    (weighted-average individual volatility / portfolio volatility), i.e.
    minimize log(portfolio vol) - log(weighted-average individual vol).
    """
    cov_matrix = np.asarray(cov_matrix, dtype=float)
    n = cov_matrix.shape[0]
    sigma = np.sqrt(np.diag(cov_matrix))

    a_eq = np.ones((1, n)) if a_eq is None else np.asarray(a_eq, dtype=float)
    b_eq = np.array([1.0]) if b_eq is None else np.asarray(b_eq, dtype=float)
    lb_arr = (
        np.full(n, -100.0)
        if lb is None
        else np.full(n, lb)
        if np.isscalar(lb)
        else np.asarray(lb, dtype=float)
    )
    ub_arr = (
        np.full(n, 100.0)
        if ub is None
        else np.full(n, ub)
        if np.isscalar(ub)
        else np.asarray(ub, dtype=float)
    )
    x0_arr = np.full(n, 1.0 / n) if x0 is None else np.asarray(x0, dtype=float)

    def objective(x: np.ndarray) -> float:
        port_vol = np.sqrt(x @ cov_matrix @ x)
        weighted_avg_vol = x @ sigma
        return float(np.log(port_vol) - np.log(weighted_avg_vol))

    constraints = [LinearConstraint(a_eq, b_eq, b_eq)]
    if c_ineq is not None:
        constraints.append(
            LinearConstraint(
                np.asarray(c_ineq, dtype=float), -np.inf, np.asarray(d_ineq, dtype=float)
            )
        )

    result = minimize(
        objective,
        x0_arr,
        method="SLSQP",
        bounds=list(zip(lb_arr, ub_arr, strict=True)),
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    x = result.x
    x = np.where(np.abs(x) < 1e-10, 0.0, x)
    sigma_x = float(np.sqrt(x @ cov_matrix @ x))
    dr_x = float((x @ sigma) / sigma_x)

    return MDPResult(
        weights=x, volatility=sigma_x, diversification_ratio=dr_x, converged=result.success
    )

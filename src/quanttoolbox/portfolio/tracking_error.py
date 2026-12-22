"""Portfolio construction relative to a benchmark.

``te_portfolio`` minimizes active variance minus a return tilt, using
``solve_qp`` with optional ridge and lasso penalties. Setting ``gamma=0``
gives the minimum-tracking-error portfolio.

``te_frontier`` evaluates a grid of gamma values. ``te_target_portfolio``
searches for a return or volatility target. By default, its boundary checks
and bisection share the interval ``[0, gamma_max]``; an explicit
``gamma_bracket`` can override that search interval.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog, minimize

from quanttoolbox.optim.bisection import bisection
from quanttoolbox.optim.quadprog import solve_qp
from quanttoolbox.portfolio._qp import portfolio_qp


@dataclass
class PortfolioSolverDiagnostics:
    """Solver outcome and residuals in the original constraint units.

    Equalities use ``A @ w - b``; inequalities and bounds use slack, so
    nonnegative values are feasible. Missing constraint families have empty
    arrays. If no candidate is available, residuals are NaN and ``feasible``
    is false. ``success`` requires both solver convergence and feasibility.
    """

    method: str
    success: bool
    status: str
    message: str
    equality_residual: np.ndarray
    inequality_slack: np.ndarray
    lower_slack: np.ndarray
    upper_slack: np.ndarray
    feasibility_tolerance: float = 1e-6
    candidate_finite: bool = True

    @property
    def max_constraint_violation(self) -> float:
        if not self.candidate_finite:
            return float("inf")
        violations = np.concatenate(
            [
                np.abs(self.equality_residual),
                -self.inequality_slack,
                -self.lower_slack,
                -self.upper_slack,
            ]
        )
        if np.any(np.isnan(violations)):
            return float("inf")
        return float(max(0.0, np.max(violations, initial=0.0)))

    @property
    def feasible(self) -> bool:
        return self.max_constraint_violation <= self.feasibility_tolerance


def portfolio_constraint_diagnostics(
    w,
    method="candidate",
    success=True,
    status="unchecked",
    message="",
    a_eq=None,
    b_eq=None,
    c_ineq=None,
    d_ineq=None,
    lb=None,
    ub=None,
    *,
    feasibility_tolerance=1e-6,
) -> PortfolioSolverDiagnostics:
    """Check a candidate against supplied constraints without changing its weights.

    Equalities are ``a_eq @ w = b_eq`` and inequalities ``c_ineq @ w <= d_ineq``.
    No budget or bounds are implicit. Scalar bounds broadcast; absent families
    have empty residuals. Nonfinite candidates are rejected through diagnostics,
    while malformed constraints raise ``ValueError``. ``success`` is the solver's
    convergence flag: feasibility alone cannot turn solver failure into success.
    Residuals and the absolute tolerance use the original constraint units.
    """
    w = np.asarray(w, dtype=float)
    if w.ndim != 1 or not w.size:
        raise ValueError("w must be a nonempty one-dimensional vector")
    if not np.isfinite(feasibility_tolerance) or feasibility_tolerance < 0:
        raise ValueError("feasibility_tolerance must be finite and nonnegative")

    def linear_residual(matrix, rhs, slack=False):
        if matrix is None and rhs is None:
            return np.empty(0)
        if matrix is None or rhs is None:
            raise ValueError("constraint matrix and right-hand side must be supplied together")
        matrix = np.atleast_2d(np.asarray(matrix, dtype=float))
        rhs = np.atleast_1d(np.asarray(rhs, dtype=float))
        if rhs.ndim == 2 and 1 in rhs.shape:
            rhs = rhs.reshape(-1)
        if matrix.ndim != 2 or matrix.shape != (rhs.size, w.size) or rhs.ndim != 1:
            raise ValueError("constraint dimensions must match w and the right-hand side")
        if not np.isfinite(matrix).all() or not np.isfinite(rhs).all():
            raise ValueError("linear constraints must be finite")
        if not np.isfinite(w).all():
            return np.full(rhs.size, np.nan)
        residual = matrix @ w - rhs
        return -residual if slack else residual

    def bound(value, default):
        if value is None:
            return np.full(w.shape, default)
        value = np.asarray(value, dtype=float)
        if value.ndim > 1 or np.any(np.isnan(value)):
            raise ValueError("bounds must be scalars or vectors without NaN")
        return np.broadcast_to(value, w.shape)

    lower, upper = bound(lb, -np.inf), bound(ub, np.inf)
    if np.any(lower > upper) or np.any(np.isposinf(lower)) or np.any(np.isneginf(upper)):
        raise ValueError("bounds must define nonempty intervals")
    finite = bool(np.isfinite(w).all())
    result = PortfolioSolverDiagnostics(
        method=str(method),
        success=bool(success),
        status=str(status),
        message=str(message),
        equality_residual=linear_residual(a_eq, b_eq),
        inequality_slack=linear_residual(c_ineq, d_ineq, slack=True),
        lower_slack=(
            (w - lower if finite else np.full(w.shape, np.nan)) if lb is not None else np.empty(0)
        ),
        upper_slack=(
            (upper - w if finite else np.full(w.shape, np.nan)) if ub is not None else np.empty(0)
        ),
        feasibility_tolerance=float(feasibility_tolerance),
        candidate_finite=finite,
    )
    result.success = bool(result.success and result.feasible)
    return result


# Keep the internal entry point for existing solver callers.
_solver_diagnostics = portfolio_constraint_diagnostics


def checked_lp_weights(
    result,
    n,
    *,
    a_eq=None,
    b_eq=None,
    c_ineq=None,
    d_ineq=None,
    lb=None,
    ub=None,
    feasibility_tolerance=1e-6,
):
    """Accept the first ``n`` LP variables only after convergence and feasibility.

    ``result`` follows SciPy's ``OptimizeResult`` contract (x, success, status,
    message). Extra epigraph variables are ignored. A failed, missing or
    nonfinite candidate returns NaN weights and unsuccessful diagnostics.
    Invalid dimensions raise. No constraint is implicitly added.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer")
    w = np.full(n, np.nan) if result.x is None else np.asarray(result.x, dtype=float)
    if w.ndim != 1 or w.size < n:
        raise ValueError("LP candidate must have at least n variables")
    w = w[:n].copy()
    status = {0: "optimal", 2: "infeasible", 3: "unbounded"}.get(result.status, "solver_failed")
    diagnostics = portfolio_constraint_diagnostics(
        w,
        "HiGHS LP",
        result.success,
        status,
        result.message,
        a_eq,
        b_eq,
        c_ineq,
        d_ineq,
        lb,
        ub,
        feasibility_tolerance=feasibility_tolerance,
    )
    return (w if diagnostics.success else np.full(n, np.nan)), diagnostics


@dataclass
class TrackingErrorResult:
    weights: np.ndarray
    active_return: float
    tracking_error: float
    diagnostics: PortfolioSolverDiagnostics | None = field(default=None, kw_only=True)


@dataclass
class TETargetResult(TrackingErrorResult):
    gamma: float


@dataclass
class MixedNormTEMetrics:
    active_share: float
    md: float
    dts: float
    r_as: float
    r_md: float
    r_dts: float
    ci: float
    reduction: float
    r_mix: float


@dataclass
class MixedNormTEResult:
    weights_slsqp: np.ndarray
    weights_lp: np.ndarray
    metrics_slsqp: MixedNormTEMetrics
    metrics_lp: MixedNormTEMetrics
    metrics_benchmark: MixedNormTEMetrics
    max_abs_diff: float
    diagnostics_slsqp: PortfolioSolverDiagnostics
    diagnostics_lp: PortfolioSolverDiagnostics
    objective_gap: float

    @property
    def weights(self) -> np.ndarray:
        """Authoritative optimum from the convex LP reformulation."""
        return self.weights_lp

    @property
    def metrics(self) -> MixedNormTEMetrics:
        """Metrics of the authoritative LP optimum."""
        return self.metrics_lp


def te_portfolio(
    x_benchmark: np.ndarray,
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
) -> TrackingErrorResult:
    """Tracking-error-optimal portfolio: minimize 0.5*(x-x_b)'Cov*(x-x_b) -
    gamma*mu'x, i.e. trade off tracking error against active return.

    gamma=0 gives pure tracking-error minimization (no return tilt).
    """
    x_benchmark = np.asarray(x_benchmark, dtype=float).flatten()
    mu = np.asarray(mu, dtype=float).flatten()
    cov_matrix = np.asarray(cov_matrix, dtype=float)

    r_lin = gamma * mu + cov_matrix @ x_benchmark
    x = solve_qp(
        cov_matrix,
        r_lin,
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
    return _te_result(x, x_benchmark, mu, cov_matrix, a_eq, b_eq, c_ineq, d_ineq, lb, ub)


def _te_result(x, x_benchmark, mu, cov_matrix, a_eq, b_eq, c_ineq, d_ineq, lb, ub):
    """Measure tracking error and retain the original constraint diagnostics."""
    diagnostics = _solver_diagnostics(
        x,
        "convex QP",
        True,
        "accepted",
        "Convex QP returned a candidate; original constraints checked",
        np.ones((1, len(x))) if a_eq is None else a_eq,
        np.array([1.0]) if a_eq is None else b_eq,
        c_ineq,
        d_ineq,
        lb,
        ub,
    )
    if not diagnostics.success:
        raise RuntimeError(
            "te_portfolio: returned candidate violates constraints "
            f"(maximum violation={diagnostics.max_constraint_violation:g})"
        )
    active = x - x_benchmark
    return TrackingErrorResult(
        weights=x,
        active_return=float(active @ mu),
        tracking_error=float(np.sqrt(max(active @ cov_matrix @ active, 0.0))),
        diagnostics=diagnostics,
    )


def te_frontier(
    x_benchmark: np.ndarray,
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    gamma_values: np.ndarray,
    **kwargs,
) -> list[TrackingErrorResult]:
    """Evaluate the tracking-error frontier at each return-weight value.

    The covariance, benchmark, constraints and penalties stay fixed while
    one compiled QP updates its linear term for each gamma. Results keep
    the supplied order and own independent weight arrays. A failed or
    infeasible solve raises rather than returning a stale or partial result.
    """
    gammas = np.atleast_1d(gamma_values)
    if len(gammas) == 0:
        return []
    solve_gamma = _te_solver(x_benchmark, mu, cov_matrix, **kwargs)
    return [solve_gamma(float(g)) for g in gammas]


def _te_solver(
    x_benchmark,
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
    """Create a solve-local QP with fixed benchmark and constraints."""
    x_benchmark = np.asarray(x_benchmark, dtype=float).flatten()
    mu = np.asarray(mu, dtype=float).flatten()
    cov_matrix = np.asarray(cov_matrix, dtype=float)
    benchmark_term = cov_matrix @ x_benchmark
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
        x = qp.solve(gamma * mu + benchmark_term, warm_start=warm_start)
        return _te_result(x, x_benchmark, mu, cov_matrix, a_eq, b_eq, c_ineq, d_ineq, lb, ub)

    return solve_gamma


def te_target_portfolio(
    x_benchmark: np.ndarray,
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
) -> list[TETargetResult]:
    """Target-matching tracking-error portfolios: for each value in
    ``targets``, find the risk-aversion gamma whose ``te_portfolio``
    solution achieves that target active return (``problem="mu"``) or
    that target tracking error (``problem="sigma"``), via bisection on
    gamma.

    Same boundary-case and bisection-bracket structure as
    ``mean_variance.mvo_target_portfolio`` -- see that function's
    docstring for the full boundary rules. By default the search interval
    is ``[0, gamma_max]``, consistent with the boundary checks. An explicit
    ``gamma_bracket`` overrides the search interval. Boundary portfolios
    record their actual gamma, including ``gamma_max``.

    The target search shares one compiled QP. Boundary solves start cold;
    interior solves reuse solver state. Separate calls never share state.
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

    x_benchmark = np.asarray(x_benchmark, dtype=float).flatten()
    mu = np.asarray(mu, dtype=float).flatten()
    cov_matrix = np.asarray(cov_matrix, dtype=float)
    kwargs = dict(a_eq=a_eq, b_eq=b_eq, c_ineq=c_ineq, d_ineq=d_ineq, lb=lb, ub=ub)

    solve_gamma = _te_solver(x_benchmark, mu, cov_matrix, **kwargs)
    r_min = solve_gamma(0.0, warm_start=False)
    r_max = solve_gamma(gamma_max, warm_start=False)

    def nan_result() -> TETargetResult:
        return TETargetResult(
            weights=np.full_like(x_benchmark, np.nan),
            active_return=np.nan,
            tracking_error=np.nan,
            gamma=np.nan,
        )

    def as_target_result(r: TrackingErrorResult, gamma: float) -> TETargetResult:
        return TETargetResult(
            weights=r.weights,
            active_return=r.active_return,
            tracking_error=r.tracking_error,
            gamma=gamma,
            diagnostics=r.diagnostics,
        )

    def achieved(gamma: float) -> float:
        r = solve_gamma(float(gamma))
        return r.active_return if problem == "mu" else r.tracking_error

    results = []
    for target in np.atleast_1d(np.asarray(targets, dtype=float)):
        target = float(target)

        if problem == "sigma":
            if target < r_min.tracking_error:
                results.append(nan_result())
                continue
            if target == r_min.tracking_error:
                results.append(as_target_result(r_min, 0.0))
                continue
            if target >= r_max.tracking_error:
                results.append(as_target_result(r_max, gamma_max))
                continue
        else:  # mu-problem
            if target <= r_min.active_return:
                results.append(as_target_result(r_min, 0.0))
                continue
            if target > r_max.active_return:
                results.append(nan_result())
                continue
            if target == r_max.active_return:
                results.append(as_target_result(r_max, gamma_max))
                continue

        def objective(gamma: float, target: float = target) -> float:
            return achieved(gamma) - target

        gamma_star = bisection(objective, gamma_bracket[0], gamma_bracket[1])
        if np.isnan(gamma_star):
            results.append(nan_result())
        else:
            results.append(
                as_target_result(
                    solve_gamma(float(gamma_star)),
                    gamma_star,
                )
            )

    return results


def solve_mixed_norm_te_portfolio(
    x_benchmark: np.ndarray,
    carbon_intensity: np.ndarray,
    md: np.ndarray,
    dts: np.ndarray,
    sector: np.ndarray,
    reduction: float,
    varphi_as: float,
    varphi_md: float,
    varphi_dts: float,
    lb: np.ndarray | float | None = None,
    ub: np.ndarray | float | None = None,
    x0: np.ndarray | None = None,
) -> MixedNormTEResult:
    """L1 mixed active-share/MD/DTS bond tracking-error objective under a
    budget constraint and a carbon-intensity-reduction target, solved two
    ways: an authoritative epigraph LP reformulation (``linprog``), plus
    direct nonsmooth minimization (SLSQP) as a diagnostic comparison.

    ``weights`` and ``metrics`` select the LP optimum. The historical
    ``weights_lp``/``metrics_lp`` aliases remain available. SLSQP results
    are not guaranteed optimal for this nonsmooth problem: inspect
    ``diagnostics_slsqp`` and ``objective_gap`` (SLSQP minus LP objective).
    Failed or infeasible SLSQP candidates are represented by NaN weights
    and metrics. Failure of the authoritative LP raises ``RuntimeError``.

    Minimizes ``R_Mix(w) = varphi_as*R_AS(w) + varphi_md*R_MD(w) +
    varphi_dts*R_DTS(w)`` where ``R_AS(w) = 0.5*||w-x_benchmark||_1``,
    ``R_MD(w) = ||C_MD@(w-x_benchmark)||_1`` and ``R_DTS(w) =
    ||C_DTS@(w-x_benchmark)||_1`` for the per-sector aggregation matrices
    ``C_MD``/``C_DTS`` built from ``sector``, subject to
    ``sum(w) == 1`` and ``carbon_intensity@w <= (1-reduction) *
    carbon_intensity@x_benchmark``. Because ``C_MD``/``C_DTS`` are not
    diagonal, these L1 terms are not expressible via ``solve_qp``'s
    elementwise ``lasso_penalty`` and need this dedicated two-path
    implementation instead.
    """
    x_benchmark = np.asarray(x_benchmark, dtype=float).flatten()
    carbon_intensity = np.asarray(carbon_intensity, dtype=float).flatten()
    md = np.asarray(md, dtype=float).flatten()
    dts = np.asarray(dts, dtype=float).flatten()
    sector = np.asarray(sector)
    n = len(x_benchmark)
    if any(not np.isfinite(v) or v < 0 for v in (varphi_as, varphi_md, varphi_dts)):
        raise ValueError("Mixed-norm penalty weights must be finite and nonnegative")
    if not np.isfinite(reduction):
        raise ValueError("reduction must be finite")
    sectors = np.unique(sector)
    n_sectors = len(sectors)
    s_ji = (sector[None, :] == sectors[:, None]).astype(float)  # (n_sectors, n)
    md_star = (s_ji * md) @ x_benchmark  # per-sector MD@benchmark
    dts_star = (s_ji * dts) @ x_benchmark
    ci_b = carbon_intensity @ x_benchmark

    def r_as(w: np.ndarray) -> float:
        return 0.5 * np.abs(w - x_benchmark).sum()

    def r_md(w: np.ndarray) -> float:
        return np.abs((s_ji * md) @ (w - x_benchmark)).sum()

    def r_dts(w: np.ndarray) -> float:
        return np.abs((s_ji * dts) @ (w - x_benchmark)).sum()

    def r_mix(w: np.ndarray) -> float:
        return varphi_as * r_as(w) + varphi_md * r_md(w) + varphi_dts * r_dts(w)

    if lb is None:
        lb_arr = np.zeros(n)
    elif np.isscalar(lb):
        lb_arr = np.full(n, float(lb))
    else:
        lb_arr = np.asarray(lb, dtype=float)
    if ub is None:
        ub_arr = np.ones(n)
    elif np.isscalar(ub):
        ub_arr = np.full(n, float(ub))
    else:
        ub_arr = np.asarray(ub, dtype=float)
    x0_arr = x_benchmark.copy() if x0 is None else np.asarray(x0, dtype=float).flatten()

    # -- epigraph LP reformulation --
    # variables: [w (n), tau_w (n), tau_md (n_sectors), tau_dts (n_sectors)]
    c = np.concatenate(
        [
            np.zeros(n),
            0.5 * varphi_as * np.ones(n),
            varphi_md * np.ones(n_sectors),
            varphi_dts * np.ones(n_sectors),
        ]
    )
    i_n, i_ns = np.eye(n), np.eye(n_sectors)
    z1, z2, z3 = (
        np.zeros((n, n_sectors)),
        np.zeros((n_sectors, n)),
        np.zeros((n_sectors, n_sectors)),
    )
    c_md = s_ji * md
    c_dts = s_ji * dts
    a_ub = np.block(
        [
            [i_n, -i_n, z1, z1],
            [-i_n, -i_n, z1, z1],
            [c_md, z2, -i_ns, z3],
            [-c_md, z2, -i_ns, z3],
            [c_dts, z2, z3, -i_ns],
            [-c_dts, z2, z3, -i_ns],
        ]
    )
    b_ub_lp = np.concatenate([x_benchmark, -x_benchmark, md_star, -md_star, dts_star, -dts_star])
    a_ub = np.vstack([a_ub, np.concatenate([carbon_intensity, np.zeros(n + 2 * n_sectors)])])
    b_ub_lp = np.concatenate([b_ub_lp, [(1 - reduction) * ci_b]])
    a_eq = np.concatenate([np.ones(n), np.zeros(n + 2 * n_sectors)]).reshape(1, -1)
    b_eq = np.array([1.0])
    bounds_lp = list(zip(lb_arr, ub_arr, strict=True)) + [(0, None)] * (n + 2 * n_sectors)

    res_lp = linprog(
        c, A_ub=a_ub, b_ub=b_ub_lp, A_eq=a_eq, b_eq=b_eq, bounds=bounds_lp, method="highs"
    )
    if not res_lp.success or res_lp.x is None:
        raise RuntimeError(f"mixed-norm LP failed (status={res_lp.status}): {res_lp.message}")
    w_lp = res_lp.x[:n]
    diag_lp = _solver_diagnostics(
        w_lp,
        "HiGHS LP",
        res_lp.success,
        res_lp.status,
        res_lp.message,
        np.ones((1, n)),
        np.array([1.0]),
        carbon_intensity.reshape(1, -1),
        np.array([(1 - reduction) * ci_b]),
        lb_arr,
        ub_arr,
    )
    if not diag_lp.success:
        raise RuntimeError("mixed-norm LP returned a candidate that violates constraints")

    # -- direct nonsmooth minimization --
    cons = [
        {"type": "eq", "fun": lambda w: w.sum() - 1.0},
        {"type": "ineq", "fun": lambda w: (1 - reduction) * ci_b - carbon_intensity @ w},
    ]
    try:
        res = minimize(
            r_mix,
            x0_arr,
            method="SLSQP",
            bounds=list(zip(lb_arr, ub_arr, strict=True)),
            constraints=cons,
            options={"maxiter": 1000, "ftol": 1e-15},
        )
        w_slsqp = np.full(n, np.nan) if res.x is None else np.asarray(res.x, dtype=float)
        solver_success, solver_status, solver_message = res.success, res.status, res.message
    except (RuntimeError, FloatingPointError) as exc:
        # Failure of the optional comparison cannot invalidate the LP optimum.
        w_slsqp = np.full(n, np.nan)
        solver_success, solver_status, solver_message = False, "exception", str(exc)
    diag_slsqp = _solver_diagnostics(
        w_slsqp,
        "SLSQP",
        solver_success,
        solver_status,
        solver_message,
        np.ones((1, n)),
        np.array([1.0]),
        carbon_intensity.reshape(1, -1),
        np.array([(1 - reduction) * ci_b]),
        lb_arr,
        ub_arr,
    )
    if not diag_slsqp.success:
        w_slsqp = np.full(n, np.nan)

    def metrics(w: np.ndarray) -> MixedNormTEMetrics:
        ci_w = w @ carbon_intensity
        return MixedNormTEMetrics(
            active_share=r_as(w),
            md=float(w @ md),
            dts=float(w @ dts),
            r_as=r_as(w),
            r_md=r_md(w),
            r_dts=r_dts(w),
            ci=float(ci_w),
            reduction=float(1 - ci_w / ci_b),
            r_mix=r_mix(w),
        )

    return MixedNormTEResult(
        weights_slsqp=w_slsqp,
        weights_lp=w_lp,
        metrics_slsqp=metrics(w_slsqp),
        metrics_lp=metrics(w_lp),
        metrics_benchmark=metrics(x_benchmark),
        max_abs_diff=float(np.max(np.abs(w_slsqp - w_lp))),
        diagnostics_slsqp=diag_slsqp,
        diagnostics_lp=diag_lp,
        objective_gap=float(r_mix(w_slsqp) - r_mix(w_lp)),
    )


def minimum_te_portfolio(
    x_benchmark: np.ndarray,
    cov_matrix: np.ndarray,
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    c_ineq: np.ndarray | None = None,
    d_ineq: np.ndarray | None = None,
    lb: np.ndarray | float | None = None,
    ub: np.ndarray | float | None = None,
    on_infeasible: str = "raise",
) -> TrackingErrorResult:
    """Minimum-tracking-error portfolio (te_portfolio with gamma=0, no
    return tilt).

    on_infeasible : {"raise", "return", "nearest"}
        By default, infeasible or failed solves raise ``RuntimeError``.
        ``"return"`` returns NaN weights/metrics with unsuccessful solver
        diagnostics, suitable for displaying an explicitly missing point
        in a frontier. It does not relax constraints. The historical
        ``"nearest"`` name is deprecated and now aliases ``"return"``;
        an unchecked SLSQP iterate is not a nearest feasible portfolio.
    """
    if on_infeasible not in ("raise", "return", "nearest"):
        raise ValueError('on_infeasible must be "raise", "return", or "nearest"')
    if on_infeasible == "nearest":
        warnings.warn(
            'on_infeasible="nearest" is deprecated; use "return" for explicit failure diagnostics',
            DeprecationWarning,
            stacklevel=2,
        )

    x_benchmark = np.asarray(x_benchmark, dtype=float).flatten()
    n = x_benchmark.shape[0]
    cov_matrix = np.asarray(cov_matrix, dtype=float)

    try:
        return te_portfolio(
            x_benchmark,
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
    except RuntimeError as exc:
        if on_infeasible == "raise":
            raise
        missing = np.full(n, np.nan)
        status = "infeasible" if "infeasible" in str(exc).lower() else "solver_failed"
        diagnostics = _solver_diagnostics(
            missing,
            "convex QP",
            False,
            status,
            str(exc),
            np.ones((1, n)) if a_eq is None else a_eq,
            np.array([1.0]) if a_eq is None else b_eq,
            c_ineq,
            d_ineq,
            lb,
            ub,
        )
        return TrackingErrorResult(missing, np.nan, np.nan, diagnostics=diagnostics)

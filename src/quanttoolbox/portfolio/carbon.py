"""Carbon-intensity feasibility under long-only portfolio constraints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from quanttoolbox.portfolio.tracking_error import (
    PortfolioSolverDiagnostics,
    checked_lp_weights,
    portfolio_constraint_diagnostics,
)


@dataclass
class CarbonReductionResult:
    """Achievable reduction relative to a positive benchmark intensity.

    Reduction is not clipped: it can be negative if overlays force a portfolio
    with greater intensity than the benchmark. Weights belong to the LP optimum.
    """

    reduction: float
    weights: np.ndarray
    carbon_intensity: float
    benchmark_carbon_intensity: float
    diagnostics: PortfolioSolverDiagnostics


def maximum_ci_reduction(
    benchmark,
    carbon_intensity,
    *,
    a_eq=None,
    b_eq=None,
    c_ineq=None,
    d_ineq=None,
    lb=0.0,
    ub=1.0,
    feasibility_tolerance=1e-6,
) -> CarbonReductionResult:
    """Minimize carbon intensity while preserving all supplied linear overlays.

    Benchmark weights must be nonnegative and sum to one; intensities must be
    finite and nonnegative with positive benchmark intensity. Portfolios are
    long-only with finite lower bounds and finite or infinite upper bounds.
    If no equality is supplied, add ``sum(w)=1``. Explicit equalities replace
    that default, so include the budget row when supplying custom equalities.
    Infeasible or unsuccessful LPs raise ``RuntimeError``; no target or overlay
    is relaxed. Bounds default to [0, 1].
    """
    b = np.asarray(benchmark, dtype=float)
    ci = np.asarray(carbon_intensity, dtype=float)
    if b.ndim != 1 or not b.size or ci.shape != b.shape:
        raise ValueError("benchmark and carbon_intensity must be matching nonempty vectors")
    if not np.isfinite(b).all() or np.any(b < 0) or not np.isclose(b.sum(), 1, atol=1e-10, rtol=0):
        raise ValueError("benchmark must be finite, nonnegative and sum to one")
    if not np.isfinite(ci).all() or np.any(ci < 0) or ci @ b <= 0:
        raise ValueError("carbon intensity must be nonnegative with positive benchmark intensity")
    lower = np.broadcast_to(np.asarray(lb, dtype=float), b.shape)
    upper = np.broadcast_to(np.asarray(ub, dtype=float), b.shape)
    if not np.isfinite(lower).all() or np.any(lower < 0):
        raise ValueError("lower bounds must be finite and nonnegative")
    if a_eq is None and b_eq is None:
        a_eq, b_eq = np.ones((1, len(b))), np.array([1.0])
    portfolio_constraint_diagnostics(
        b,
        a_eq=a_eq,
        b_eq=b_eq,
        c_ineq=c_ineq,
        d_ineq=d_ineq,
        lb=lower,
        ub=upper,
        feasibility_tolerance=feasibility_tolerance,
    )
    result = linprog(
        ci,
        A_eq=np.atleast_2d(a_eq),
        b_eq=np.atleast_1d(b_eq),
        A_ub=None if c_ineq is None else np.atleast_2d(c_ineq),
        b_ub=None if d_ineq is None else np.atleast_1d(d_ineq),
        bounds=list(zip(lower, upper, strict=True)),
        method="highs",
    )
    weights, diagnostics = checked_lp_weights(
        result,
        len(b),
        a_eq=a_eq,
        b_eq=b_eq,
        c_ineq=c_ineq,
        d_ineq=d_ineq,
        lb=lower,
        ub=upper,
        feasibility_tolerance=feasibility_tolerance,
    )
    if not diagnostics.success:
        raise RuntimeError(f"Carbon-reduction LP failed: {diagnostics.message}")
    minimum, baseline = float(ci @ weights), float(ci @ b)
    return CarbonReductionResult(1 - minimum / baseline, weights, minimum, baseline, diagnostics)

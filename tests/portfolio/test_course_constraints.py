"""Independent constraint checks and carbon-feasibility ceilings."""

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from quanttoolbox.portfolio.carbon import maximum_ci_reduction
from quanttoolbox.portfolio.tracking_error import (
    checked_lp_weights,
    portfolio_constraint_diagnostics,
)


def test_original_constraint_units_and_missing_families():
    d = portfolio_constraint_diagnostics(
        [0.2, 0.8], a_eq=[[2, 2]], b_eq=[2], c_ineq=[[100, 0]], d_ineq=[15], lb=0, ub=[0.3, 0.7]
    )
    np.testing.assert_allclose(d.equality_residual, [0])
    np.testing.assert_allclose(d.inequality_slack, [-5])
    assert d.max_constraint_violation == pytest.approx(5)
    assert not d.success
    d = portfolio_constraint_diagnostics([0.2, 0.8])
    assert d.feasible and d.success and d.equality_residual.size == 0
    assert d.lower_slack.size == 0


@pytest.mark.parametrize("w", [[np.nan, 0], [np.inf, 0], [-np.inf, 1]])
def test_nonfinite_candidate_never_feasible(w):
    d = portfolio_constraint_diagnostics(w)
    assert not d.success and not d.feasible and not d.candidate_finite
    assert np.isinf(d.max_constraint_violation)


def test_solver_failure_not_rescued_by_feasible_candidate():
    result = OptimizeResult(x=np.array([0.5, 0.5, 3.0]), success=False, status=1, message="stopped")
    w, d = checked_lp_weights(result, 2, a_eq=[[1, 1]], b_eq=[1], lb=0, ub=1)
    assert np.isnan(w).all() and d.feasible and not d.success
    result.success = True
    result.status = 0
    w, d = checked_lp_weights(result, 2, a_eq=[[1, 1]], b_eq=[1], lb=0, ub=1)
    np.testing.assert_array_equal(w, [0.5, 0.5])
    assert d.success
    result.x = None
    assert not checked_lp_weights(result, 2)[1].success


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(a_eq=[[1, 1]]),
        dict(b_eq=[1]),
        dict(c_ineq=[[1, 2, 3]], d_ineq=[1]),
        dict(c_ineq=[[1, 1]], d_ineq=[np.nan]),
        dict(lb=[1, 2], ub=0),
        dict(lb=np.nan),
        dict(feasibility_tolerance=-1),
    ],
)
def test_malformed_constraints_raise(kwargs):
    with pytest.raises(ValueError):
        portfolio_constraint_diagnostics([0.5, 0.5], **kwargs)


def test_carbon_ceiling_retains_budget_bounds_and_overlay():
    # Cleaner asset capped by the overlay at 40%, dirtier third asset fixed at 20%.
    result = maximum_ci_reduction(
        [0.4, 0.4, 0.2],
        [1, 5, 10],
        a_eq=[[1, 1, 1], [0, 0, 1]],
        b_eq=[1, 0.2],
        c_ineq=[[1, 0, 0]],
        d_ineq=[0.4],
        lb=0,
        ub=[0.8, 0.8, 0.8],
    )
    np.testing.assert_allclose(result.weights, [0.4, 0.4, 0.2])
    assert result.reduction == pytest.approx(0)
    assert result.carbon_intensity == pytest.approx(4.4)
    assert result.diagnostics.success
    unconstrained = maximum_ci_reduction([0.5, 0.5], [0, 10])
    assert unconstrained.reduction == pytest.approx(1)


def test_carbon_ceiling_can_be_negative_and_infeasible_raises():
    result = maximum_ci_reduction([1, 0], [1, 5], ub=[0, 1])
    assert result.reduction == pytest.approx(-4)
    with pytest.raises(RuntimeError, match="LP failed"):
        maximum_ci_reduction([0.5, 0.5], [1, 5], ub=0.4)


@pytest.mark.parametrize(
    "benchmark,ci,kwargs",
    [
        ([1, 0], [0, 1], {}),
        ([0.5, 0.5], [1, -1], {}),
        ([1, 1], [1, 2], {}),
        ([0.5, 0.5], [1, 2], {"lb": -1}),
        ([0.5, 0.5], [1], {}),
    ],
)
def test_carbon_input_domain(benchmark, ci, kwargs):
    with pytest.raises(ValueError):
        maximum_ci_reduction(benchmark, ci, **kwargs)

"""Optimization results must distinguish convergence, feasibility, and diagnostics."""

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from quanttoolbox.optim import quadprog
from quanttoolbox.portfolio import tracking_error as tracking


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("empty_equalities", [False, True])
def test_nonfinite_candidate_is_never_feasible_without_constraints(value, empty_equalities):
    diagnostics = tracking._solver_diagnostics(
        np.full(2, value),
        "test",
        False,
        "failed",
        "No finite candidate",
        a_eq=np.empty((0, 2)) if empty_equalities else None,
        b_eq=np.empty(0) if empty_equalities else None,
    )
    assert not diagnostics.candidate_finite
    assert not diagnostics.feasible
    assert not diagnostics.success
    assert np.isinf(diagnostics.max_constraint_violation)


def test_tracking_error_diagnostics_use_original_constraints():
    result = tracking.minimum_te_portfolio(
        np.array([0.5, 0.5]),
        np.eye(2),
        c_ineq=np.array([[1.0, 0.0]]),
        d_ineq=np.array([0.25]),
        lb=0,
        ub=1,
    )
    assert np.allclose(result.weights, [0.25, 0.75], atol=1e-6)
    diagnostics = result.diagnostics
    assert diagnostics.success and diagnostics.feasible
    assert np.allclose(diagnostics.equality_residual, [result.weights.sum() - 1])
    assert np.allclose(diagnostics.inequality_slack, [0.25 - result.weights[0]])
    assert np.allclose(diagnostics.lower_slack, result.weights)
    assert np.allclose(diagnostics.upper_slack, 1 - result.weights)


@pytest.mark.parametrize("policy", ["raise", "return"])
def test_inconsistent_dependent_equalities_are_not_dropped(policy):
    kwargs = dict(
        a_eq=np.array([[1.0, 1.0], [2.0, 2.0]]), b_eq=np.array([1.0, 3.0]), on_infeasible=policy
    )
    if policy == "raise":
        with pytest.raises(RuntimeError, match="infeasible"):
            tracking.minimum_te_portfolio(np.full(2, 0.5), np.eye(2), **kwargs)
    else:
        result = tracking.minimum_te_portfolio(np.full(2, 0.5), np.eye(2), **kwargs)
        assert np.isnan(result.weights).all()
        assert np.isnan(result.tracking_error)
        assert not result.diagnostics.success
        assert not result.diagnostics.feasible
        assert result.diagnostics.status == "infeasible"
        assert len(result.diagnostics.equality_residual) == 2


def test_consistent_dependent_equalities_preserved():
    result = tracking.minimum_te_portfolio(
        np.full(2, 0.5),
        np.eye(2),
        a_eq=np.array([[1.0, 1.0], [2.0, 2.0]]),
        b_eq=np.array([1.0, 2.0]),
    )
    assert result.diagnostics.success
    assert np.allclose(result.diagnostics.equality_residual, 0, atol=1e-6)
    assert len(result.diagnostics.equality_residual) == 2


def test_diagnostics_accept_column_constraint_targets():
    result = tracking.minimum_te_portfolio(
        np.full(2, 0.5),
        np.eye(2),
        a_eq=np.array([[1.0, 1.0], [2.0, 2.0]]),
        b_eq=np.array([[1.0], [2.0]]),
        c_ineq=np.array([[1.0, 0.0], [0.0, 1.0]]),
        d_ineq=np.array([[0.6], [0.6]]),
    )
    assert result.diagnostics.success
    assert result.diagnostics.equality_residual.shape == (2,)
    assert np.allclose(result.diagnostics.inequality_slack, [0.1, 0.1])


def test_solver_exception_does_not_invent_an_infeasible_diagnosis(monkeypatch):
    def failed(*args, **kwargs):
        raise RuntimeError("numerical solver failed")

    monkeypatch.setattr(tracking, "solve_qp", failed)
    result = tracking.minimum_te_portfolio(np.full(2, 0.5), np.eye(2), on_infeasible="return")
    assert result.diagnostics.status == "solver_failed"
    assert not result.diagnostics.success
    assert np.isnan(result.weights).all()


def test_tracking_error_rejects_an_invalid_solver_candidate(monkeypatch):
    monkeypatch.setattr(tracking, "solve_qp", lambda *args, **kwargs: np.array([0.1, 0.1]))
    with pytest.raises(RuntimeError, match="violates constraints"):
        tracking.minimum_te_portfolio(np.full(2, 0.5), np.eye(2))


def test_numerical_qp_exception_uses_explicit_failure_policy(monkeypatch):
    calls = []

    def failed(problem, **kwargs):
        calls.append(kwargs)
        raise quadprog.cp.error.SolverError("Numerical failure")

    monkeypatch.setattr(quadprog.cp.Problem, "solve", failed)
    result = tracking.minimum_te_portfolio(np.full(2, 0.5), np.eye(2), on_infeasible="return")
    assert calls == [
        {"solver": quadprog.cp.OSQP, "eps_abs": 1e-8, "eps_rel": 1e-8},
        {"solver": quadprog.cp.CLARABEL},
    ]
    assert result.diagnostics.status == "solver_failed"
    assert "Numerical failure" in result.diagnostics.message
    assert not result.diagnostics.success
    assert np.isnan(result.weights).all()


def _mixed_norm_problem(**kwargs):
    return tracking.solve_mixed_norm_te_portfolio(
        np.array([0.35, 0.15, 0.20, 0.30]),
        np.array([117.0, 284.0, 162.5, 359.0]),
        np.array([3.0, 5.0, 2.0, 6.0]),
        np.array([100.0, 150.0, 200.0, 250.0]),
        np.array([1, 1, 2, 2]),
        varphi_as=100.0,
        varphi_md=25.0,
        varphi_dts=1.0,
        **kwargs,
    )


def test_infeasible_mixed_norm_lp_raises_a_deliberate_error():
    with pytest.raises(RuntimeError, match="mixed-norm LP failed.*status=2"):
        _mixed_norm_problem(reduction=1.0)


def test_mixed_norm_primary_solution_survives_failed_diagnostic_solver(monkeypatch):
    def failed(fun, x0, **kwargs):
        return OptimizeResult(
            x=np.asarray(x0), success=False, status=9, message="Iteration limit reached"
        )

    monkeypatch.setattr(tracking, "minimize", failed)
    result = _mixed_norm_problem(reduction=0.2)
    assert np.allclose(result.weights, [0.47339635, 0, 0.33301823, 0.19358542], atol=1e-7)
    assert result.diagnostics_lp.success and result.diagnostics_lp.feasible
    assert not result.diagnostics_slsqp.success
    assert not result.diagnostics_slsqp.feasible
    assert np.isnan(result.weights_slsqp).all()
    assert np.isnan(result.objective_gap)
    assert result.weights is result.weights_lp
    assert result.metrics is result.metrics_lp


def test_mixed_norm_rejects_converged_but_infeasible_diagnostic_candidate(monkeypatch):
    monkeypatch.setattr(
        tracking,
        "minimize",
        lambda fun, x0, **kwargs: OptimizeResult(
            x=np.asarray(x0), success=True, status=0, message="Converged"
        ),
    )
    result = _mixed_norm_problem(reduction=0.2)
    assert result.diagnostics_lp.success
    assert not result.diagnostics_slsqp.success
    assert not result.diagnostics_slsqp.feasible
    assert result.diagnostics_slsqp.inequality_slack[0] < 0
    assert np.isnan(result.weights_slsqp).all()


def test_mixed_norm_diagnostic_failure_cannot_mask_lp_failure(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("SLSQP should not run after an authoritative LP failure")

    monkeypatch.setattr(tracking, "minimize", unexpected)
    monkeypatch.setattr(
        tracking,
        "linprog",
        lambda *args, **kwargs: OptimizeResult(
            success=False, status=4, message="Numerical failure", x=None
        ),
    )
    with pytest.raises(RuntimeError, match="Numerical failure"):
        _mixed_norm_problem(reduction=0.2)


@pytest.mark.parametrize("outcome", ["exception", "no_candidate"])
def test_mixed_norm_lp_survives_missing_diagnostic_candidate(monkeypatch, outcome):
    def failed(*args, **kwargs):
        if outcome == "exception":
            raise RuntimeError("SLSQP stopped")
        return OptimizeResult(x=None, success=False, status=9, message="No candidate")

    monkeypatch.setattr(tracking, "minimize", failed)
    result = _mixed_norm_problem(reduction=0.2)
    assert result.diagnostics_lp.success
    assert not result.diagnostics_slsqp.success
    assert np.isfinite(result.weights).all()
    assert np.isnan(result.weights_slsqp).all()

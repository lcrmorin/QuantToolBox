"""Repeated QPs must preserve semantics and never expose stale successful results."""

import cvxpy as cp
import numpy as np
import pytest

from quanttoolbox.optim.quadprog import ReusableQP, solve_qp


def test_repeated_unconstrained_matches_linear_system_and_copies_results():
    q = np.array([[3.0, 0.4], [0.4, 2.0]])
    problem = ReusableQP(q)
    first = problem.solve(np.array([1.0, 2.0]))
    saved = first.copy()
    for r in (np.array([-2.0, 3.0]), np.zeros(2), np.array([4.0, -1.0])):
        result = problem.solve(r)
        np.testing.assert_allclose(result, np.linalg.solve(q, r), atol=1e-7)
        assert problem.last_info.status == "optimal"
        assert problem.last_info.max_constraint_violation == 0
    np.testing.assert_array_equal(first, saved)
    first[:] = 99
    np.testing.assert_allclose(problem.solve(np.zeros(2)), 0, atol=1e-7)


@pytest.mark.parametrize("warm_start", [True, False])
def test_rhs_and_bounds_update_matches_independent_clarabel(warm_start):
    q = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.5]])
    a = np.ones((1, 3))
    c = np.array([[0.5, 1.0, 2.0]])
    problem = ReusableQP(q, a_eq=a, b_eq=np.ones(1), c_ineq=c, d_ineq=np.array([1.1]), lb=0, ub=1)
    for r, budget, cap, lower, upper in (
        ([0.1, 0.2, 0.3], 1.0, 1.1, 0.0, 1.0),
        ([0.3, 0.1, 0.2], 0.8, 0.85, 0.02, 0.7),
        ([0.0, 0.5, 0.2], 1.1, 1.0, 0.05, 0.8),
    ):
        r = np.array(r)
        result = problem.solve(
            r,
            b_eq=np.array([budget]),
            d_ineq=np.array([cap]),
            lb=lower,
            ub=upper,
            warm_start=warm_start,
        )
        x = cp.Variable(3)
        reference = cp.Problem(
            cp.Minimize(0.5 * cp.quad_form(x, q) - r @ x),
            [a @ x == budget, c @ x <= cap, x >= lower, x <= upper],
        )
        reference.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
        np.testing.assert_allclose(result, x.value, atol=2e-6)
        assert abs(a @ result - budget).max() < 1e-7
        assert (c @ result <= cap + 1e-7).all()
        assert (result >= lower - 1e-7).all() and (result <= upper + 1e-7).all()
        assert abs(problem.last_info.objective_value - reference.value) < 1e-8


def test_omitted_overrides_restore_constructor_defaults():
    problem = ReusableQP(np.eye(2), default_budget_constraint=True, lb=0, ub=1)
    np.testing.assert_allclose(
        problem.solve(np.zeros(2), b_eq=np.array([0.6]), ub=0.4), [0.3, 0.3], atol=1e-7
    )
    np.testing.assert_allclose(problem.solve(np.array([2.0, 0.0])), [1.0, 0.0], atol=1e-7)


@pytest.mark.parametrize("ridge", [0.2, np.array([0.2, 0.5]), np.array([[0.3, 0.1], [0.1, 0.4]])])
def test_fixed_penalties_and_turnover_match_one_off(ridge):
    kwargs = dict(
        default_budget_constraint=True,
        lb=0,
        ub=1,
        ridge_penalty=(ridge, np.array([0.4, 0.6])),
        lasso_penalty=(np.array([0.1, 0.2]), np.array([0.6, 0.4])),
        turnover=(np.array([0.5, 0.5]), 0.4),
    )
    problem = ReusableQP(np.eye(2), **kwargs)
    for r in (np.array([0.2, -0.5]), np.array([-1.0, 0.2])):
        actual = problem.solve(r)
        expected = solve_qp(np.eye(2), r, **kwargs)
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        assert np.abs(actual - 0.5).sum() <= 0.4 + 1e-7


def test_fixed_inputs_are_owned_copies():
    q, a, b = np.eye(2), np.ones((1, 2)), np.ones(1)
    lower, upper = np.zeros(2), np.ones(2)
    gamma, target = np.array([0.1, 0.1]), np.array([0.5, 0.5])
    initial = np.array([0.5, 0.5])
    problem = ReusableQP(
        q,
        a_eq=a,
        b_eq=b,
        lb=lower,
        ub=upper,
        lasso_penalty=(gamma, target),
        turnover=(initial, 0.5),
    )
    r = np.array([0.2, 0.4])
    expected = problem.solve(r)
    for value in (q, a, b, lower, upper, gamma, target, initial):
        value[:] = 99
    np.testing.assert_allclose(problem.solve(r), expected, atol=1e-7)
    assert not problem._q.flags.writeable


def test_infeasible_update_then_success_does_not_return_stale_solution():
    problem = ReusableQP(np.eye(2), default_budget_constraint=True, lb=0, ub=1)
    problem.solve(np.zeros(2))
    with pytest.raises(RuntimeError, match="infeasible"):
        problem.solve(np.zeros(2), b_eq=np.array([3.0]))
    assert problem.last_info.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE)
    assert problem.last_info.objective_value is None
    assert problem._x.value is None
    np.testing.assert_allclose(problem.solve(np.array([0.4, 0.0])), [0.7, 0.3], atol=1e-7)


def test_unbounded_then_success():
    problem = ReusableQP(np.zeros((1, 1)), lb=0)
    with pytest.raises(RuntimeError, match="unbounded"):
        problem.solve(np.ones(1))
    np.testing.assert_allclose(problem.solve(-np.ones(1)), 0, atol=1e-7)


@pytest.mark.parametrize(
    "override, message",
    [
        ({"b_eq": np.ones(2)}, "shape"),
        ({"b_eq": np.array([np.nan])}, "finite"),
        ({"d_ineq": np.ones(1)}, "cannot be added"),
        ({"lb": -np.inf}, "finite-bound positions"),
        ({"lb": 2.0}, "must not exceed"),
        ({"ub": np.ones(3)}, "length"),
        ({"ub": np.nan}, "NaN"),
    ],
)
def test_invalid_updates_leave_defaults_usable(override, message):
    problem = ReusableQP(np.eye(2), default_budget_constraint=True, lb=0, ub=1)
    problem.solve(np.zeros(2))
    with pytest.raises(ValueError, match=message):
        problem.solve(np.ones(2), **override)
    assert problem.last_info is None
    np.testing.assert_allclose(problem.solve(np.zeros(2)), [0.5, 0.5], atol=1e-7)


def test_invalid_r_and_new_bounds_are_rejected():
    problem = ReusableQP(np.eye(2))
    for r in (np.ones(3), np.array([np.inf, 0.0]), np.ones((2, 1))):
        with pytest.raises(ValueError):
            problem.solve(r)
    with pytest.raises(ValueError, match="finite-bound positions"):
        problem.solve(np.zeros(2), lb=0)


def test_mixed_finite_and_infinite_bounds():
    problem = ReusableQP(np.eye(2), lb=np.array([-np.inf, 0]), ub=np.array([1, np.inf]))
    np.testing.assert_allclose(problem.solve(np.array([3.0, -2.0])), [1, 0], atol=1e-7)
    np.testing.assert_allclose(
        problem.solve(
            np.array([3.0, -2.0]), lb=np.array([-np.inf, -1.0]), ub=np.array([2.0, np.inf])
        ),
        [2, -1],
        atol=1e-7,
    )


def test_solver_exception_uses_fallback_without_stale_candidate(monkeypatch):
    problem = ReusableQP(np.eye(2), default_budget_constraint=True)
    problem.solve(np.zeros(2))
    original = cp.Problem.solve

    def fail_osqp(self, **kwargs):
        if kwargs["solver"] == cp.OSQP:
            raise cp.error.SolverError("forced OSQP failure")
        return original(self, **kwargs)

    monkeypatch.setattr(cp.Problem, "solve", fail_osqp)
    np.testing.assert_allclose(problem.solve(np.array([0.4, 0.0])), [0.7, 0.3], atol=1e-7)
    assert problem.last_info.solver == "CLARABEL"


def test_optimal_status_with_infeasible_candidate_triggers_fallback(monkeypatch):
    problem = ReusableQP(np.eye(2), default_budget_constraint=True)
    original = cp.Problem.solve

    def bad_osqp_candidate(self, **kwargs):
        result = original(self, **kwargs)
        if kwargs["solver"] == cp.OSQP:
            problem._x.value = np.array([10.0, 10.0])
        return result

    monkeypatch.setattr(cp.Problem, "solve", bad_osqp_candidate)
    np.testing.assert_allclose(problem.solve(np.zeros(2)), [0.5, 0.5], atol=1e-7)
    assert problem.last_info.solver == "CLARABEL"


def test_all_solver_exceptions_raise_and_next_call_recovers(monkeypatch):
    problem = ReusableQP(np.eye(2))
    problem.solve(np.ones(2))

    def failed(*args, **kwargs):
        raise cp.error.SolverError("forced failure")

    with monkeypatch.context() as context:
        context.setattr(cp.Problem, "solve", failed)
        with pytest.raises(RuntimeError, match="forced failure"):
            problem.solve(np.zeros(2))
    assert problem.last_info.status == "solver_error"
    assert problem._x.value is None
    np.testing.assert_allclose(problem.solve(np.zeros(2)), 0, atol=1e-7)


@pytest.mark.parametrize(
    "q, kwargs, message",
    [
        (np.ones(2), {}, "square"),
        (np.array([[1.0, 0.5], [0, 1.0]]), {}, "symmetric"),
        (np.diag([-1.0, 1.0]), {}, "positive semidefinite"),
        (np.eye(2), {"b_eq": np.ones(1)}, "supplied together"),
        (np.eye(2), {"a_eq": np.ones((1, 3)), "b_eq": np.ones(1)}, "columns"),
        (np.eye(2), {"ridge_penalty": (-1.0, np.zeros(2))}, "nonnegative"),
        (
            np.eye(2),
            {"ridge_penalty": (np.diag([1.0, -1.0]), np.zeros(2))},
            "positive semidefinite",
        ),
        (np.eye(2), {"lasso_penalty": (np.eye(2), np.zeros(2))}, "scalar or a vector"),
        (np.eye(2), {"turnover": (np.zeros(2), -0.1)}, "turnover budget"),
        (np.eye(2), {"lb": np.inf}, "wrong direction"),
        (np.eye(2), {"feasibility_tol": 0}, "positive"),
    ],
)
def test_invalid_construction(q, kwargs, message):
    with pytest.raises(ValueError, match=message):
        ReusableQP(q, **kwargs)


@pytest.mark.parametrize("diagonal", [[-5e-11, 1.0], [-1.0, 1e12], [-1e-20, 1e-20]])
@pytest.mark.parametrize("matrix_role", ["objective", "ridge"])
def test_indefinite_matrices_are_not_declared_convex(diagonal, matrix_role):
    # Each objective is unbounded below along its first coordinate. A loose
    # absolute/relative threshold followed by psd_wrap used to accept these.
    matrix = np.diag(diagonal)
    with pytest.raises(ValueError, match="positive semidefinite"):
        if matrix_role == "objective":
            ReusableQP(matrix)
        else:
            ReusableQP(np.zeros((2, 2)), ridge_penalty=(matrix, np.zeros(2)))


def test_machine_scale_negative_eigenvalue_is_projected_not_passed_through():
    problem = ReusableQP(np.diag([-1e-16, 1.0]), lb=0, ub=1)
    assert problem._q[0, 0] == 0
    np.testing.assert_allclose(problem.solve(np.array([1.0, 0.3])), [1.0, 0.3], atol=1e-7)

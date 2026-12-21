"""Independent feasibility and nearest-point checks for the Dykstra routines."""

import cvxpy as cp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from quanttoolbox.config import ProximalConfig
from quanttoolbox.optim.projection import projection_box_l2
from quanttoolbox.optim.proximal import (
    proximal_equality,
    proximal_inequality,
    proximal_linear_constraints,
    proximal_turnover,
)
from quanttoolbox.portfolio.risk_budgeting import solve_constrained


def _reference(
    v, a=None, b=None, c=None, d=None, lower=None, upper=None, center=None, radius=None, norm=1
):
    """Solve the nearest-point problem independently as a convex program."""
    x = cp.Variable(len(v))
    constraints = []
    if a is not None:
        constraints.append(a @ x == b)
    if c is not None:
        constraints.append(c @ x <= d)
    if lower is not None:
        constraints.append(x >= lower)
    if upper is not None:
        constraints.append(x <= upper)
    if radius is not None:
        constraints.append(cp.norm(x - center, norm) <= radius)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(x - v)), constraints)
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    assert problem.status == cp.OPTIMAL
    return x.value


@pytest.mark.parametrize("v", [[2.0, -1.0, 2.0], [100.0, -100.0, 100.0]])
def test_symmetric_plateau_reaches_analytic_simplex_projection(v):
    x, status = proximal_linear_constraints(np.array(v), a_eq=[[1, 1, 1]], b_eq=[1], lb=0, ub=1)
    assert status == 0
    assert_allclose(x, [0.5, 0.0, 0.5], atol=2e-9, rtol=0)
    assert abs(x.sum() - 1) < 2e-9


@pytest.mark.parametrize("seed", [8, 17, 26, 37])
def test_mixed_constraints_match_independent_nearest_point(seed):
    rng = np.random.default_rng(seed)
    feasible = np.array([0.2, 0.3, 0.5])
    a = np.ones((1, 3))
    b = np.ones(1)
    c = rng.normal(size=(4, 3))
    d = c @ feasible + 0.2
    v = rng.normal(size=3) * 2
    expected = _reference(v, a, b, c, d, 0.0, 0.7)
    x, status = proximal_linear_constraints(v, a, b, c, d, 0.0, 0.7, ProximalConfig(max_iters=5000))
    assert status == 0
    assert_allclose(x, expected, atol=2e-7, rtol=0)
    assert np.max(c @ x - d) < 2e-9
    assert abs(x.sum() - 1) < 2e-9
    assert abs(np.sum((x - v) ** 2) - np.sum((expected - v) ** 2)) < 2e-8


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_halfspace_projection_is_invariant_to_constraint_units(scale):
    c = scale * np.array([[1.0, 1.0], [0.0, -1.0]])
    d = scale * np.array([1.0, 0.0])
    x, status = proximal_inequality(np.array([2.0, 2.0]), c, d)
    assert status == 0
    assert_allclose(x, [0.5, 0.5], atol=1e-10, rtol=0)


def test_redundant_zero_halfspace_has_no_effect():
    x, status = proximal_inequality(np.array([2.0, 2.0]), [[0, 0], [1, 1]], [0, 1])
    assert status == 0
    assert_allclose(x, [0.5, 0.5], atol=1e-10)


@pytest.mark.parametrize(
    "constraints",
    [
        {"c_ineq": [[0, 0]], "d_ineq": [-1]},
        {"c_ineq": [[1, 0], [-1, 0]], "d_ineq": [0, -1]},
        {"a_eq": [[1, 1]], "b_eq": [-1], "lb": 0},
        {"a_eq": [[1, 0], [1, 0]], "b_eq": [0, 1]},
    ],
)
def test_infeasible_intersection_never_reports_success(constraints):
    x, status = proximal_linear_constraints(np.array([2.0, 2.0]), **constraints)
    assert status == -1
    assert np.all(np.isfinite(x))


def test_inconsistent_affine_projection_reports_failure():
    _, status = proximal_equality(np.array([1.0, 1.0]), [[1, 0], [1, 0]], [0, 1])
    assert status == -1


def test_near_parallel_halfspaces_report_exhaustion():
    c = np.array([[1.0, 0.0], [-1.0, 1e-3]])
    x, status = proximal_inequality(np.ones(2), c, np.zeros(2), ProximalConfig(max_iters=5))
    assert status == -1
    assert np.max(c @ x) > 1e-5


@pytest.mark.parametrize(
    "lower,upper,expected", [(None, 1.0, [1.0, -2.0]), (0.0, None, [3.0, 0.0])]
)
def test_one_sided_box_projection(lower, upper, expected):
    x, status = proximal_linear_constraints(np.array([3.0, -2.0]), lb=lower, ub=upper)
    assert status == 0
    assert_allclose(x, expected)


@pytest.mark.parametrize("radius", [0.0, 0.4])
def test_turnover_projection_matches_independent_reference(radius):
    v = np.array([2.0, -1.0, 2.0])
    center = np.array([0.2, 0.3, 0.5])
    a = np.ones((1, 3))
    b = np.ones(1)
    expected = (
        center
        if radius == 0
        else _reference(v, a, b, lower=0, upper=0.8, center=center, radius=radius)
    )
    x, status = proximal_turnover(v, a, b, None, None, 0.0, 0.8, center, radius)
    assert status == 0
    assert_allclose(x, expected, atol=2e-8, rtol=0)
    assert abs(x.sum() - 1) < 2e-9
    assert np.sum(np.abs(x - center)) <= radius + 2e-9


def test_turnover_keeps_upper_only_bound():
    v = np.array([3.0, -2.0])
    x, status = proximal_turnover(v, None, None, None, None, None, 1.0, np.zeros(2), 10.0)
    assert status == 0
    assert_allclose(x, [1.0, -2.0])


def test_incompatible_zero_turnover_and_budget_reports_failure():
    _, status = proximal_turnover(np.ones(2), [[1, 1]], [1], None, None, 0, 1, np.zeros(2), 0.0)
    assert status == -1


@pytest.mark.parametrize("center,radius", [([0.0, 0.0], 0.8), ([0.8, 0.1], 0.3), ([0.2, 0.3], 0.0)])
def test_box_l2_matches_independent_nearest_point(center, radius):
    center = np.array(center)
    v = np.array([3.0, -2.0])
    expected = (
        center
        if radius == 0
        else _reference(v, lower=0, upper=1, center=center, radius=radius, norm=2)
    )
    x, status = projection_box_l2(v, 0.0, 1.0, center, radius, ProximalConfig(max_iters=5000))
    assert status == 1  # Historical success code for this API.
    assert_allclose(x, expected, atol=2e-6, rtol=0)
    assert np.all(x >= -2e-9) and np.all(x <= 1 + 2e-9)
    assert np.linalg.norm(x - center) <= radius + 2e-9
    assert abs(np.sum((x - v) ** 2) - np.sum((expected - v) ** 2)) < 2e-8


def test_disjoint_box_l2_reports_failure():
    _, status = projection_box_l2(np.array([3.0, 3.0]), 0.0, 1.0, np.array([2.0, 2.0]), 0.1)
    assert status == -1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"a_eq": [[1, 1]]},
        {"c_ineq": [[1, 1]], "d_ineq": [np.nan]},
        {"c_ineq": [[1, 1, 1]], "d_ineq": [1]},
        {"lb": 2.0, "ub": 1.0},
        {"lb": np.nan},
        {"config_kwargs": {"max_iters": 0}},
        {"config_kwargs": {"max_iters": 1.5}},
        {"config_kwargs": {"tol": 0.0}},
        {"config_kwargs": {"tol": np.nan}},
    ],
)
def test_invalid_projection_problem_is_rejected(kwargs):
    kwargs = dict(kwargs)
    with pytest.raises(ValueError):
        if "config_kwargs" in kwargs:
            kwargs["config"] = ProximalConfig(**kwargs.pop("config_kwargs"))
        proximal_linear_constraints(np.ones(2), **kwargs)


@pytest.mark.parametrize("radius", [-1.0, np.nan, np.inf])
def test_invalid_ball_radii_are_rejected(radius):
    with pytest.raises(ValueError):
        projection_box_l2(np.ones(2), 0, 1, np.zeros(2), radius)
    with pytest.raises(ValueError):
        proximal_turnover(np.ones(2), None, None, None, None, 0, 1, np.zeros(2), radius)


def test_risk_budgeting_propagates_inconsistent_projection_failure():
    result = solve_constrained(
        np.diag([0.04, 0.09]),
        a_eq=np.array([[1, 0], [1, 0]]),
        b_eq=np.array([0.2, 0.3]),
        x_minus=0,
        x_plus=1,
    )
    assert not result.converged
    assert np.all(np.isnan(result.weights))
    assert np.isnan(result.risk)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_box_l2_projection_handles_norm_underflow_and_overflow(scale):
    x, status = projection_box_l2(np.array([3.0, 4.0]) * scale, -np.inf, np.inf, np.zeros(2), scale)
    assert status == 1
    assert_allclose(x, np.array([0.6, 0.8]) * scale, rtol=2e-15, atol=0)

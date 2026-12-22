import numpy as np
import pytest
from numpy.testing import assert_allclose

from quanttoolbox.optim.l1_minimize import solve_l1_linear_program


def test_rectangular_operator_with_duration_and_carbon_constraints():
    import cvxpy as cp

    b = np.array([0.3, 0.4, 0.3])
    duration = np.array([1.0, 2.0, 4.0])
    carbon = np.array([10.0, 2.0, 1.0])
    operator = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
    a_eq = np.vstack([np.ones(3), duration])
    rhs = a_eq @ b
    result = solve_l1_linear_program(
        b, [0.5, 0.2], [None, operator], a_eq=a_eq, b_eq=rhs, a_ub=carbon[None], b_ub=[3.5]
    )
    assert result.success
    x = cp.Variable(3)
    objective = 0.5 * cp.norm1(x - b) + 0.2 * cp.norm1(operator @ (x - b))
    problem = cp.Problem(
        cp.Minimize(objective), [a_eq @ x == rhs, carbon @ x <= 3.5, x >= 0, x <= 1]
    )
    problem.solve(solver="CLARABEL")
    assert_allclose(result.fun, problem.value, atol=1e-7)
    assert_allclose(a_eq @ result.x, rhs, atol=1e-8)
    assert carbon @ result.x <= 3.5 + 1e-8


def test_simple_projection_and_infeasible_target():
    result = solve_l1_linear_program([0, 0], [1], [None], a_eq=[[1, 1]], b_eq=[1], ub=[0.3, 1])
    assert result.success and result.fun == pytest.approx(1)
    assert result.x.shape == (2,)
    failed = solve_l1_linear_program([0, 0], [1], [None], a_eq=[[1, 1]], b_eq=[3])
    assert not failed.success and failed.status == 2 and failed.x is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weights": [-1]},
        {"operators": [np.ones((2, 3))]},
        {"a_eq": [[1, 1]]},
        {"a_ub": [[1, 1]], "b_ub": [np.nan]},
        {"lb": 2, "ub": 1},
        {"reference": [np.nan, 0]},
    ],
)
def test_invalid_l1_inputs(kwargs):
    args = dict(reference=[0, 0], weights=[1], operators=[None])
    args.update(kwargs)
    with pytest.raises(ValueError):
        solve_l1_linear_program(**args)


def test_zero_weight_and_unbounded_box_are_allowed():
    result = solve_l1_linear_program([2], [0], [None], lb=-np.inf, ub=np.inf)
    assert result.success and result.fun == 0

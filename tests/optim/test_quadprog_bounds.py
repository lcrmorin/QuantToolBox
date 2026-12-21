"""Regression tests for box constraints with either bound omitted."""

import numpy as np
import pytest

from quanttoolbox.optim.quadprog import qp_bc_ccd


@pytest.mark.parametrize(
    "lower, upper, expected",
    [
        (None, None, [-2.0, 3.0]),
        (0.0, None, [0.0, 3.0]),
        (None, 1.0, [-2.0, 1.0]),
        (0.0, 1.0, [0.0, 1.0]),
        (np.array([-1.0, 0.0]), None, [-1.0, 3.0]),
        (None, np.array([0.0, 2.0]), [-2.0, 2.0]),
    ],
)
def test_ccd_handles_each_bound_independently(lower, upper, expected):
    # With a diagonal positive-definite Q, clipping is the analytical solution.
    weights, path = qp_bc_ccd(
        np.diag([2.0, 4.0]), np.array([-4.0, 12.0]), x_minus=lower, x_plus=upper, n_iters=10
    )
    assert np.allclose(weights, expected)
    if lower is not None:
        assert (path >= lower).all()
    if upper is not None:
        assert (path <= upper).all()


@pytest.mark.parametrize("lower, upper", [(2.0, 1.0), (np.nan, 1.0), (0.0, np.nan)])
def test_ccd_rejects_invalid_box(lower, upper):
    with pytest.raises(ValueError, match="Box bounds"):
        qp_bc_ccd(np.eye(2), np.ones(2), x_minus=lower, x_plus=upper)

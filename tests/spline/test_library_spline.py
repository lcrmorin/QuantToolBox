"""Verify delegation against the variational equations, not the delegated API."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quanttoolbox.spline.spline import (
    evaluate_spline,
    fit_smoothing_spline,
    integrate_spline,
    invert_spline,
)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 15])
@pytest.mark.parametrize("p", [0, 0.01, 0.5, 0.99, 1])
def test_smoothing_matches_independent_variational_knot_values(n, p):
    rng = np.random.default_rng(16)
    x = np.cumsum(rng.uniform(0.2, 1, n))
    y = rng.normal(size=n)
    weights = rng.uniform(0.3, 3, n)
    weights /= weights.mean()
    fit = fit_smoothing_spline(x, y, weights, p=p)
    if p == 0 or n == 2:
        design = np.column_stack([np.ones(n), x])
        beta = np.linalg.lstsq(
            design * np.sqrt(weights[:, None]), y * np.sqrt(weights), rcond=None
        )[0]
        expected = design @ beta
    else:
        h = np.diff(x)
        second_difference = np.zeros((n - 2, n))
        for i in range(n - 2):
            second_difference[i, i : i + 3] = [1 / h[i], -1 / h[i] - 1 / h[i + 1], 1 / h[i + 1]]
        roughness = np.diag((h[:-1] + h[1:]) / 3)
        roughness += np.diag(h[1:-1] / 6, 1) + np.diag(h[1:-1] / 6, -1)
        system = (1 - p) * (second_difference / weights) @ second_difference.T + p * roughness
        curvature = np.linalg.solve(system, second_difference @ y)
        expected = y - (1 - p) / weights * (second_difference.T @ curvature)
    assert_allclose(evaluate_spline(fit, x), expected, atol=2e-10)
    assert_allclose(fit.c2[[0, -1]], 0, atol=1e-12)
    assert_allclose(fit.c0, fit_smoothing_spline(x, y, weights * 10, p=p).c0, atol=1e-11)


def test_linear_extrapolation_integration_and_inversion_survive_delegation():
    x = np.linspace(0, 4, 12)
    fit = fit_smoothing_spline(x, 2 + 3 * x, p=0.6)
    grid = np.linspace(-1, 5, 30)
    assert_allclose(evaluate_spline(fit, grid), 2 + 3 * grid, atol=1e-10)
    assert_allclose(evaluate_spline(fit, grid, order=1), 3, atol=1e-10)
    assert_allclose(integrate_spline(fit, np.array([[5.0], [-1.0]])), [48.0], atol=1e-9)
    assert_allclose(invert_spline(fit, np.array([3.0, 7.0, 11.0])), [1 / 3, 5 / 3, 3], atol=1e-6)


@pytest.mark.parametrize(
    "kwargs", [{"p": -0.1}, {"p": 1.1}, {"p": np.nan}, {"w": [1, 0, 1]}, {"w": [1, np.inf, 1]}]
)
def test_invalid_smoothing_inputs_fail_explicitly(kwargs):
    with pytest.raises(ValueError):
        fit_smoothing_spline(np.arange(3.0), np.arange(3.0), **kwargs)

"""Tests for quanttoolbox.spline.spline."""

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from quanttoolbox.spline.spline import (
    evaluate_spline,
    fit_smoothing_spline,
    integrate_spline,
    invert_spline,
)


def test_interpolation_matches_data_at_knots():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([0.0, 1.0, 4.0, 9.0, 16.0, 25.0])
    spl = fit_smoothing_spline(x, y, p=1.0)
    assert np.allclose(evaluate_spline(spl, x, order=0), y, atol=1e-8)


def test_interpolation_matches_scipy_natural_cubic_spline():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.sin(x) + 0.1 * x**2
    spl = fit_smoothing_spline(x, y, p=1.0)
    sk_spl = CubicSpline(x, y, bc_type="natural")

    x_eval = np.linspace(0.1, 4.9, 20)
    assert np.allclose(evaluate_spline(spl, x_eval), sk_spl(x_eval), atol=1e-8)


def test_smoothing_reduces_noise_vs_interpolation():
    # use a fixed local seed (independent of the shared fixture) known to
    # produce noise large enough to make the smoothing benefit clear and
    # robust, rather than depending on the shared fixture's specific draw.
    local_rng = np.random.default_rng(0)
    n = 30
    x = np.sort(local_rng.uniform(0, 10, n))
    y_noisy = np.sin(x) + local_rng.standard_normal(n) * 0.2

    spl_interp = fit_smoothing_spline(x, y_noisy, p=1.0)
    spl_smooth = fit_smoothing_spline(x, y_noisy, p=0.3)

    x_eval = np.linspace(1, 9, 50)
    err_interp = np.mean((evaluate_spline(spl_interp, x_eval) - np.sin(x_eval)) ** 2)
    err_smooth = np.mean((evaluate_spline(spl_smooth, x_eval) - np.sin(x_eval)) ** 2)
    assert err_smooth < err_interp


def test_rejects_non_increasing_x():
    x = np.array([0.0, 1.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 1.0, 4.0])
    with pytest.raises(ValueError):
        fit_smoothing_spline(x, y)


def test_first_derivative_of_quadratic():
    x = np.linspace(0, 5, 6)
    y = x**2
    spl = fit_smoothing_spline(x, y, p=1.0)
    deriv = evaluate_spline(spl, np.array([2.5]), order=1)
    assert np.isclose(deriv[0], 5.0, atol=0.1)


def test_second_derivative_roughly_constant_for_quadratic():
    x = np.linspace(0, 5, 20)
    y = x**2
    spl = fit_smoothing_spline(x, y, p=1.0)
    second_deriv = evaluate_spline(spl, np.linspace(1, 4, 10), order=2)
    # d^2/dx^2 (x^2) = 2 everywhere
    assert np.allclose(second_deriv, 2.0, atol=0.2)


@pytest.mark.parametrize("offset", [0.0, 1e12])
def test_integral_accumulates_across_knots_and_reverses_sign(offset):
    knots = offset + np.array([0.0, 1.0, 2.0])
    spl = fit_smoothing_spline(knots, np.ones(3), p=1)
    points = np.array([0.0, 1.0, 1.5, 2.0, 2.5, -0.5])
    np.testing.assert_allclose(evaluate_spline(spl, offset + points, order=-1), points)
    limits = offset + np.array([[2, 0, 1, 2, 1.5, 0.5], [0, 2, 1, 1, 0.5, 1.5]])
    np.testing.assert_allclose(integrate_spline(spl, limits), [2, -2, 0, 1, 1, -1])


def test_integrals_follow_cubic_segments_and_linear_tails():
    x = np.array([1.0, 2.5, 3.0, 5.0, 8.0])
    spl = fit_smoothing_spline(x, np.array([2.0, 1.0, 3.0, 4.0, -1.0]), p=0.6)
    points = np.array([-3.0, -1.0, 1.0, 1.5, 2.5, 3.0, 4.0, 5.0, 8.0, 8.5, 10.0])
    # Simpson's rule is exact on each cubic or linear piece.
    values = evaluate_spline(spl, points)
    midpoints = evaluate_spline(spl, (points[1:] + points[:-1]) / 2)
    areas = np.diff(points) * (values[:-1] + 4 * midpoints + values[1:]) / 6
    expected = np.r_[0.0, np.cumsum(areas)]
    expected -= expected[2]  # The first knot is the origin of the integral.
    np.testing.assert_allclose(evaluate_spline(spl, points, order=-1), expected, atol=1e-12)
    limits = np.vstack([points, np.roll(points, 1)])
    np.testing.assert_allclose(integrate_spline(spl, limits), expected - np.roll(expected, 1))


def test_short_interval_after_large_accumulated_area():
    knots = np.array([0.0, 1e16, 1e16 + 2])
    spl = fit_smoothing_spline(knots, np.full(3, 1.5), p=1)
    limits = np.array([[knots[2]], [knots[1]]])
    np.testing.assert_allclose(integrate_spline(spl, limits), [3.0])


def test_missing_bounds_affect_only_their_own_interval():
    spl = fit_smoothing_spline(np.arange(3.0), np.ones(3), p=1)
    limits = np.array([[np.nan, 2.0, 1.0], [1.0, 0.0, np.nan]])
    np.testing.assert_allclose(integrate_spline(spl, limits), [np.nan, 2.0, np.nan])


def test_invert_spline_recovers_x():
    x = np.linspace(0, 5, 6)
    y = x**2
    spl = fit_smoothing_spline(x, y, p=1.0)
    x_recovered = invert_spline(spl, np.array([6.25]))
    assert np.isclose(x_recovered[0], 2.5, atol=0.05)


def test_invert_spline_roundtrip():
    x = np.linspace(0, 10, 15)
    y = x + 0.1 * np.sin(x)  # monotonically increasing
    spl = fit_smoothing_spline(x, y, p=1.0)

    x_targets = np.array([2.0, 5.0, 8.0])
    y_targets = evaluate_spline(spl, x_targets, order=0)
    x_recovered = invert_spline(spl, y_targets)
    assert np.allclose(x_recovered, x_targets, atol=0.05)


@pytest.mark.parametrize("limits", [0.0, [0.0, 1.0], [[0.0, 1.0]], np.ones((2, 3, 1))])
def test_integrate_spline_rejects_bad_limits_shape(limits):
    x = np.linspace(0, 5, 6)
    y = x**2
    spl = fit_smoothing_spline(x, y, p=1.0)
    with pytest.raises(ValueError, match="limits must have shape"):
        integrate_spline(spl, limits)

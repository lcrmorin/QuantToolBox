"""Tests for quanttoolbox.sustainable_finance.carbon."""

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid

from quanttoolbox.sustainable_finance.carbon import (
    carbon_budget,
    carbon_budget_compound_reduction,
    carbon_budget_linear,
    carbon_budget_piecewise,
)


def test_carbon_budget_linear_matches_numerical_integral():
    t0, t, beta0, beta1 = 2020.0, 2030.0, 5.0, 0.2

    expected, _ = quad(lambda s: beta0 + beta1 * s, t0, t)
    assert np.isclose(carbon_budget_linear(t0, t, beta0, beta1), expected)


def test_carbon_budget_linear_zero_slope_is_rectangle():
    assert np.isclose(carbon_budget_linear(0.0, 10.0, 5.0, 0.0), 50.0)


def test_carbon_budget_method1_linear_rate_matches_numerical_integral():
    t0, t, ce_t0, r = 2020.0, 2030.0, 40.0, 0.5

    def ce(s):
        return ce_t0 - r * (s - t0)

    expected, _ = quad(ce, t0, t)
    assert np.isclose(carbon_budget(t0, t, ce_t0, r, method=1), expected)


def test_carbon_budget_method2_compound_rate_matches_numerical_integral():
    t0, t, ce_t0, r = 2020.0, 2030.0, 40.0, 0.05

    def ce(s):
        return ce_t0 * (1.0 - r) ** (s - t0)

    expected, _ = quad(ce, t0, t)
    assert np.isclose(carbon_budget(t0, t, ce_t0, r, method=2), expected)


def test_carbon_budget_method3_growth_rate_matches_numerical_integral():
    t0, t, ce_t0, r = 2020.0, 2030.0, 40.0, 0.03

    def ce(s):
        return ce_t0 * np.exp(-r * (s - t0))

    expected, _ = quad(ce, t0, t)
    assert np.isclose(carbon_budget(t0, t, ce_t0, r, method=3), expected)


@pytest.mark.parametrize("method", [1, 2, 3])
def test_constant_emissions_integrate_to_rectangle(method):
    with np.errstate(all="raise"):
        assert carbon_budget(2020, 2030, 36, 0, method) == 360
        assert carbon_budget(2020, 2020, 36, 0, method) == 0


@pytest.mark.parametrize("method", [2, 3])
@pytest.mark.parametrize("rate", [-0.03, -1e-14, 1e-14, 1e-19])
def test_small_rates_and_growth_against_quadrature(method, rate):
    def flow(years):
        return 36 * ((1 - rate) ** years if method == 2 else np.exp(-rate * years))

    expected, _ = quad(flow, 0, 10)
    assert carbon_budget(2020, 2030, 36, rate, method) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("method, rate", [(7, 0), (2, 1), (2, 1.01), (3, np.nan)])
def test_invalid_budget_conventions_raise(method, rate):
    with pytest.raises(ValueError):
        carbon_budget(2020, 2030, 36, rate, method)


def test_carbon_budget_linear_reduction_is_special_case_of_carbon_budget():
    # carbon_budget_linear_reduction.m (not ported separately) is the
    # method=1 branch of carbon_budget_Reduction.m under r = reduction * ce_t0.
    t0, t, ce_t0, reduction = 2020.0, 2025.0, 100.0, 0.02
    r = reduction * ce_t0
    dt = t - t0

    direct = dt * ce_t0 - 0.5 * dt**2 * reduction * ce_t0
    via_carbon_budget = carbon_budget(t0, t, ce_t0, r=r, method=1)
    assert np.isclose(direct, via_carbon_budget)


def test_carbon_budget_piecewise_matches_numerical_integral_of_interpolant():
    t_k = np.array([2020.0, 2025.0, 2030.0, 2040.0])
    ce_k = np.array([40.0, 30.0, 20.0, 5.0])
    t0, t = 2022.0, 2035.0

    def ce(s):
        return float(np.interp(s, t_k, ce_k))

    expected, _ = quad(ce, t0, t)
    result = carbon_budget_piecewise(t0, t, t_k, ce_k)
    assert np.isclose(result, expected, rtol=1e-6)


def test_carbon_budget_piecewise_full_range_matches_trapezoid_rule():
    t_k = np.array([0.0, 1.0, 2.0, 3.0])
    ce_k = np.array([10.0, 8.0, 6.0, 6.0])

    result = carbon_budget_piecewise(0.0, 3.0, t_k, ce_k)
    expected = trapezoid(ce_k, t_k)
    assert np.isclose(result, expected)


def test_carbon_budget_compound_reduction_without_gdp_matches_numerical_integral():
    t0, t, delta_r, r_minus, ce_t0 = 2020.0, 2030.0, 0.04, 0.1, 50.0

    def ce(s):
        return (1.0 - r_minus) * ce_t0 * (1.0 - delta_r) ** (s - t0)

    expected, _ = quad(ce, t0, t)
    result = carbon_budget_compound_reduction(t0, t, delta_r, r_minus, ce_t0)
    assert np.isclose(result, expected)


def test_carbon_budget_compound_reduction_with_gdp_matches_numerical_integral():
    t0, t, delta_r, r_minus, ce_t0, g_y = 2020.0, 2030.0, 0.04, 0.1, 50.0, 0.02

    def ce(s):
        return (1.0 - r_minus) * ce_t0 * (1.0 + g_y) ** (s - t0) * (1.0 - delta_r) ** (s - t0)

    expected, _ = quad(ce, t0, t)
    result = carbon_budget_compound_reduction(t0, t, delta_r, r_minus, ce_t0, g_y=g_y)
    assert np.isclose(result, expected)


def test_carbon_budget_compound_reduction_discrete_matches_direct_year_by_year_sum():
    t0, t, delta_r, r_minus, ce_t0 = 2020, 2050, 0.05, 0.2, 36.0

    years = np.arange(t0, t + 1)
    expected = np.sum(ce_t0 * (1.0 - r_minus) * (1.0 - delta_r) ** (years - t0))
    result = carbon_budget_compound_reduction(t0, t, delta_r, r_minus, ce_t0, discrete=True)
    assert np.isclose(result, expected)


def test_carbon_budget_compound_reduction_discrete_with_gdp_matches_direct_year_by_year_sum():
    t0, t, delta_r, r_minus, ce_t0, g_y = 2020, 2050, 0.07, 0.0, 100.0, 0.03

    years = np.arange(t0, t + 1)
    decay = (1.0 - delta_r) * (1.0 + g_y)
    expected = np.sum(ce_t0 * (1.0 - r_minus) * decay ** (years - t0))
    result = carbon_budget_compound_reduction(
        t0, t, delta_r, r_minus, ce_t0, g_y=g_y, discrete=True
    )
    assert np.isclose(result, expected)


def test_carbon_budget_compound_reduction_discrete_and_continuous_disagree_materially():
    # Documents the real modeling difference the discrete option exists
    # for -- these are NOT expected to be numerically close.
    t0, t, delta_r, r_minus, ce_t0 = 2020, 2050, 0.05, 0.0, 36.0
    continuous = carbon_budget_compound_reduction(t0, t, delta_r, r_minus, ce_t0)
    discrete = carbon_budget_compound_reduction(t0, t, delta_r, r_minus, ce_t0, discrete=True)
    assert abs(discrete - continuous) / abs(continuous) > 0.03

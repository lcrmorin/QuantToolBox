"""Appraisal, atmospheric responses, incidence richness and inverse budgets."""

import numpy as np
import pytest
from scipy.integrate import quad

from quanttoolbox.sustainable_finance.appraisal import project_appraisal
from quanttoolbox.sustainable_finance.atmosphere import (
    atmospheric_decay_rate,
    atmospheric_impulse_response,
    integrated_radiative_forcing,
    radiative_forcing,
)
from quanttoolbox.sustainable_finance.carbon import (
    carbon_budget_compound_reduction,
    reduction_rate_for_budget,
)
from quanttoolbox.sustainable_finance.ecology import chao2_bias_corrected


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("rate,growth", [(0, 0), (0.05, 0), (0.1, 1 / 0.9 - 1)])
def test_inverse_budget_recovers_interior_and_endpoint_rates(discrete, rate, growth):
    budget = carbon_budget_compound_reduction(2020, 2030, rate, 0.2, 100, growth, discrete)
    estimated = reduction_rate_for_budget(
        2020, 2030, budget, 100, r_minus=0.2, g_y=growth, bracket=(0, 0.1), discrete=discrete
    )
    assert estimated == pytest.approx(rate, abs=1e-11)
    if rate == 0 or growth:
        assert budget == pytest.approx(80 * (11 if discrete else 10))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_budget": 100000},
        {"bracket": (0.5, 0.1)},
        {"r_minus": 1},
        {"ce_t0": 0},
        {"t": 2020},
        {"target_budget": -1},
    ],
)
def test_inverse_budget_rejects_unattainable_or_unidentified(kwargs):
    args = dict(t0=2020, t=2030, target_budget=500, ce_t0=100)
    args.update(kwargs)
    with pytest.raises(ValueError):
        reduction_rate_for_budget(**args)


def test_discrete_years_and_model_convention():
    for discrete in (False, True):
        assert carbon_budget_compound_reduction(0, 100000, 0, 1, 100, 1, discrete) == 0
    with pytest.raises(ValueError):
        carbon_budget_compound_reduction(2020.5, 2030, 0.1, 0, 100, discrete=True)
    target = carbon_budget_compound_reduction(2020, 2030, 0.05, 0, 100, discrete=True)
    rate = reduction_rate_for_budget(2020, 2030, target, 100, discrete=False)
    assert not np.isclose(rate, 0.05)


def test_project_totals_and_unique_irr():
    costs, benefits = np.array([100, 20, 0]), np.array([0, 0, 150])
    result = project_appraisal(costs, benefits, 0.03)
    pc, pb = 100 + 20 / 1.03, 150 / 1.03**2
    assert result.present_costs == pytest.approx(pc)
    assert result.present_benefits == pytest.approx(pb)
    assert result.npv == pytest.approx(pb - pc)
    assert result.benefit_cost_ratio == pytest.approx(pb / pc)
    assert result.net_profitability_index == pytest.approx((pb - pc) / 100)
    assert result.irr_status == "unique"
    assert -100 - 20 / (1 + result.irr) + 150 / (1 + result.irr) ** 2 == pytest.approx(0, abs=1e-8)
    np.testing.assert_allclose(
        result.discounted_benefits - result.discounted_costs,
        (benefits - costs) / 1.03 ** np.arange(3),
    )


def test_multiple_absent_and_indeterminate_irr_and_zero_denominators():
    result = project_appraisal([100, 0, 132], [0, 230, 0], 0.05)
    assert result.irr_status == "multiple" and np.isnan(result.irr)
    np.testing.assert_allclose(result.irr_candidates, [0.1, 0.2], atol=1e-10)
    assert np.isfinite(result.npv)
    result = project_appraisal([0, 0], [1, 2], 0)
    assert result.irr_status == "none"
    assert np.isnan(result.benefit_cost_ratio) and np.isnan(result.net_profitability_index)
    assert project_appraisal([1, 2], [1, 2], 0).irr_status == "indeterminate"
    assert project_appraisal([100, 0], [0, 50], -0.2).irr == pytest.approx(-0.5)


@pytest.mark.parametrize(
    "c,b,r", [([], [], 0), ([1], [1, 2], 0), ([-1], [1], 0), ([1], [np.nan], 0), ([1], [2], -1)]
)
def test_appraisal_invalid(c, b, r):
    with pytest.raises(ValueError):
        project_appraisal(c, b, r)


def test_chao2_hand_cases():
    assert chao2_bias_corrected([1, 1, 2, 0], 3) == pytest.approx(10 / 3)
    assert chao2_bias_corrected([1, 1], 3) == pytest.approx(2 + 2 / 3)
    assert chao2_bias_corrected([], 3) == 0
    assert chao2_bias_corrected([0, 0], 3) == 0
    assert chao2_bias_corrected([1, 1], 1) == 2


@pytest.mark.parametrize(
    "incidences,n", [([1], 0), ([1], 1.5), ([1.2], 3), ([4], 3), ([-1], 3), ([np.nan], 3)]
)
def test_chao2_invalid(incidences, n):
    with pytest.raises(ValueError):
        chao2_bias_corrected(incidences, n)


def test_atmospheric_integrals_derivatives_and_long_horizon():
    fractions, lifetimes = [0.2, 0.3, 0.5], [np.inf, 3, 20]
    assert atmospheric_impulse_response(0, fractions, lifetimes) == pytest.approx(1)
    assert atmospheric_impulse_response(1e6, fractions, lifetimes) == pytest.approx(0.2)
    assert integrated_radiative_forcing(0, 2, fractions, lifetimes) == 0
    for horizon in [1e-8, 10, 200]:
        expected = quad(lambda t: radiative_forcing(t, 2, fractions, lifetimes), 0, horizon)[0]
        assert integrated_radiative_forcing(horizon, 2, fractions, lifetimes) == pytest.approx(
            expected, rel=1e-10
        )
        loss = quad(lambda t: atmospheric_decay_rate(t, fractions, lifetimes), 0, horizon)[0]
        assert loss == pytest.approx(
            1 - atmospheric_impulse_response(horizon, fractions, lifetimes), abs=1e-12
        )
    assert integrated_radiative_forcing([0, 10], 2, [1], [np.inf]).tolist() == [0, 20]
    assert atmospheric_impulse_response(np.zeros((2, 3)), [1], [10]).shape == (2, 3)


@pytest.mark.parametrize(
    "time,fractions,lifetimes",
    [
        (-1, [1], [10]),
        (1, [0.9], [10]),
        (1, [1], [0]),
        (1, [1], [np.nan]),
        (1, [], []),
        (1, [1], [1, 2]),
    ],
)
def test_response_invalid(time, fractions, lifetimes):
    with pytest.raises(ValueError):
        atmospheric_impulse_response(time, fractions, lifetimes)

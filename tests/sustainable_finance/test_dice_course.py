from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quanttoolbox.sustainable_finance.dice import (
    Dice2013Calibration,
    dice2013_matrices,
    simulate_dice2013,
)


def test_carbon_mass_units_and_equilibrium():
    for dt in (1, 5):
        phi, b, _, _, _ = dice2013_matrices(dt)
        assert_allclose(phi.sum(axis=0), 1)
        assert_allclose(phi @ np.array([588, 1350, 10000]), [588, 1350, 10000])
        assert_allclose(b.sum() * 44 / 12, dt)
        assert_allclose(dice2013_matrices(dt, emissions_unit="GtC")[1], b * 44 / 12)


def test_temperature_step_scales_generator_once():
    heat1 = dice2013_matrices(1)[2]
    heat5 = dice2013_matrices(5)[2]
    assert_allclose(heat1 - np.eye(2), (heat5 - np.eye(2)) / 5)


def test_independent_first_five_year_step():
    p = Dice2013Calibration()
    r = simulate_dice2013(2010, 2015, 5, lambda t: 100.0, lambda t: 0.0)
    e0 = 100 * 0.5491 + 3.3
    f0 = 3.8 * np.log(830.4 / 588) / np.log(2) + 0.25
    assert_allclose(r[0], [2010, 100, 0, e0, 830.4, 1527, 10010, f0, 0.8, 0.0068])
    c1 = 0.912 * 830.4 + (0.088 * 588 / 1350) * 1527 + 5 / (44 / 12) * e0
    t1 = 0.8 + 0.098 * (f0 - (3.8 / 2.9) * 0.8 - 0.088 * (0.8 - 0.0068))
    assert_allclose(r[1, 4], c1)
    assert_allclose(r[1, 8], t1)
    sigma1 = p.sigma0 * np.exp(p.intensity_growth * (1 + p.growth_change) ** 5 * 5)
    assert_allclose(r[1, 3], 100 * sigma1 + 3.3 * 0.8)


def test_land_decay_uses_years_and_calibration_is_explicit():
    for dt in (1, 5):
        r = simulate_dice2013(2010, 2020, dt, lambda t: 100, lambda t: 1)
        assert_allclose(r[-1, 3], 3.3 * 0.8**2)
    p = replace(Dice2013Calibration(), land_emissions=0, sigma0=0)
    r = simulate_dice2013(2010, 2015, 5, lambda t: 100, lambda t: 0, calibration=p)
    assert_allclose(r[:, 3], 0)
    assert_allclose(r[:, 4:7].sum(axis=1), sum(p.initial_carbon))


@pytest.mark.parametrize("dt", [0, -1, 6, np.nan])
def test_invalid_step(dt):
    with pytest.raises(ValueError):
        dice2013_matrices(dt)


def test_invalid_horizon_and_scenario():
    with pytest.raises(ValueError, match="integer"):
        simulate_dice2013(0, 7, 5, lambda t: 1, lambda t: 0)
    with pytest.raises(ValueError, match="abatement"):
        simulate_dice2013(0, 5, 5, lambda t: 1, lambda t: 2)

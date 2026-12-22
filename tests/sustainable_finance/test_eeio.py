"""Independent small economies and boundary contracts for EEIO."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quanttoolbox.sustainable_finance.eeio import (
    average_propagation_length,
    carbon_intensity_tiers,
    carbon_tax_incidence,
    eeio_impact,
)


def test_single_sector_geometric_supply_chain_and_multiple_destinations():
    # Half of output is used internally; demands 3+2 require output 10.
    result = eeio_impact([[5]], [[3, 2]], [10], [[4], [2]])
    assert_allclose(result["L"], [[2]])
    assert_allclose(result["x"], [10])
    assert_allclose(result["C_r"], [[2.4, 1.6], [1.2, 0.8]])
    assert_allclose(result["varpi_x"], [4, 2])
    assert_allclose(result["varpi_y"], result["varpi_x"])


def test_asymmetric_two_sector_orientation_and_aggregation():
    # A=[[0,.2],[0,0]], y=[1,5], so x=[2,5].
    z = [[0, 1], [0, 0]]
    multi = eeio_impact(z, [[1, 0], [0, 5]], [2, 5], [[6, 5]])
    single = eeio_impact(z, [1, 5], [2, 5], [[6, 5]])
    assert_allclose(multi["D_y"], [[3, 1.6]])
    assert_allclose(multi["C_r"], [[3, 8]])
    assert_allclose(single["varpi_y"], [11])
    assert_allclose(multi["C"].sum(axis=2), single["C_y"])
    assert_allclose(single["C_x"], [[6, 5]])


def test_tiers_and_mean_length_against_geometric_series():
    r = carbon_intensity_tiers([[0.5]], [2], [20], tiers=40)
    assert_allclose(r["CI_123"], [4])
    assert_allclose(r["CE_123"], [40])
    assert_allclose(r["CI_tier"][:, :3], [[1, 0.5, 0.25]])
    finite, infinite = average_propagation_length([[0.5]], [2], tiers=80)
    assert_allclose(finite, [1])
    assert_allclose(infinite, [1])
    a = [[0, 0.2], [0, 0]]
    assert_allclose(carbon_intensity_tiers(a, [3, 1])["CI_123"], [3, 1.6])
    assert_allclose(carbon_intensity_tiers(a, [3, 1], orientation="output")["CI_123"], [3.2, 1])


def test_tax_no_network_zero_full_and_partial_pass_through():
    r = carbon_tax_incidence(
        np.zeros((2, 2)),
        [10, 20],
        [20, 60],
        [5, 10],
        [0.5, 0.5],
        [2, 4],
        [0.25, 0.75],
        [[0, 0.5, 1], [0, 0.5, 1]],
    )
    assert_allclose(r["Delta_p"], [[0, 0.5, 1], [0, 1, 2]])
    assert_allclose(r["T_total"], [[10, 10, 10], [40, 40, 40]])
    assert_allclose(r["p0"], [2, 3])
    assert_allclose(r["p"][:, 0], r["p0"])
    assert_allclose(r["inflation"], [0, 0.875, 1.75])


def test_tax_sector_vector_is_not_a_scenario_sweep():
    args = ([[0, 0.2], [0, 0]], [10, 20], [10, 18], [5, 10], [0.5, 0.5], [2, 4], None)
    sector = carbon_tax_incidence(*args, [0, 1])
    sweep = carbon_tax_incidence(*args, [[0, 1], [0, 1]])
    assert sector["Delta_p"].shape == (2, 1)
    assert sweep["Delta_p"].shape == (2, 2)
    assert_allclose(sweep["Delta_p"][:, 1], [1, 2.2])


@pytest.mark.parametrize("a", [[[1]], [[-0.1]], [[0, 1]], [[float("nan")]]])
def test_invalid_coefficient_systems(a):
    with pytest.raises(ValueError):
        carbon_intensity_tiers(a, [1])


def test_zero_output_and_undefined_activity_are_explicit():
    with pytest.raises(ValueError, match="positive"):
        eeio_impact([[0]], [0], [0], [[0]])
    with pytest.raises(ValueError, match="zero intensity"):
        carbon_intensity_tiers([[0]], [0], [0])
    finite, infinite = average_propagation_length([[0]], [0])
    assert np.isnan(finite).all() and np.isnan(infinite).all()


@pytest.mark.parametrize("phi", [[0, 0.5, 1], [[1.1]], float("nan")])
def test_invalid_pass_through(phi):
    with pytest.raises(ValueError):
        carbon_tax_incidence([[0]], [1], [1], [1], [1], [1], None, phi)

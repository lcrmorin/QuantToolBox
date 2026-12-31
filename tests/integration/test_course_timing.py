"""Time and information conventions shared by multiple course applications."""

import numpy as np
import pytest

from quanttoolbox.econometrics.var import varx_estimate, varx_estimate_cml, varx_order
from quanttoolbox.maths.simulation import compute_ewma
from quanttoolbox.sustainable_finance.dice import DICE2013_COLUMNS, simulate_dice2013


@pytest.mark.parametrize("seed", [0.0, np.array([0.1, 0.3])])
def test_future_price_cannot_change_past_signal_with_known_seed(seed):
    prices = np.array([[10, 20], [11, 18], [12, 21], [11, 200]])
    prefix = compute_ewma(prices[:-1], 20, initial_volatility=seed)
    full = compute_ewma(prices, 20, initial_volatility=seed)
    for earlier, later in zip(prefix, full, strict=True):
        np.testing.assert_array_equal(earlier, later[:-1])
    np.testing.assert_allclose(full[1][0], seed)


@pytest.mark.parametrize("seed", [-0.1, np.nan, np.inf, [0.2, 0.1]])
def test_ewma_invalid_seed(seed):
    with pytest.raises(ValueError):
        compute_ewma(np.array([1.0, 2.0, 3.0]), 20, initial_volatility=seed)


def test_lags_on_calendar_do_not_bridge_unobserved_months():
    y = np.random.default_rng(42).standard_normal((30, 2))
    x = np.ones(30)
    y[5, 0] = np.nan
    x[12] = np.nan
    fit = varx_estimate(y, x, p=2, missing="preserve")
    rows = np.delete(np.arange(30), [0, 1, 5, 6, 7, 12])
    design = np.column_stack([y[rows - 1], y[rows - 2], x[rows]])
    expected = np.linalg.lstsq(design, y[rows], rcond=None)[0]
    assert fit.n_obs_valid == 28 and fit.n_obs_usable == len(rows)
    np.testing.assert_array_equal(np.isfinite(fit.residuals[:, 0]).nonzero()[0], rows)
    np.testing.assert_allclose(fit.phi, expected[:-1].T)
    np.testing.assert_allclose(fit.beta, expected[-1:].T)
    assert varx_estimate(y, x, p=2).n_obs_usable == 26
    assert varx_estimate_cml(y, x, p=2, missing="preserve").n_obs_usable == len(rows)
    assert np.isfinite(varx_order(y, x, 2, missing="preserve").criteria).all()


def test_explicit_missing_policy_and_insufficient_history():
    with pytest.raises(ValueError, match="missing"):
        varx_estimate(np.ones((6, 1)), missing="impute")
    with pytest.raises(ValueError, match="insufficient"):
        varx_estimate(np.array([[1.0], [np.nan], [3.0]]), missing="preserve")


def test_dice_output_columns_preserve_state_timing():
    results = simulate_dice2013(2010, 2020, 5, lambda year: 60, lambda year: 0.1)
    by_name = dict(zip(DICE2013_COLUMNS, results.T, strict=True))
    assert len(by_name) == 10
    np.testing.assert_array_equal(by_name["year"], [2010, 2015, 2020])
    stocks = sum(by_name[key] for key in ("atmosphere_carbon", "upper_carbon", "lower_carbon"))
    np.testing.assert_allclose(np.diff(stocks) * 44 / 12, 5 * by_name["emissions"][:-1])

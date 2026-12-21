"""Independent accounting and statistical invariants from the December review."""

import numpy as np
import pandas as pd
import pytest

from quanttoolbox.backtest.reporting import backtest_reporting, generate_backtest
from quanttoolbox.backtest.returns import (
    capitalized_libor_plus,
    price_to_unfunded,
    unfunded_to_price,
)
from quanttoolbox.backtest.stats import monthly_statistics, yearly_statistics


def test_unchanged_single_asset_has_no_turnover_after_price_change():
    dates = pd.bdate_range("2023-01-02", periods=3)
    result = generate_backtest(
        dates,
        np.ones((3, 1)),
        np.array([[100.0], [200.0], [200.0]]),
        dates[[0, 1]],
        tc_bid_ask=np.array([0.01]),
    )
    np.testing.assert_allclose(result.backtest, [100, 200, 200])
    np.testing.assert_allclose(result.turnover, 0, atol=1e-12)
    np.testing.assert_allclose(result.transaction_costs, 0, atol=1e-12)


def test_switching_assets_funds_fees_and_holdings_from_same_wealth():
    dates = pd.bdate_range("2023-01-02", periods=3)
    result = generate_backtest(
        dates,
        np.array([[1, 0], [0, 1], [0, 1]]),
        np.array([[100, 100], [100, 100], [100, 200]]),
        dates[[0, 1]],
        tc_bid_ask=np.array([0.01, 0.01]),
    )
    # Sell the initial100, pay1, then buy V with a fee of.01*V: 1.01*V=99.
    after_cost = 99 / 1.01
    np.testing.assert_allclose(result.backtest, [100, after_cost, 2 * after_cost])
    assert result.transaction_costs[1] == pytest.approx(100 - after_cost)
    assert result.turnover[1] == pytest.approx((100 + after_cost) / 100)


def test_asymmetric_costs_apply_bid_to_sales_and_ask_to_purchases():
    dates = pd.bdate_range("2023-01-02", periods=3)
    result = generate_backtest(
        dates,
        np.array([[1, 0], [0, 1], [0, 1]]),
        np.full((3, 2), 100.0),
        dates[[0, 1]],
        tc_bid_ask=np.array([[0.02, 0.07], [0.09, 0.01]]),
    )
    # Only the first asset's bid and second asset's ask should be charged.
    np.testing.assert_allclose(result.backtest[1:], 98 / 1.01)


def test_transaction_costs_are_invariant_to_asset_price_units():
    dates = pd.bdate_range("2023-01-02", periods=4)
    weights = np.array([[0.5, 0.5], [0.5, 0.5], [0.3, 0.7], [0.3, 0.7]])
    prices = np.array([[10, 100], [20, 90], [15, 110], [18, 115]], dtype=float)
    kwargs = dict(
        dates=dates, weights=weights, rb_dates=dates[[0, 2]], tc_bid_ask=np.array([0.01, 0.02])
    )
    ordinary = generate_backtest(prices=prices, **kwargs)
    scaled = generate_backtest(prices=prices * [1000, 0.001], **kwargs)
    np.testing.assert_allclose(ordinary.backtest, scaled.backtest)
    np.testing.assert_allclose(ordinary.turnover, scaled.turnover)
    np.testing.assert_allclose(ordinary.transaction_costs, scaled.transaction_costs)


@pytest.mark.parametrize("costs", [None, np.array([0.01, 0.01])])
def test_future_missing_price_does_not_change_past_performance(costs):
    dates = pd.bdate_range("2023-01-02", periods=3)
    weights = np.full((3, 2), 0.5)
    prices = np.array([[100, 100], [80, 100], [80, 100]], dtype=float)
    ordinary = generate_backtest(dates, weights, prices, dates[[0]], costs)
    prices[-1, 0] = np.nan
    missing = generate_backtest(dates, weights, prices, dates[[0]], costs)
    np.testing.assert_allclose(missing.backtest[:2], ordinary.backtest[:2])
    assert missing.backtest[1] == 90
    assert np.isnan(missing.backtest[-1])


def test_unavailable_held_price_defers_rebalance_without_losing_shares():
    dates = pd.bdate_range("2023-01-02", periods=4)
    weights = np.array([[0.5, 0.5], [0.5, 0.5], [0, 1], [0, 1]])
    prices = np.array([[100, 100], [80, 100], [np.nan, 100], [100, 100]])
    result = generate_backtest(dates, weights, prices, dates[[0, 2]], np.array([0.01]))
    np.testing.assert_allclose(result.backtest[[0, 1, 3]], [100, 90, 100])
    assert np.isnan(result.backtest[2])
    np.testing.assert_array_equal(result.rebalancing[2], [1, 0])
    assert result.transaction_costs[2] == 0


def test_all_zero_target_liquidates_to_cash_after_sales_cost():
    dates = pd.bdate_range("2023-01-02", periods=3)
    result = generate_backtest(
        dates,
        np.array([[1.0], [0], [0]]),
        np.array([[100.0], [200], [400]]),
        dates[[0, 1]],
        np.array([0.01]),
    )
    np.testing.assert_allclose(result.backtest, [100, 198, 198])
    assert result.transaction_costs[1] == pytest.approx(2)


def test_yearly_beta_uses_benchmark_variance():
    dates = pd.bdate_range("2023-01-02", periods=5)
    returns = np.array([0, 0.01, -0.01, 0.02, -0.02])
    benchmark = 100 * np.cumprod(1 + returns)
    portfolio = 100 * np.cumprod(1 + 2 * returns)
    result = yearly_statistics(dates, portfolio, benchmark)
    np.testing.assert_allclose(result.beta, 2)
    np.testing.assert_allclose(result.rho, 1)


@pytest.mark.parametrize("frequency,annualization", [("B", 260), ("W", 52), ("ME", 12)])
def test_yearly_risk_matches_observed_frequency_and_headline(frequency, annualization):
    dates = pd.date_range("2023-01-02", periods=7, freq=frequency)
    prices = np.array([100, 101, 100, 102, 101, 103, 102], dtype=float)
    returns = prices[1:] / prices[:-1] - 1
    expected = np.sqrt(annualization) * np.std(returns, ddof=1)
    report = backtest_reporting(dates, prices)
    assert report is not None
    np.testing.assert_allclose(report.sigma, expected)
    np.testing.assert_allclose(report.yearly_stats.sigma, expected)
    np.testing.assert_allclose(report.yearly_stats_te.sigma, expected)


def test_period_boundaries_use_previous_observed_close_without_weekend_returns():
    dates = pd.DatetimeIndex(["2022-12-29", "2022-12-30", "2023-01-02", "2023-01-03"])
    prices = np.array([100, 110, 121, 133.1])
    monthly, yearly = monthly_statistics(dates, prices)
    np.testing.assert_allclose(monthly.mu[:, 0], [0.1, 0.21])
    np.testing.assert_allclose(yearly.mu[:, 0], [0.1, 0.21])
    assert yearly.sigma[1, 0] == pytest.approx(0, abs=1e-14)


def test_yearly_risk_does_not_bridge_missing_observations():
    dates = pd.bdate_range("2023-01-02", periods=5)
    prices = np.array([100, 110, np.nan, 90, 99])
    _, yearly = monthly_statistics(dates, prices)
    assert yearly.sigma[0, 0] == pytest.approx(0, abs=1e-14)


@pytest.mark.parametrize("integer_type", [int, np.int64])
def test_yyyymmdd_date_bounds_match_timestamp_bounds(integer_type):
    dates = pd.bdate_range("2023-01-02", periods=5)
    prices = np.array([100, 101, 99, 102, 103], dtype=float)
    bounds = integer_type(20230103), integer_type(20230105)
    timestamps = pd.Timestamp("2023-01-03"), pd.Timestamp("2023-01-05")
    monthly, yearly = monthly_statistics(dates, prices, *bounds)
    monthly_ref, yearly_ref = monthly_statistics(dates, prices, *timestamps)
    np.testing.assert_array_equal(monthly.years, [2023])
    np.testing.assert_allclose(monthly.mu, monthly_ref.mu)
    np.testing.assert_allclose(yearly.sigma, yearly_ref.sigma)
    annual = yearly_statistics(dates, prices, prices, *bounds)
    annual_ref = yearly_statistics(dates, prices, prices, *timestamps)
    np.testing.assert_allclose(annual.mu, annual_ref.mu)
    report = backtest_reporting(dates, prices, begin_date=bounds[0], end_date=bounds[1])
    assert report.begin_date == bounds[0] and report.end_date == bounds[1]


def test_date_window_without_observations_is_explicitly_rejected():
    dates = pd.bdate_range("2023-01-02", periods=3)
    prices = np.array([100, 101, 102])
    with pytest.raises(ValueError, match="no observations"):
        backtest_reporting(dates, prices, begin_date=20240101)


@pytest.mark.parametrize("convert", [price_to_unfunded, unfunded_to_price])
@pytest.mark.parametrize("method", [1, 2])
def test_entirely_missing_funding_stays_unavailable(convert, method):
    result = convert(np.array([100, 110, 121]), np.full(3, np.nan), method=method)
    assert np.isnan(result).all()


@pytest.mark.parametrize("convert", [price_to_unfunded, unfunded_to_price])
def test_missing_funding_column_does_not_erase_other_asset_returns(convert):
    prices = np.array([[100, 100], [110, 120], [121, 144]], dtype=float)
    funding = np.array([[100, np.nan], [100, np.nan], [100, np.nan]])
    result = convert(prices, funding)
    np.testing.assert_allclose(result[:, 0], prices[:, 0])
    assert np.isnan(result[:, 1]).all()


@pytest.mark.parametrize("convert", [price_to_unfunded, unfunded_to_price])
def test_funding_starts_at_first_known_observation_and_does_not_fill_gaps(convert):
    prices = np.array([100, 110, 121, 133.1, 146.41])
    funding = np.array([np.nan, 100, 100, np.nan, 100])
    result = convert(prices, funding)[:, 0]
    np.testing.assert_allclose(result[1:3], [100, 110])
    assert np.isnan(result[[0, 3, 4]]).all()


def test_spread_index_with_missing_funding_stays_unavailable():
    dates = pd.bdate_range("2023-01-02", periods=3)
    result = capitalized_libor_plus(dates, np.full(3, np.nan), np.array([0.0, 0.02]))
    assert np.isnan(result).all()


def test_spread_index_does_not_compound_across_unknown_funding_return():
    dates = pd.bdate_range("2023-01-02", periods=4)
    result = capitalized_libor_plus(dates, [np.nan, 100, np.nan, 101], np.array([0.02]))
    assert result[1, 0] == 100
    assert np.isnan(result[[0, 2, 3], 0]).all()


def test_leveraged_rebalance_can_be_affordable_when_liquidation_is_not():
    dates = pd.bdate_range("2023-01-02", periods=3)
    result = generate_backtest(
        dates,
        np.array([[100, -99], [101, -100], [101, -100]], dtype=float),
        np.full((3, 2), 100.0),
        dates[[0, 1]],
        np.array([0.01]),
    )
    # Full liquidation costs199 on net wealth100. Near the existing holdings,
    # buys=101*V-10000 and short sales=100*V-9900. Funding requires
    # V +.01*(201*V-19900)=100, hence the minimal-cost solution V=299/3.01.
    after_cost = 299 / 3.01
    np.testing.assert_allclose(result.backtest, [100, after_cost, after_cost])
    assert result.transaction_costs[1] == pytest.approx(100 - after_cost)


@pytest.mark.parametrize("offset", [-1e-8, -1e-12, 0.0, 1e-12, 1e-8])
def test_leveraged_cost_boundary_keeps_highest_positive_wealth(offset):
    dates = pd.bdate_range("2023-01-02", periods=3)
    long_weight = 50.5 + offset
    initial = [long_weight, 1 - long_weight]
    target = [long_weight + 1, -long_weight]
    result = generate_backtest(
        dates,
        np.array([initial, target, target]),
        np.full((3, 2), 100.0),
        dates[[0, 1]],
        np.array([0.01]),
    )
    # The positive root funds the extra long/short positions. At offset=0,
    # full liquidation also gives a zero-wealth root; it is not the best one.
    expected = (2 * long_weight + 99) / (1 + 0.01 * (2 * long_weight + 1))
    np.testing.assert_allclose(result.backtest, [100, expected, expected], rtol=1e-12)
    assert result.transaction_costs[1] == pytest.approx(100 - expected)


def test_liquidating_to_cash_keeps_zero_when_it_is_the_only_funded_allocation():
    dates = pd.bdate_range("2023-01-02", periods=3)
    result = generate_backtest(
        dates,
        np.array([[50.5, -49.5], [0, 0], [0, 0]]),
        np.full((3, 2), 100.0),
        dates[[0, 1]],
        np.array([0.01]),
    )
    np.testing.assert_allclose(result.backtest, [100, 0, 0])
    assert result.transaction_costs[1] == pytest.approx(100)

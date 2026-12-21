"""Daily session selection: independent holiday fixtures and API boundaries."""

import sys

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal
from pandas.testing import assert_index_equal

from quanttoolbox.dates.rebalancing import (
    annual_rebalancing,
    generate_trading_dates,
    generic_rebalancing,
    monthly_rebalancing,
    quarterly_rebalancing,
    semi_annual_rebalancing,
    weekly_rebalancing,
)


def test_integer_bounds_are_calendar_dates_not_epoch_nanoseconds():
    encoded, dates = generate_trading_dates(np.int64(20231229), 20240102)
    assert_array_equal(encoded, [20231229, 20231230, 20231231, 20240101, 20240102])
    assert_index_equal(dates, pd.date_range("2023-12-29", "2024-01-02"))


@pytest.mark.parametrize("bound", [202411, 0, True])
def test_integer_bounds_require_eight_digit_yyyymmdd(bound):
    with pytest.raises(ValueError, match="eight-digit YYYYMMDD"):
        generate_trading_dates(bound, 20240102)


def test_default_weekdays_do_not_silently_acquire_holiday_filtering():
    encoded, _ = generate_trading_dates(20231229, 20240102, business_days_only=True)
    assert_array_equal(encoded, [20231229, 20240101, 20240102])


def test_explicit_sessions_filter_closed_quotes_and_missing_observations():
    # Good Friday 2018 was a NYSE holiday and the March quarter ended Saturday.
    observations = pd.DatetimeIndex(["2018-03-30", "2018-03-26", "2018-03-28"])
    sessions = pd.date_range("2018-03-26", "2018-03-29", freq="D")
    mask, selected = quarterly_rebalancing(observations, sessions=sessions)
    assert_array_equal(mask, [False, False, True])
    assert_index_equal(selected, pd.DatetimeIndex(["2018-03-28"]))
    # March 29 is a valid session, but cannot be invented from missing input data.
    assert pd.Timestamp("2018-03-29") not in selected


def test_default_month_end_and_mask_follow_original_input_order():
    observations = pd.DatetimeIndex(["2024-01-31", "2024-01-02", "2024-01-31"])
    mask, selected = monthly_rebalancing(observations)
    assert_array_equal(mask, [True, False, True])
    assert_index_equal(selected, pd.DatetimeIndex(["2024-01-31"]))


def test_weekly_holiday_rolls_back_without_selecting_closed_quote():
    observations = pd.DatetimeIndex(["2024-01-01", "2023-12-29", "2024-01-02"])
    sessions = pd.DatetimeIndex(["2023-12-29", "2024-01-02"])
    mask, selected = weekly_rebalancing(observations, 2, sessions=sessions)
    assert_array_equal(mask, [False, True, False])
    assert_index_equal(selected, pd.DatetimeIndex(["2023-12-29"]))


def test_default_weekly_mask_follows_original_input_order():
    observations = pd.DatetimeIndex(["2024-01-05", "2024-01-02", "2024-01-08"])
    mask, selected = weekly_rebalancing(observations, 6)
    assert_array_equal(mask, [True, False, False])
    assert_index_equal(selected, pd.DatetimeIndex(["2024-01-05"]))


def test_session_labels_preserve_dates_across_timezones_and_dst():
    observations = pd.date_range("2024-03-28", "2024-04-02", tz="America/New_York")
    # Calendar providers return UTC midnight labels; converting these instants
    # to New York would incorrectly shift every session to the preceding date.
    sessions = pd.DatetimeIndex(["2024-03-28", "2024-04-01", "2024-04-02"], tz="UTC")
    mask, selected = monthly_rebalancing(observations, sessions=sessions)
    assert_index_equal(
        selected, pd.DatetimeIndex(["2024-03-28", "2024-04-02"], tz="America/New_York")
    )
    assert_array_equal(mask, [True, False, False, False, False, True])


def test_generate_sessions_preserves_timezone_and_early_close_date():
    sessions = pd.DatetimeIndex(["2024-07-03", "2024-07-05"], tz="UTC")
    encoded, dates = generate_trading_dates(
        pd.Timestamp("2024-07-03", tz="America/New_York"),
        pd.Timestamp("2024-07-05", tz="America/New_York"),
        sessions=sessions,
    )
    assert_array_equal(encoded, [20240703, 20240705])
    assert str(dates.tz) == "America/New_York"


def test_generation_across_dst_keeps_local_daily_labels():
    encoded, dates = generate_trading_dates(
        pd.Timestamp("2024-03-08", tz="America/New_York"),
        pd.Timestamp("2024-03-12", tz="America/New_York"),
        business_days_only=True,
    )
    assert_array_equal(encoded, [20240308, 20240311, 20240312])
    assert all(value.hour == 0 for value in dates)
    assert dates[0].utcoffset() != dates[-1].utcoffset()


def test_no_session_before_weekly_target_does_not_snap_forward():
    observations = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
    mask, selected = weekly_rebalancing(observations, 2, sessions=pd.DatetimeIndex(["2024-01-02"]))
    assert_array_equal(mask, [False, False])
    assert selected.empty


def test_explicit_weekend_sessions_replace_weekday_rule():
    sessions = pd.date_range("2024-03-29", "2024-03-31")
    encoded, _ = generate_trading_dates(20240329, 20240331, True, sessions=sessions)
    assert_array_equal(encoded, [20240329, 20240330, 20240331])
    _, selected = monthly_rebalancing(sessions, sessions=sessions)
    assert_index_equal(selected, pd.DatetimeIndex(["2024-03-31"]))


def test_partial_final_period_keeps_original_asof_behavior():
    observations = pd.bdate_range("2024-01-02", "2024-02-13")
    _, selected = monthly_rebalancing(observations)
    assert_index_equal(selected, pd.DatetimeIndex(["2024-01-31", "2024-02-13"]))


@pytest.mark.parametrize(
    "selector",
    [monthly_rebalancing, quarterly_rebalancing, semi_annual_rebalancing, annual_rebalancing],
)
def test_empty_observations_and_empty_sessions_are_valid(selector):
    empty = pd.DatetimeIndex([], tz="UTC")
    mask, selected = selector(empty)
    assert_array_equal(mask, [])
    assert_index_equal(selected, empty)
    dates = pd.bdate_range("2024-01-01", "2024-01-05")
    mask, selected = selector(dates, sessions=pd.DatetimeIndex([]))
    assert_array_equal(mask, np.zeros(len(dates), dtype=bool))
    assert selected.empty


def test_empty_weekly_and_reversed_generated_interval():
    empty = pd.DatetimeIndex([], tz="UTC")
    mask, selected = weekly_rebalancing(empty, 2)
    assert_array_equal(mask, [])
    assert_index_equal(selected, empty)
    encoded, dates = generate_trading_dates(20240105, 20240101)
    assert encoded.size == len(dates) == 0


@pytest.mark.parametrize("frequency", [0, -1, 5, 13, 1.5, True])
def test_invalid_month_frequency_is_rejected(frequency):
    with pytest.raises(ValueError, match="positive integer divisor"):
        generic_rebalancing(pd.date_range("2024-01-01", periods=3), frequency)


@pytest.mark.parametrize("weekday", [0, 8, 2.5, True])
def test_invalid_weekday_is_rejected(weekday):
    with pytest.raises(ValueError, match="integer from 1"):
        weekly_rebalancing(pd.date_range("2024-01-01", periods=3), weekday)


def test_ambiguous_calendar_arguments_and_invalid_date_labels_are_rejected():
    dates = pd.date_range("2024-01-01", periods=3)
    with pytest.raises(ValueError, match="either calendar or sessions"):
        monthly_rebalancing(dates, calendar="NYSE", sessions=dates)
    with pytest.raises(ValueError, match="either calendar or sessions"):
        generate_trading_dates(20240101, 20240103, calendar="NYSE", sessions=dates)
    with pytest.raises(ValueError, match="NaT"):
        monthly_rebalancing(pd.DatetimeIndex(["2024-01-01", pd.NaT]))
    with pytest.raises(ValueError, match="midnight"):
        weekly_rebalancing(pd.DatetimeIndex(["2024-01-01 09:30"]), 2)
    with pytest.raises(ValueError, match="midnight"):
        generate_trading_dates("2024-01-01 09:30", "2024-01-03 09:30")
    with pytest.raises(ValueError, match="same timezone"):
        generate_trading_dates(pd.Timestamp("2024-01-01", tz="UTC"), "2024-01-03")


def test_missing_optional_provider_has_actionable_error_and_sessions_still_work(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas_market_calendars", None)
    with pytest.raises(ImportError, match=r"quanttoolbox\[calendars\]"):
        generate_trading_dates(20240101, 20240103, calendar="NYSE")
    encoded, _ = generate_trading_dates(
        20240101, 20240103, sessions=pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    )
    assert_array_equal(encoded, [20240102, 20240103])


def test_named_nyse_sessions_match_independent_year_end_holiday_fixture():
    pytest.importorskip("pandas_market_calendars")
    encoded, _ = generate_trading_dates(20161223, 20170104, calendar="NYSE")
    assert_array_equal(
        encoded, [20161223, 20161227, 20161228, 20161229, 20161230, 20170103, 20170104]
    )


@pytest.mark.parametrize("selector", [monthly_rebalancing, quarterly_rebalancing])
def test_named_nyse_good_friday_period_end_and_default_compatibility(selector):
    pytest.importorskip("pandas_market_calendars")
    dates = pd.bdate_range("2018-03-26", "2018-03-30")
    _, default_dates = selector(dates)
    _, exchange_dates = selector(dates, calendar="NYSE")
    assert_index_equal(default_dates, pd.DatetimeIndex(["2018-03-30"]))
    assert_index_equal(exchange_dates, pd.DatetimeIndex(["2018-03-29"]))


def test_named_nyse_keeps_early_close_as_a_session():
    pytest.importorskip("pandas_market_calendars")
    encoded, _ = generate_trading_dates(20240703, 20240705, calendar="NYSE")
    assert_array_equal(encoded, [20240703, 20240705])


def test_invalid_named_calendar_is_rejected():
    pytest.importorskip("pandas_market_calendars")
    with pytest.raises(ValueError, match="Unknown exchange calendar"):
        generate_trading_dates(20240101, 20240103, calendar="not-an-exchange")

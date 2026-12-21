"""Daily trading calendars and rebalancing-date selection.

Ported from QuantToolBox/dates/{generic_rebalancing,annual_rebalancing,
monthly_rebalancing,quarterly_rebalancing,semi_annual_rebalancing,
weekly_rebalancing,generate_trading_dates}.m

Without a calendar, business days remain Monday-Friday and month-end
weekends roll back to Friday, as in the original toolbox. Pass a named
``calendar`` (requires the optional ``calendars`` extra), or an explicit
``sessions`` DatetimeIndex, to restrict selection to exchange sessions.
Targets always snap to the latest eligible available date on or before
them. A calendar never invents observations missing from the input dates.

Inputs are daily session labels at midnight, not intraday timestamps.
Timezone-aware labels retain their displayed calendar date and timezone;
no conversion between exchange opening times and session dates is inferred.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd


def _daily_dates(values, name: str) -> pd.DatetimeIndex:
    """Validate daily labels without converting their timezone to another date."""
    if not isinstance(values, pd.DatetimeIndex):
        values = list(values)
        if values and all(isinstance(value, Integral) for value in values):
            if any(isinstance(value, bool) or len(str(value)) != 8 for value in values):
                raise ValueError(f"{name} integer labels must use eight-digit YYYYMMDD")
            values = pd.to_datetime(values, format="%Y%m%d", errors="raise")
    dates = pd.DatetimeIndex(values)
    if dates.hasnans:
        raise ValueError(f"{name} must not contain NaT")
    if not dates.equals(dates.normalize()):
        raise ValueError(f"{name} must contain midnight daily session labels, not intraday times")
    return dates


def _date_bound(value, name: str) -> pd.Timestamp:
    if isinstance(value, Integral):
        if isinstance(value, bool) or len(str(value)) != 8:
            raise ValueError(f"{name} integer labels must use eight-digit YYYYMMDD")
        value = pd.to_datetime(str(value), format="%Y%m%d", errors="raise")
    value = pd.Timestamp(value)
    _daily_dates(pd.DatetimeIndex([value]), name)
    return value


def _labels(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    # UTC midnight from a calendar is a session label, not a New York instant.
    return dates.tz_localize(None) if dates.tz is not None else dates


def _check_calendar_arguments(calendar: str | None, sessions: pd.DatetimeIndex | None) -> None:
    if calendar is not None and sessions is not None:
        raise ValueError("Pass either calendar or sessions, not both")
    if calendar is not None and (not isinstance(calendar, str) or not calendar.strip()):
        raise ValueError("calendar must be a nonempty pandas_market_calendars calendar name")


def _eligible_dates(
    dates: pd.DatetimeIndex,
    calendar: str | None,
    sessions: pd.DatetimeIndex | None,
) -> pd.DatetimeIndex:
    """Filter observations using supplied sessions or a lazily imported provider."""
    _check_calendar_arguments(calendar, sessions)
    if sessions is not None:
        valid = _daily_dates(sessions, "sessions")
    elif calendar is not None:
        try:
            import pandas_market_calendars as mcal
        except ImportError as exc:
            raise ImportError(
                "Named exchange calendars require 'quanttoolbox[calendars]'; "
                "alternatively pass explicit sessions without an extra dependency"
            ) from exc
        try:
            exchange = mcal.get_calendar(calendar)
        except (RuntimeError, ValueError, KeyError) as exc:
            raise ValueError(f"Unknown exchange calendar: {calendar!r}") from exc
        if dates.empty:
            return dates
        valid = _daily_dates(
            exchange.valid_days(start_date=_labels(dates).min(), end_date=_labels(dates).max()),
            "calendar sessions",
        )
    else:
        return dates
    return dates[_labels(dates).isin(_labels(valid))]


def _prev_business_day(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Roll Saturday/Sunday dates back to the preceding Friday."""
    weekday = dates.weekday.to_numpy()
    shift_days = np.where(weekday == 5, 1, np.where(weekday == 6, 2, 0))
    return dates - pd.to_timedelta(shift_days, unit="D")


def _snap_to_available(target_dates: pd.DatetimeIndex, dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """For each target date, find the closest available date on or before it."""
    dates = dates.sort_values().unique()
    if dates.empty:
        return dates
    pos = dates.searchsorted(target_dates, side="right") - 1
    return dates[pos[pos >= 0]].unique().sort_values()


def generic_rebalancing(
    dates: pd.DatetimeIndex,
    frequency: int,
    *,
    calendar: str | None = None,
    sessions: pd.DatetimeIndex | None = None,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Generate month-frequency rebalancing dates, snapped to available observations.

    ``frequency`` is a positive divisor of 12: 1=monthly, 3=quarterly,
    6=semi-annual, 12=annual (2 and 4 are also accepted). The last partial
    period retains the original behavior: its target snaps to the final
    eligible observation even if that precedes the actual period end.

    ``calendar`` is a pandas_market_calendars name such as ``"NYSE"``;
    it requires ``pip install "quanttoolbox[calendars]"``. Alternatively,
    ``sessions`` supplies the complete eligible session labels for the
    requested interval, without an extra dependency. These options are
    mutually exclusive. Early closes count as sessions; intraday trading
    hours and execution times are outside this daily-date interface.

    With either option, closed-day observations are excluded before the
    nearest-on-or-before lookup. No date absent from ``dates`` is returned.
    Without either option, original weekday month-end rollback is retained.
    Date labels must be at midnight. Timezones are preserved as labels,
    not converted to another market's local time.

    Original: dates/generic_rebalancing.m

    Returns
    -------
    mask : bool ndarray
        Same length and original order as ``dates``. Duplicate selected
        labels are all True; the returned date index is sorted and unique.
    rebalancing_dates : DatetimeIndex
        Selected observations, preserving the input timezone.
    """
    if isinstance(frequency, bool) or not isinstance(frequency, Integral) or frequency <= 0:
        raise ValueError("frequency must be a positive integer divisor of 12")
    if 12 % frequency:
        raise ValueError("frequency must be a positive integer divisor of 12")
    dates = _daily_dates(dates, "dates")
    eligible = _eligible_dates(dates, calendar, sessions)
    if dates.empty or eligible.empty:
        return np.zeros(len(dates), dtype=bool), eligible.sort_values().unique()

    full_range = pd.date_range(_labels(dates).min(), _labels(dates).max(), freq="D")
    year = full_range.year.to_numpy()
    month = full_range.month.to_numpy()
    if frequency != 1:
        month = (np.ceil(month / frequency) * frequency).astype(int)

    period_key = year * 100 + month
    eom = pd.to_datetime({"year": year, "month": month, "day": 1}) + pd.offsets.MonthEnd(0)
    target_dates = pd.DatetimeIndex(eom)
    if calendar is None and sessions is None:
        target_dates = _prev_business_day(target_dates)
    period_targets = pd.Series(target_dates).groupby(period_key).first()
    target_dates = pd.DatetimeIndex(period_targets.to_numpy())
    if dates.tz is not None:
        target_dates = target_dates.tz_localize(dates.tz)

    rb_dates = _snap_to_available(target_dates, eligible)
    return dates.isin(rb_dates), rb_dates


def monthly_rebalancing(
    dates: pd.DatetimeIndex,
    *,
    calendar: str | None = None,
    sessions: pd.DatetimeIndex | None = None,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Monthly selection; see :func:`generic_rebalancing` for calendar options.

    Original: dates/monthly_rebalancing.m
    """
    return generic_rebalancing(dates, 1, calendar=calendar, sessions=sessions)


def quarterly_rebalancing(
    dates: pd.DatetimeIndex,
    *,
    calendar: str | None = None,
    sessions: pd.DatetimeIndex | None = None,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Quarterly selection; see :func:`generic_rebalancing` for calendar options.

    Original: dates/quarterly_rebalancing.m
    """
    return generic_rebalancing(dates, 3, calendar=calendar, sessions=sessions)


def semi_annual_rebalancing(
    dates: pd.DatetimeIndex,
    *,
    calendar: str | None = None,
    sessions: pd.DatetimeIndex | None = None,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Semi-annual selection; see :func:`generic_rebalancing` for calendar options.

    Original: dates/semi_annual_rebalancing.m
    """
    return generic_rebalancing(dates, 6, calendar=calendar, sessions=sessions)


def annual_rebalancing(
    dates: pd.DatetimeIndex,
    *,
    calendar: str | None = None,
    sessions: pd.DatetimeIndex | None = None,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Annual selection; see :func:`generic_rebalancing` for calendar options.

    Original: dates/annual_rebalancing.m
    """
    return generic_rebalancing(dates, 12, calendar=calendar, sessions=sessions)


def weekly_rebalancing(
    dates: pd.DatetimeIndex,
    day_of_week: int,
    *,
    calendar: str | None = None,
    sessions: pd.DatetimeIndex | None = None,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Select weekly dates and snap to eligible observations on or before them.

    ``day_of_week`` uses MATLAB's weekday convention: 1=Sunday,
    2=Monday, ..., 7=Saturday. Calendar options, daily-label semantics,
    mask ordering and missing-observation behavior match
    :func:`generic_rebalancing`. A holiday target rolls back to an earlier
    eligible observation, including the preceding week if necessary.

    Original: dates/weekly_rebalancing.m
    """
    if isinstance(day_of_week, bool) or not isinstance(day_of_week, Integral):
        raise ValueError("day_of_week must be an integer from 1 (Sunday) to 7 (Saturday)")
    if not 1 <= day_of_week <= 7:
        raise ValueError("day_of_week must be an integer from 1 (Sunday) to 7 (Saturday)")
    dates = _daily_dates(dates, "dates")
    eligible = _eligible_dates(dates, calendar, sessions)
    if dates.empty or eligible.empty:
        return np.zeros(len(dates), dtype=bool), eligible.sort_values().unique()
    full_range = pd.date_range(dates.min(), dates.max(), freq="D")

    pandas_weekday = (day_of_week - 2) % 7
    target_dates = full_range[full_range.weekday == pandas_weekday]
    rb_dates = _snap_to_available(target_dates, eligible)
    return dates.isin(rb_dates), rb_dates


def generate_trading_dates(
    begin_date: pd.Timestamp | str | int,
    end_date: pd.Timestamp | str | int,
    business_days_only: bool = False,
    *,
    calendar: str | None = None,
    sessions: pd.DatetimeIndex | None = None,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Generate daily labels over an inclusive date interval.

    By default every date is returned. ``business_days_only=True`` selects
    Monday-Friday. Passing ``calendar="NYSE"`` or explicit ``sessions``
    instead selects those valid sessions, replacing the weekday rule even
    when ``business_days_only`` is True. The two calendar options are
    mutually exclusive; see :func:`generic_rebalancing` for their contract.

    Integer bounds are YYYYMMDD, not Unix timestamps. Bounds must be
    midnight labels with the same timezone (or both timezone-naive).
    Returned dates retain that timezone; reversed bounds return an empty
    interval. Early closes are included as sessions, not timed separately.

    Original: dates/generate_trading_dates.m

    Returns
    -------
    yyyymmdd : int ndarray
        Dates encoded as YYYYMMDD.
    dates : DatetimeIndex
        The same sorted daily labels.
    """
    date1 = _date_bound(begin_date, "begin_date")
    date2 = _date_bound(end_date, "end_date")
    # pytz can attach distinct winter/summer tzinfo objects to one named zone.
    if str(date1.tz) != str(date2.tz):
        raise ValueError("begin_date and end_date must use the same timezone")
    dates = pd.date_range(date1, date2, freq="D")
    if calendar is not None or sessions is not None:
        dates = _eligible_dates(dates, calendar, sessions)
    elif business_days_only:
        dates = dates[dates.weekday < 5]

    yyyymmdd = (dates.year * 10000 + dates.month * 100 + dates.day).to_numpy()
    return yyyymmdd, dates

"""Drawdown, turnover, average-return, and monthly/yearly performance statistics.

Ported from QuantToolBox/backtest/{maximum_drawdown,static_turnover,
annualized_turnover,average_return,index_repeated_data,monthly_statistics,
yearly_statistics}.m

Translation notes:

- ``maximum_drawdown`` returns 0-indexed start/end row positions (not
  MATLAB's 1-indexed), so downstream code should adjust index arithmetic
  accordingly (e.g. when mapping back to a Dates array).
- Statistics use the observed calendar without inserting weekend/holiday
  zero returns. Monthly/yearly returns carry the preceding observed close
  across period boundaries; risk statistics retain missing observations.
- Both statistics functions accept a ``begin_date``/``end_date`` as either
  a ``pandas.Timestamp`` or an integer YYYYMMDD (0 meaning "use the full
  available range"), matching the original's dual calling convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
import pandas as pd


def maximum_drawdown(
    x: np.ndarray, relative: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Maximum drawdown of each column of a price/index series.

    Original: backtest/maximum_drawdown.m

    Returns
    -------
    max_dd : maximum drawdown per column (negative or zero).
    start_dd : 0-indexed row where the drawdown period started (peak).
    end_dd : 0-indexed row where the maximum drawdown was reached (trough).
    tau_dd : drawdown duration in rows (end_dd - start_dd + 1).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n, c = x.shape

    running_max = np.full((n, c), np.nan)
    for i in range(1, n):
        running_max[i, :] = np.nanmax(x[: i + 1, :], axis=0)

    dd = running_max - x
    dd = np.where(np.isnan(dd), 0.0, dd)
    if relative:
        dd = dd / running_max
        dd = np.where(np.isnan(dd), 0.0, dd)

    max_dd = np.max(dd, axis=0)
    end_dd = np.argmax(dd, axis=0)

    start_dd = np.zeros(c, dtype=int)
    for j in range(c):
        i = end_dd[j]
        while i > 0 and dd[i, j] != 0:
            i -= 1
        start_dd[j] = i

    tau_dd = end_dd - start_dd + 1
    return -max_dd, start_dd, end_dd, tau_dd


def static_turnover(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """Turnover between consecutive rows of x (or between x and y if given).

    Original: backtest/static_turnover.m
    """
    x = np.asarray(x, dtype=float)
    if y is None:
        if x.ndim == 1:
            x = x[:, None]
        diff = np.abs(x[1:] - x[:-1])
        return np.sum(diff, axis=1)
    y = np.asarray(y, dtype=float)
    return np.sum(np.abs(x - y), axis=0)


def annualized_turnover(
    dates: pd.DatetimeIndex, turnover: np.ndarray, by_year: bool = False
) -> np.ndarray:
    """Annualize a turnover series, either as a single average-per-year
    figure over the whole sample, or broken out year by year.

    Original: backtest/annualized_turnover.m
    """
    dates = pd.DatetimeIndex(dates)
    turnover = np.asarray(turnover, dtype=float)
    if turnover.ndim == 1:
        turnover = turnover[:, None]

    if not by_year:
        valid = ~np.isnan(turnover).any(axis=1)
        to_valid = turnover[valid]
        dt_years = (dates[valid][-1] - dates[valid][0]).days / 365.25
        return np.sum(to_valid, axis=0) / dt_years

    years = dates.year.to_numpy()
    unique_years = np.unique(years)
    n_years = unique_years.shape[0]
    n_series = turnover.shape[1]

    tau = np.zeros((n_years, n_series))
    for i, yr in enumerate(unique_years):
        mask = years == yr
        for j in range(n_series):
            col = turnover[mask, j]
            if np.all(np.isnan(col)):
                tau[i, j] = np.nan
            else:
                tau[i, j] = np.nansum(col)
    return tau


def average_return(r: np.ndarray, n_lags: int) -> np.ndarray:
    """Trailing n_lags-period moving average of a return series (NaN-filled
    as zero before averaging).

    Original: backtest/average_return.m
    """
    r = np.asarray(r, dtype=float)
    if r.ndim == 1:
        r = r[:, None]
    r_filled = np.where(np.isnan(r), 0.0, r)
    n_dates, n_cols = r.shape

    x = np.full((n_dates, n_cols), np.nan)
    for i in range(n_lags - 1, n_dates):
        x[i, :] = np.mean(r_filled[i - n_lags + 1 : i + 1, :], axis=0)
    return x


def index_repeated_data(x: np.ndarray, precision: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify rows that repeat the previous row's value (after rounding to
    `precision` decimal places) -- useful for spotting stale/non-trading
    price data.

    Original: backtest/index_repeated_data.m

    Returns
    -------
    idx_repeated : 0-indexed positions where the value repeats the prior row.
    idx_changed : 0-indexed positions where the value differs from the prior row.
    is_repeated : boolean mask, same length as x.
    """
    x = np.asarray(x, dtype=float).flatten()
    scaled = np.round(x * 10**precision)

    y = np.concatenate([[np.nan], scaled[:-1]])
    cnd = scaled == y
    both_nan = np.isnan(scaled) & np.isnan(y)
    cnd = cnd | both_nan
    cnd[0] = False  # no prior row to compare against

    idx = np.arange(x.shape[0])
    return idx[cnd], idx[~cnd], cnd


@dataclass
class MonthlyStats:
    years: np.ndarray
    months: np.ndarray
    mu: np.ndarray


@dataclass
class YearlyStats:
    years: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray = field(default_factory=lambda: np.array([]))
    max_dd: np.ndarray = field(default_factory=lambda: np.array([]))
    mu_te: np.ndarray = field(default_factory=lambda: np.array([]))
    sigma_te: np.ndarray = field(default_factory=lambda: np.array([]))
    beta: np.ndarray = field(default_factory=lambda: np.array([]))
    rho: np.ndarray = field(default_factory=lambda: np.array([]))


def _date_bounds(
    dates: pd.DatetimeIndex, begin_date: pd.Timestamp | int, end_date: pd.Timestamp | int
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Parse YYYYMMDD bounds and require an observed, ordered date window."""
    if len(dates) == 0 or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("dates must be nonempty, unique and increasing")

    def parse(value: pd.Timestamp | int, default: pd.Timestamp) -> pd.Timestamp:
        if value is None or value == 0:
            return default
        if isinstance(value, Integral):
            if len(str(value)) != 8:
                raise ValueError("integer date bounds must use YYYYMMDD format")
            return pd.to_datetime(str(value), format="%Y%m%d")
        return pd.Timestamp(value)

    begin, end = parse(begin_date, dates[0]), parse(end_date, dates[-1])
    if pd.isna(begin) or pd.isna(end) or not np.any((dates >= begin) & (dates <= end)):
        raise ValueError("date window contains no observations")
    return max(begin, dates[0]), min(end, dates[-1])


def _detect_frequency(dates: pd.DatetimeIndex) -> tuple[int, str] | None:
    if len(dates) < 2:
        return None
    gaps = np.diff(dates.to_numpy().astype("datetime64[D]").astype(float))
    mean_gap = np.mean(gaps)
    if 0.9 < mean_gap < 1.7:
        return 260, "daily"
    if 5 < mean_gap < 9:
        return 52, "weekly"
    if 27 < mean_gap < 33:
        return 12, "monthly"
    return None


def _period_slice(periods: np.ndarray, period: int) -> slice:
    """Include the previous observed close, when there is one."""
    rows = np.flatnonzero(periods == period)
    return slice(max(rows[0] - 1, 0), rows[-1] + 1)


def _annual_statistics(
    dates: pd.DatetimeIndex, backtests: np.ndarray, benchmark: np.ndarray | None = None
) -> YearlyStats:
    years = dates.year.to_numpy()
    unique_years = np.unique(years)
    shape = (len(unique_years), backtests.shape[1])
    mu, sigma, max_dd, mu_te, sigma_te, beta, rho = [np.full(shape, np.nan) for _ in range(7)]
    detected = _detect_frequency(dates)
    annual_factor = np.sqrt(detected[0]) if detected is not None else np.nan

    for t, year in enumerate(unique_years):
        period = _period_slice(years, year)
        for j in range(backtests.shape[1]):
            prices = backtests[period, j]
            finite_prices = prices[np.isfinite(prices)]
            if finite_prices.size > 1:
                mu[t, j] = finite_prices[-1] / finite_prices[0] - 1.0
                max_dd[t, j] = maximum_drawdown(finite_prices, relative=True)[0][0]
            returns = price_to_return_1d(prices)
            valid_returns = returns[np.isfinite(returns)]
            if valid_returns.size > 1:
                sigma[t, j] = annual_factor * np.std(valid_returns, ddof=1)
            if benchmark is None:
                continue
            bench = benchmark[period]
            joint_prices = np.isfinite(prices) & np.isfinite(bench)
            if joint_prices.sum() > 1:
                p, b = prices[joint_prices], bench[joint_prices]
                mu_te[t, j] = (p[-1] / p[0]) / (b[-1] / b[0]) - 1.0
            benchmark_returns = price_to_return_1d(bench)
            joint_valid = np.isfinite(returns) & np.isfinite(benchmark_returns)
            if joint_valid.sum() > 1:
                r, rb = returns[joint_valid], benchmark_returns[joint_valid]
                sigma_te[t, j] = annual_factor * np.std(r - rb, ddof=1)
                cov = np.cov(rb, r)
                with np.errstate(invalid="ignore", divide="ignore"):
                    beta[t, j] = cov[1, 0] / cov[0, 0]
                    rho[t, j] = cov[1, 0] / np.sqrt(cov[0, 0] * cov[1, 1])

    if benchmark is None:
        return YearlyStats(years=unique_years, mu=mu, sigma=sigma, max_dd=max_dd)
    return YearlyStats(
        years=unique_years,
        mu=mu,
        sigma=sigma,
        max_dd=max_dd,
        mu_te=mu_te,
        sigma_te=sigma_te,
        beta=beta,
        rho=rho,
    )


def monthly_statistics(
    dates: pd.DatetimeIndex,
    backtests: np.ndarray,
    begin_date: pd.Timestamp | int = 0,
    end_date: pd.Timestamp | int = 0,
) -> tuple[MonthlyStats, YearlyStats]:
    """Monthly returns and yearly return/volatility/drawdown statistics.

    Uses only supplied dates, without adding weekend or holiday zero returns.
    Risk is annualized with 260, 52 or 12 observations for detected daily,
    weekly or monthly calendars; an unclassified calendar has NaN volatility.
    Returns include the preceding observed close across period boundaries.
    Bounds accept timestamps or YYYYMMDD integers (0 selects the full range).

    Original: backtest/monthly_statistics.m
    """
    dates = pd.DatetimeIndex(dates)
    backtests = np.asarray(backtests, dtype=float)
    if backtests.ndim == 1:
        backtests = backtests[:, None]
    if backtests.shape[0] != len(dates):
        raise ValueError("backtests must have one row per date")
    begin, end = _date_bounds(dates, begin_date, end_date)
    mask = (dates >= begin) & (dates <= end)
    dates, backtests = dates[mask], backtests[mask]
    periods = (dates.year * 100 + dates.month).to_numpy()
    unique_months = np.unique(periods)
    mu = np.full((len(unique_months), backtests.shape[1]), np.nan)
    for t, month in enumerate(unique_months):
        for j in range(backtests.shape[1]):
            prices = backtests[_period_slice(periods, month), j]
            prices = prices[np.isfinite(prices)]
            if prices.size > 1:
                mu[t, j] = prices[-1] / prices[0] - 1.0
    monthly = MonthlyStats(years=unique_months // 100, months=unique_months % 100, mu=mu)
    return monthly, _annual_statistics(dates, backtests)


def yearly_statistics(
    dates: pd.DatetimeIndex,
    backtests: np.ndarray,
    benchmark: np.ndarray,
    begin_date: pd.Timestamp | int = 0,
    end_date: pd.Timestamp | int = 0,
) -> YearlyStats:
    """Yearly return, risk and benchmark-relative statistics on observed dates.

    Uses the same calendar and annualization rules as ``monthly_statistics``.
    Beta is covariance(portfolio, benchmark) / variance(benchmark). Missing
    prices do not create synthetic zero returns or bridge return gaps.
    Bounds accept timestamps or YYYYMMDD integers (0 selects the full range).

    Original: backtest/yearly_statistics.m
    """
    dates = pd.DatetimeIndex(dates)
    backtests = np.asarray(backtests, dtype=float)
    if backtests.ndim == 1:
        backtests = backtests[:, None]
    benchmark = np.asarray(benchmark, dtype=float).flatten()
    if backtests.shape[0] != len(dates) or benchmark.shape[0] != len(dates):
        raise ValueError("backtests and benchmark must have one row per date")
    begin, end = _date_bounds(dates, begin_date, end_date)
    mask = (dates >= begin) & (dates <= end)
    return _annual_statistics(dates[mask], backtests[mask], benchmark[mask])


def price_to_return_1d(x: np.ndarray) -> np.ndarray:
    """1-D convenience wrapper around price_to_return for internal use here."""
    x = np.asarray(x, dtype=float)
    y = np.full_like(x, np.nan)
    y[1:] = x[1:] / x[:-1] - 1.0
    return y


def return_to_price_1d(r: np.ndarray) -> np.ndarray:
    """1-D convenience wrapper around return_to_price for internal use here."""
    r_filled = np.where(np.isnan(r), 0.0, r)
    return 100 * np.cumprod(1 + r_filled)

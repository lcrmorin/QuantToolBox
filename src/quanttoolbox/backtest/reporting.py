"""Backtest simulation engines and comprehensive performance reporting.

Ported from QuantToolBox/backtest/{generate_backtest,generate_backtest2,
backtest_reporting}.m

Translation notes:

- ``generate_backtest`` tracks actual shares between rebalances and funds
  trades and proportional costs from the same pre-trade wealth. Missing
  future prices do not change earlier allocations or valuations.
- ``backtest_reporting`` is entirely numeric in the original (it builds up
  a results struct); the MATLAB `disp`/printing that would normally
  accompany a report script isn't part of this function, so nothing was
  dropped here -- the returned ``BacktestReport`` dataclass holds every
  field the original struct held.
- Frequency auto-detection (daily/weekly/monthly, from the average gap
  between dates) is preserved exactly, including the original's
  hard failure (empty result) for irregular calendars.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from quanttoolbox.backtest.stats import (
    MonthlyStats,
    YearlyStats,
    _date_bounds,
    _detect_frequency,
    maximum_drawdown,
    monthly_statistics,
    price_to_return_1d,
    yearly_statistics,
)


@dataclass
class BacktestResult:
    backtest: np.ndarray  # (n_dates,) wealth index, base 100
    rebalancing: np.ndarray  # (n_dates, 2): [requested RB flag, effective RB flag]
    turnover: np.ndarray | None  # (n_dates,), only if transaction costs used
    transaction_costs: np.ndarray | None  # (n_dates,), only if transaction costs used


def generate_backtest(
    dates: pd.DatetimeIndex,
    weights: np.ndarray,
    prices: np.ndarray,
    rb_dates: pd.DatetimeIndex | np.ndarray,
    tc_bid_ask: np.ndarray | None = None,
) -> BacktestResult:
    """Simulate a buy-and-hold-between-rebalances portfolio backtest.

    On each rebalancing date, the portfolio is reset to the target
    `weights` for that date (using prices at that date), then held
    (drifting with asset prices) until the next rebalancing date.
    Target assets with unavailable/nonpositive current prices or missing
    weights are excluded and the remaining weights are normalized. An
    all-zero target holds cash. Missing prices for an already-held asset
    make that date's valuation unavailable and defer any requested trade;
    actual shares are retained until they can be valued again. Future prices
    never determine current eligibility.

    Actual shares are held between rebalances. With `tc_bid_ask`, the target
    allocation is funded from wealth after transaction costs: selling uses
    the bid rate and buying uses the ask rate. Initial allocation has no
    costs, matching the original convention. Signed weights are supported;
    if the cost equation has multiple feasible allocations, the one retaining
    the most wealth is used. Cost rates must lie in [0, 1). The final row is a terminal
    valuation marker and does not trigger a further rebalance.

    Original: backtest/generate_backtest.m

    Parameters
    ----------
    dates : full daily calendar of the backtest.
    weights : (n_dates, n_assets) target weights (only rows at rebalancing
        dates are used).
    prices : (n_dates, n_assets) asset price levels.
    rb_dates : rebalancing dates, either as a DatetimeIndex (subset of
        `dates`) or a boolean/0-1 mask array aligned with `dates`.
    tc_bid_ask : optional (n_assets,) or (n_assets, 2) [bid, ask] per-unit
        transaction cost rates.
    """
    dates = pd.DatetimeIndex(dates)
    weights = np.asarray(weights, dtype=float)
    prices = np.asarray(prices, dtype=float)
    n_dates = len(dates)
    if n_dates == 0 or weights.ndim != 2 or weights.shape != prices.shape:
        raise ValueError("weights and prices must have the same nonempty two-dimensional shape")
    if weights.shape[0] != n_dates or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("dates must be unique, increasing and aligned with weights/prices")
    n_assets = weights.shape[1]

    rb = np.zeros(n_dates, dtype=bool)
    if isinstance(rb_dates, pd.DatetimeIndex | pd.Series) or (
        isinstance(rb_dates, np.ndarray) and np.issubdtype(rb_dates.dtype, np.datetime64)
    ):
        rb[dates.isin(pd.DatetimeIndex(rb_dates))] = True
    else:
        rb_arr = np.asarray(rb_dates)
        if rb_arr.shape[0] == n_dates:
            rb = rb_arr.astype(bool)
        else:
            rb[rb_arr.astype(int)] = True
    rb[-1] = True  # Retain the terminal-period marker in the returned calendar.
    first = np.flatnonzero(rb)[0]
    rb_effective = np.zeros(n_dates, dtype=bool)

    use_tc = tc_bid_ask is not None
    costs = np.zeros((n_assets, 2))
    if use_tc:
        supplied = np.asarray(tc_bid_ask, dtype=float)
        if supplied.ndim == 2 and supplied.shape[1] == 2:
            costs = np.broadcast_to(supplied, (n_assets, 2))
        else:
            rates = np.broadcast_to(supplied.ravel(), (n_assets,))
            costs = np.column_stack([rates, rates])
        if not np.isfinite(costs).all() or np.any((costs < 0) | (costs >= 1)):
            raise ValueError("transaction cost rates must be finite and in [0, 1)")

    backtest = np.full(n_dates, np.nan)
    turnover = np.zeros(n_dates) if use_tc else None
    tc_series = np.zeros(n_dates) if use_tc else None
    if use_tc:
        turnover[:first] = np.nan
        tc_series[:first] = np.nan
    shares = np.zeros(n_assets)
    cash = 100.0

    for t in range(first, n_dates):
        price = prices[t]
        held = shares != 0
        if np.any(held & (~np.isfinite(price) | (price < 0))):
            # Keep the actual holdings. A later quote can restore valuation;
            # no future quote is used to change a past allocation.
            continue
        positions = np.zeros(n_assets)
        positions[held] = shares[held] * price[held]
        wealth = cash + positions.sum()

        if rb[t] and (t < n_dates - 1 or t == first):
            target = np.where(
                np.isfinite(weights[t]) & np.isfinite(price) & (price > 0), weights[t], 0.0
            )
            if np.any(target):
                total = target.sum()
                if total == 0:
                    raise ValueError("nonzero target weights must have a nonzero sum")
                target = target / total
            if wealth < 0:
                raise ValueError("cannot rebalance a portfolio with negative wealth")

            def trading_cost(
                equity: float, target: np.ndarray = target, positions: np.ndarray = positions
            ) -> float:
                trade = equity * target - positions
                return float(
                    np.maximum(-trade, 0) @ costs[:, 0] + np.maximum(trade, 0) @ costs[:, 1]
                )

            equity = wealth
            if use_tc and t != first and trading_cost(wealth) > 0:
                # The funding residual is convex and piecewise linear.
                # Always inspect trade-sign breakpoints from the right:
                # liquidation can be a zero root even when a positive,
                # less costly allocation exists (including nearby cases).
                crossings = np.divide(
                    positions, target, out=np.full(n_assets, np.nan), where=target != 0
                )
                crossings = np.unique(np.r_[0.0, crossings[(crossings > 0) & (crossings < wealth)]])
                upper = wealth
                for lower in crossings[::-1]:
                    if lower + trading_cost(lower) <= wealth:
                        break
                    upper = lower
                else:
                    raise ValueError("no self-financing allocation at these transaction costs")
                equity = brentq(
                    lambda value, wealth=wealth: value + trading_cost(value) - wealth,
                    lower,
                    upper,
                    xtol=1e-12,
                )
            new_positions = equity * target
            shares = np.divide(
                new_positions, price, out=np.zeros(n_assets), where=np.isfinite(price) & (price > 0)
            )
            cash = equity - new_positions.sum()
            rb_effective[t] = True
            if use_tc and t != first:
                turnover[t] = np.abs(new_positions - positions).sum() / wealth if wealth else 0.0
                tc_series[t] = trading_cost(equity)
            wealth = equity
        backtest[t] = wealth

    return BacktestResult(
        backtest=backtest,
        rebalancing=np.column_stack([rb, rb_effective]).astype(float),
        turnover=turnover,
        transaction_costs=tc_series,
    )


def generate_backtest_funded_unfunded(
    dates: pd.DatetimeIndex,
    weights_funded: np.ndarray | float,
    prices_funded: np.ndarray | float,
    weights_unfunded: np.ndarray | float,
    prices_unfunded: np.ndarray | float,
    rb_dates: pd.DatetimeIndex | np.ndarray,
) -> BacktestResult:
    """Simulate a backtest combining a "funded" (price-return) leg and an
    "unfunded" (excess-return, i.e. financed) leg, rebalanced together.

    Pass ``weights_funded=0`` (or ``weights_unfunded=0``) to disable that
    leg entirely, matching the original's scalar-zero sentinel convention.

    Original: backtest/generate_backtest2.m
    """
    dates = pd.DatetimeIndex(dates)
    n_dates = dates.shape[0]

    rb = np.zeros(n_dates, dtype=bool)
    if isinstance(rb_dates, pd.DatetimeIndex | pd.Series) or (
        isinstance(rb_dates, np.ndarray) and np.issubdtype(rb_dates.dtype, np.datetime64)
    ):
        rb[dates.isin(pd.DatetimeIndex(rb_dates))] = True
    else:
        rb_arr = np.asarray(rb_dates)
        if rb_arr.shape[0] == n_dates:
            rb = rb_arr.astype(bool)
        else:
            rb[rb_arr.astype(int)] = True
    rb[-1] = True

    rb_idx = np.where(rb)[0]
    n_rb = rb_idx.shape[0]
    rb_effective = np.zeros(n_dates, dtype=bool)

    def _prep(
        weights: np.ndarray | float, prices: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray, int]:
        if np.isscalar(weights) and weights == 0:
            return np.ones((n_dates, 1)), np.ones((n_dates, 1)), 1
        w = np.asarray(weights, dtype=float)
        p = np.asarray(prices, dtype=float)
        return w, p, w.shape[1]

    weights_funded, prices_funded, n_funded = _prep(weights_funded, prices_funded)
    weights_unfunded, prices_unfunded, n_unfunded = _prep(weights_unfunded, prices_unfunded)

    backtest = np.full(n_dates, np.nan)
    wealth = 100.0
    indx_t_begin = rb_idx[0]
    if indx_t_begin > 0:
        rb[:indx_t_begin] = False

    for i in range(n_rb - 1):
        rb_effective[indx_t_begin] = True
        indx_t_end = rb_idx[i + 1]
        indx_t = np.arange(indx_t_begin, indx_t_end + 1)

        w_funded = weights_funded[indx_t_begin, :]
        p_begin_funded = prices_funded[indx_t_begin, :]
        p_funded = prices_funded[indx_t, :] / p_begin_funded[None, :]
        n_units_funded = (wealth * w_funded) / p_funded[0, :]
        backtest_t = p_funded @ n_units_funded

        w_unfunded = weights_unfunded[indx_t_begin, :]
        wealth_unfunded_t = wealth * w_unfunded
        p_begin_unfunded = prices_unfunded[indx_t_begin, :]
        r_unfunded = prices_unfunded[indx_t, :] / p_begin_unfunded[None, :] - 1.0
        backtest_t = backtest_t + r_unfunded @ wealth_unfunded_t

        backtest[indx_t] = backtest_t
        wealth = backtest[indx_t[-1]]
        indx_t_begin = indx_t_end

    rebalancing = np.column_stack([rb, rb_effective]).astype(float)
    return BacktestResult(
        backtest=backtest, rebalancing=rebalancing, turnover=None, transaction_costs=None
    )


@dataclass
class BacktestReport:
    frequency_label: str
    frequency: int
    begin_date: int
    end_date: int
    time_period_years: float
    mu: np.ndarray
    mu_benchmark: float
    mu_risk_free: float
    mu_tracking_error: np.ndarray
    sigma: np.ndarray
    sigma_benchmark: float
    sigma_risk_free: float
    sigma_tracking_error: np.ndarray
    sharpe_ratio: np.ndarray
    sharpe_ratio_benchmark: float
    information_ratio: np.ndarray
    beta: np.ndarray
    rho: np.ndarray
    max_dd: np.ndarray
    max_dd_benchmark: float
    monthly_stats: MonthlyStats
    yearly_stats: YearlyStats
    yearly_stats_te: YearlyStats


def backtest_reporting(
    dates: pd.DatetimeIndex,
    backtest: np.ndarray,
    b_index: np.ndarray | None = None,
    r_index: np.ndarray | None = None,
    begin_date: pd.Timestamp | int = 0,
    end_date: pd.Timestamp | int = 0,
) -> BacktestReport | None:
    """Comprehensive performance report: annualized return/vol, Sharpe and
    information ratios, beta/correlation to a benchmark, maximum drawdown,
    and monthly/yearly breakdowns.

    Original: backtest/backtest_reporting.m

    Returns None if the input calendar's frequency can't be classified as
    daily/weekly/monthly (matching the original's early-return behavior).
    """
    dates = pd.DatetimeIndex(dates)
    backtest = np.asarray(backtest, dtype=float)
    if backtest.ndim == 1:
        backtest = backtest[:, None]
    n_dates = dates.shape[0]

    freq_result = _detect_frequency(dates)
    if freq_result is None:
        return None
    frequency, freq_label = freq_result

    begin, end = _date_bounds(dates, begin_date, end_date)

    use_benchmark = b_index is not None and not np.isscalar(b_index)
    if b_index is None or np.isscalar(b_index):
        b_index = np.full(n_dates, 100.0)
    else:
        b_index = np.asarray(b_index, dtype=float).flatten()
    if r_index is None or np.isscalar(r_index):
        r_index = np.full(n_dates, 100.0)
    else:
        r_index = np.asarray(r_index, dtype=float).flatten()

    monthly_stats, yearly_stats = monthly_statistics(dates, backtest, begin, end)
    yearly_stats_te = yearly_statistics(dates, backtest, b_index, begin, end)

    valid_bt = ~np.isnan(backtest).all(axis=1)
    first_valid = np.argmax(valid_bt)
    last_valid = n_dates - 1 - np.argmax(valid_bt[::-1])
    begin = max(begin, dates[first_valid])
    end = min(end, dates[last_valid])

    if use_benchmark:
        valid_b = ~np.isnan(b_index)
        first_valid_b = np.argmax(valid_b)
        last_valid_b = n_dates - 1 - np.argmax(valid_b[::-1])
        begin = max(begin, dates[first_valid_b])
        end = min(end, dates[last_valid_b])

    mask = (dates >= begin) & (dates <= end)
    dates_m = dates[mask]
    backtest_m = backtest[mask]
    b_index_m = b_index[mask]
    r_index_m = r_index[mask]

    dt_years = (dates_m[-1] - dates_m[0]).days / 365.25

    mu = (backtest_m[-1, :] / backtest_m[0, :]) ** (1 / dt_years) - 1.0
    mu_r = (r_index_m[-1] / r_index_m[0]) ** (1 / dt_years) - 1.0
    if use_benchmark:
        mu_b = (b_index_m[-1] / b_index_m[0]) ** (1 / dt_years) - 1.0
        mu_te = ((backtest_m[-1, :] / backtest_m[0, :]) / (b_index_m[-1] / b_index_m[0])) ** (
            1 / dt_years
        ) - 1.0
    else:
        mu_b, mu_te = np.nan, np.full(backtest_m.shape[1], np.nan)

    r_bt = price_to_return_1d_columns(backtest_m)
    r_r = price_to_return_1d(r_index_m)
    r_b = price_to_return_1d(b_index_m)
    e = r_bt - r_b[:, None]

    sigma = np.sqrt(frequency) * np.nanstd(r_bt, axis=0, ddof=1)
    sigma_r = np.sqrt(frequency) * np.nanstd(r_r, ddof=1)
    if use_benchmark:
        sigma_b = np.sqrt(frequency) * np.nanstd(r_b, ddof=1)
        sigma_te = np.sqrt(frequency) * np.nanstd(e, axis=0, ddof=1)
    else:
        sigma_b, sigma_te = np.nan, np.full(backtest_m.shape[1], np.nan)

    sharpe_ratio = (mu - mu_r) / sigma
    with np.errstate(invalid="ignore", divide="ignore"):
        if use_benchmark:
            sharpe_ratio_b = (mu_b - mu_r) / sigma_b
            information_ratio = mu_te / sigma_te
        else:
            sharpe_ratio_b, information_ratio = np.nan, np.full(backtest_m.shape[1], np.nan)

    joint_r = np.column_stack([r_b, r_bt])
    valid_r = ~np.isnan(joint_r).any(axis=1)
    joint_r = joint_r[valid_r]
    cov = np.cov(joint_r, rowvar=False)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = cov[1:, 0] / cov[0, 0]
        rho = cov[1:, 0] / (np.sqrt(cov[0, 0]) * np.sqrt(np.diag(cov)[1:]))

    max_dd, *_ = maximum_drawdown(backtest_m, relative=True)
    if use_benchmark:
        max_dd_b_arr, *_ = maximum_drawdown(b_index_m[:, None], relative=True)
        max_dd_b: float = float(max_dd_b_arr[0])
    else:
        max_dd_b = float("nan")

    return BacktestReport(
        frequency_label=freq_label,
        frequency=frequency,
        begin_date=int(dates_m[0].year * 10000 + dates_m[0].month * 100 + dates_m[0].day),
        end_date=int(dates_m[-1].year * 10000 + dates_m[-1].month * 100 + dates_m[-1].day),
        time_period_years=dt_years,
        mu=mu,
        mu_benchmark=mu_b,
        mu_risk_free=mu_r,
        mu_tracking_error=mu_te,
        sigma=sigma,
        sigma_benchmark=sigma_b,
        sigma_risk_free=sigma_r,
        sigma_tracking_error=sigma_te,
        sharpe_ratio=sharpe_ratio,
        sharpe_ratio_benchmark=sharpe_ratio_b,
        information_ratio=information_ratio,
        beta=beta,
        rho=rho,
        max_dd=max_dd,
        max_dd_benchmark=max_dd_b,
        monthly_stats=monthly_stats,
        yearly_stats=yearly_stats,
        yearly_stats_te=yearly_stats_te,
    )


def price_to_return_1d_columns(x: np.ndarray) -> np.ndarray:
    """Column-wise version of price_to_return_1d for a 2-D (n_dates, n_cols) array."""
    y = np.full_like(x, np.nan)
    y[1:, :] = x[1:, :] / x[:-1, :] - 1.0
    return y

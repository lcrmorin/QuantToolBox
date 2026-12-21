"""Price/return series conversion: simple returns, cumulative price indices,
funded/unfunded conversions, and capitalized LIBOR indices.

Ported from QuantToolBox/backtest/{price2return,return2price,
price2unfunded,unfunded2price,capitalized_libor,capitalized_libor_plus}.m

Translation notes:

- ``price2return2.m`` in the original is dead/incomplete code (it
  references undefined variables ``Dates``/``day_of_week`` and shares its
  function name with ``price2return.m``, so it could never have been
  called under normal MATLAB name resolution) -- it is NOT ported here.
- ``lagn``/``lag1`` (n-period lag) are replaced by array slicing
  (``arr[:-n]``) or ``pandas.Series.shift(n)`` where a NaN-padded result is
  wanted.
- ``findnomiss``/``fillmiss(..., 4)`` (MATLAB: find first/last non-missing
  row per column, forward/back-fill gaps) map to pandas' ``.ffill()`` /
  ``.bfill()`` plus ``first_valid_index()`` / ``last_valid_index()``.
- All functions accept and return 2-D arrays (rows = dates, columns =
  assets) to match the original's column-oriented convention, even for a
  single series -- pass a (n, 1) array or reshape as needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def price_to_return(x: np.ndarray, n_lags: int = 1) -> np.ndarray:
    """Simple (arithmetic) returns over n_lags periods: x[t]/x[t-n] - 1.

    Original: backtest/price2return.m
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    y = np.full_like(x, np.nan)
    y[n_lags:] = x[n_lags:] / x[:-n_lags] - 1.0
    return y


def return_to_price(x: np.ndarray, keep_interior_nan: bool = False) -> np.ndarray:
    """Convert a return series back into a cumulative price index starting
    at 100, handling leading/trailing NaN gaps per column.

    Original: backtest/return2price.m

    Parameters
    ----------
    keep_interior_nan : if True, interior single-period gaps in the input
        (immediately after the first valid observation) are preserved as
        NaN in the output rather than treated as a zero return.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    r, c = x.shape

    x_filled = np.where(np.isnan(x), 0.0, x)
    y = 100 * np.cumprod(1 + x_filled, axis=0)

    for j in range(c):
        col = x[:, j]
        valid = np.where(~np.isnan(col))[0]
        if valid.size == 0:
            y[:, j] = np.nan
            continue
        fnm, lnm = valid[0], valid[-1]
        if fnm >= 2:
            y[: fnm - 1, j] = np.nan
        if lnm < r - 1:
            y[lnm + 1 :, j] = np.nan

    if keep_interior_nan:
        for j in range(c):
            col = x[:, j]
            valid = np.where(~np.isnan(col))[0]
            if valid.size == 0:
                continue
            fnm = valid[0]
            missing = np.isnan(col)
            if fnm >= 1:
                missing[fnm - 1] = False
            y[missing, j] = np.nan

    # renormalize each column to start at 100 from its first valid value
    for j in range(c):
        valid = np.where(~np.isnan(y[:, j]))[0]
        if valid.size > 0:
            y[:, j] = 100 * y[:, j] / y[valid[0], j]

    return y


def _fill_missing_ffill_bfill(x: np.ndarray) -> np.ndarray:
    """Forward-fill then back-fill NaN gaps (MATLAB fillmiss(x, 4))."""
    df = pd.DataFrame(x)
    return df.ffill().bfill().to_numpy()


def _first_last_valid(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column index of first/last non-NaN row (MATLAB findnomiss)."""
    r, c = x.shape
    fnm = np.zeros(c, dtype=int)
    lnm = np.zeros(c, dtype=int)
    for j in range(c):
        valid = np.where(~np.isnan(x[:, j]))[0]
        fnm[j] = valid[0] if valid.size else -1
        lnm[j] = valid[-1] if valid.size else -1
    return fnm, lnm


def _convert_funding(
    prices: np.ndarray, libor_index: np.ndarray, sign: int, method: int
) -> np.ndarray:
    if method not in (1, 2):
        raise ValueError("method must be 1 or 2")
    prices = np.asarray(prices, dtype=float)
    if prices.ndim == 1:
        prices = prices[:, None]
    funding = np.asarray(libor_index, dtype=float)
    if funding.ndim == 1:
        funding = funding[:, None]
    if prices.ndim != 2 or funding.ndim != 2 or funding.shape[0] != prices.shape[0]:
        raise ValueError("prices and libor_index must have the same number of rows")
    funding = np.broadcast_to(funding, prices.shape)
    filled = _fill_missing_ffill_bfill(prices)
    result = np.full_like(prices, np.nan)
    for j in range(prices.shape[1]):
        available = np.flatnonzero(np.isfinite(prices[:, j]))
        if available.size == 0:
            continue
        start, end = available[0], available[-1]
        common = np.flatnonzero(np.isfinite(funding[start : end + 1, j]))
        if common.size == 0:
            continue
        start += common[0]
        result[start, j] = 100.0
        asset_returns = price_to_return(filled[start : end + 1, j])[1:, 0]
        funding_returns = price_to_return(funding[start : end + 1, j])[1:, 0]
        # Only the initial index level is known without a preceding return.
        # A later unknown financing return prevents subsequent compounding.
        result[start + 1 : end + 1, j] = 100 * np.cumprod(
            1 + asset_returns + sign * funding_returns
        )
    if method == 2:
        result[~np.isfinite(prices)] = np.nan
    return result


def price_to_unfunded(
    funded_prices: np.ndarray, libor_index: np.ndarray, method: int = 1
) -> np.ndarray:
    """Subtract the funding return from each funded price return.

    Each column starts at 100 at its first jointly available asset/funding
    observation. An entirely missing funding series produces NaNs. Funding
    gaps are not filled: an unknown funding return makes that and subsequent
    cumulative values unavailable. Asset-price gaps retain the original
    forward-fill convention; method=1 masks outside the asset's valid range,
    while method=2 also masks its interior missing observations.

    Original: backtest/price2unfunded.m
    """
    return _convert_funding(funded_prices, libor_index, -1, method)


def unfunded_to_price(
    unfunded_prices: np.ndarray, libor_index: np.ndarray, method: int = 1
) -> np.ndarray:
    """Add the funding return to each unfunded price return.

    Uses the same availability and missing-funding policy as
    ``price_to_unfunded``; unavailable financing never becomes a zero return.

    Original: backtest/unfunded2price.m
    """
    return _convert_funding(unfunded_prices, libor_index, 1, method)


def capitalized_libor(
    dates: pd.DatetimeIndex, libor_rates: np.ndarray, method: int = 1
) -> np.ndarray:
    """Build a capitalized (compounding) index from a LIBOR-style annualized
    rate series, using actual/365.25 day-count compounding.

    Original: backtest/capitalized_libor.m
    """
    dates = pd.DatetimeIndex(dates)
    libor_rates = np.asarray(libor_rates, dtype=float)
    if libor_rates.ndim == 1:
        libor_rates = libor_rates[:, None]

    n_dates, n_cols = libor_rates.shape
    day_nums = (dates - dates[0]).days.to_numpy()

    if method == 2:
        indx_missing = np.isnan(libor_rates)
    else:
        fnm, lnm = _first_last_valid(libor_rates)

    rates_filled = _fill_missing_ffill_bfill(libor_rates)
    rates_filled = np.where(np.isnan(rates_filled), 0.0, rates_filled)

    libor_index = np.zeros((n_dates, n_cols))
    libor_index[0, :] = 100.0
    for t in range(1, n_dates):
        dt = (day_nums[t] - day_nums[t - 1]) / 365.25
        libor_index[t, :] = libor_index[t - 1, :] * (1 + rates_filled[t - 1, :] * dt)

    if method == 2:
        libor_index[indx_missing] = np.nan
    else:
        for j in range(n_cols):
            if fnm[j] > 0:
                libor_index[: fnm[j], j] = np.nan
            if lnm[j] < n_dates - 1:
                libor_index[lnm[j] + 1 :, j] = np.nan

    return libor_index


def capitalized_libor_plus(
    dates: pd.DatetimeIndex, libor_index: np.ndarray, plus: np.ndarray
) -> np.ndarray:
    """Build a capitalized "LIBOR + spread" index from an existing LIBOR
    index and a per-series spread (in annualized terms).

    Starts at the first available funding observation. Entirely unavailable
    funding produces NaNs; a subsequent funding gap makes cumulative values
    unavailable from that point onward instead of assuming a zero return.

    Original: backtest/capitalized_libor_plus.m
    """
    dates = pd.DatetimeIndex(dates)
    day_nums = (dates - dates[0]).days.to_numpy()
    n_dates = dates.shape[0]

    libor_index = np.asarray(libor_index, dtype=float).flatten()
    plus = np.atleast_1d(np.asarray(plus, dtype=float))
    n_cols = plus.shape[0]

    if libor_index.size != n_dates:
        raise ValueError("libor_index must have one observation per date")
    libor_index_plus = np.full((n_dates, n_cols), np.nan)
    valid = np.flatnonzero(np.isfinite(libor_index))
    if valid.size == 0:
        return libor_index_plus
    first = valid[0]
    libor_index_plus[first] = 100.0
    for t in range(first + 1, n_dates):
        dt = (day_nums[t] - day_nums[t - 1]) / 365.25
        funding_return = libor_index[t] / libor_index[t - 1] - 1.0
        libor_index_plus[t] = libor_index_plus[t - 1] * (1 + funding_return + plus * dt)
    return libor_index_plus

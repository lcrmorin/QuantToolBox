#!/usr/bin/env python3
"""Read-only reproductions for the 2026-12-20 QuantToolBox backtest review.

Run with the review environment:
    /tmp/hsf-fix-env/bin/python /tmp/hsf-merge-20261220/package-review-backtest.py

An optional first argument selects another QuantToolBox checkout. No package
source or test files are modified. Assertions confirm the observed defects;
they intentionally fail once a defect has been corrected.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings

PACKAGE = (
    Path(sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else Path("/Users/lucasmorin/Desktop/hsf_project/QuantToolBox")
)
sys.path.insert(0, str(PACKAGE / "src"))

import numpy as np
import pandas as pd

import quanttoolbox.backtest.reporting as reporting
from quanttoolbox.backtest.returns import (
    capitalized_libor_plus,
    price_to_unfunded,
    unfunded_to_price,
)
from quanttoolbox.backtest.stats import monthly_statistics, yearly_statistics


def emit(finding: str, **details: object) -> None:
    print(json.dumps({"finding": finding, **details}, indent=2, allow_nan=False))


assert Path(reporting.__file__).resolve().is_relative_to(PACKAGE.resolve())
print(f"Reviewing canonical source: {reporting.__file__}")

# Primary 1: the documented simulator holds actual units between rebalances.
# reporting.py:166-177 compares units in a freshly normalized price basis.
dates3 = pd.bdate_range("2023-01-02", periods=3)
result = reporting.generate_backtest(
    dates3,
    np.ones((3, 1)),
    np.array([[100.0], [200.0], [200.0]]),
    dates3[[0, 1]],
    tc_bid_ask=np.array([0.01]),
)
assert np.allclose(result.backtest, [100.0, 199.0, 199.0])
assert np.allclose(result.turnover, [0.0, 0.5, 0.0])
assert np.allclose(result.transaction_costs, [0.0, 1.0, 0.0])
emit(
    "P1: transaction costs charged although no shares need trading",
    source="src/quanttoolbox/backtest/reporting.py:166-177",
    inputs={"prices": [100, 200, 200], "weights": [1, 1, 1], "rebalance_rows": [0, 1], "cost_rate": 0.01},
    expected_wealth=[100, 200, 200],
    actual_wealth=result.backtest.tolist(),
    expected_turnover=[0, 0, 0],
    actual_turnover=result.turnover.tolist(),
    actual_costs=result.transaction_costs.tolist(),
    explanation="A 100% single-asset portfolio still holds the same shares after the price doubles.",
    reproduced=True,
)

# Primary 2: documentation only excludes unavailable prices at rebalance time.
# reporting.py:151-159 also looks at the NEXT rebalance's price.
weights = np.full((3, 2), 0.5)
complete_prices = np.array([[100.0, 100.0], [80.0, 100.0], [80.0, 100.0]])
future_missing_prices = complete_prices.copy()
future_missing_prices[-1, 0] = np.nan
complete = reporting.generate_backtest(dates3, weights, complete_prices, dates3[[0]])
future_missing = reporting.generate_backtest(dates3, weights, future_missing_prices, dates3[[0]])
assert np.allclose(complete.backtest, [100, 90, 90])
assert np.allclose(future_missing.backtest, [100, 100, 100])
assert complete.backtest[1] != future_missing.backtest[1]
emit(
    "P1: future missing prices change already observed performance",
    source="src/quanttoolbox/backtest/reporting.py:151-159",
    inputs={"weights": [0.5, 0.5], "prices_complete": complete_prices.tolist(), "only_change": "last row, first asset becomes NaN"},
    complete_wealth=complete.backtest.tolist(),
    future_missing_wealth=future_missing.backtest.tolist(),
    expected_row_1_wealth_in_both_runs=90,
    actual_row_1_wealth_with_future_missing_price=float(future_missing.backtest[1]),
    explanation="Earlier portfolio values must not change when only a later price becomes unavailable; no assumption about the correct missing final valuation is needed.",
    reproduced=True,
)

# Primary 3: annual beta should regress portfolio returns on benchmark returns.
# stats.py:350 divides by portfolio variance instead of benchmark variance.
dates5 = pd.bdate_range("2023-01-02", periods=5)
benchmark_returns = np.array([0.0, 0.01, -0.01, 0.02, -0.02])
benchmark = 100 * np.cumprod(1 + benchmark_returns)
portfolio = 100 * np.cumprod(1 + 2 * benchmark_returns)
yearly = yearly_statistics(dates5, portfolio, benchmark)
assert np.allclose(yearly.beta, 0.5)
emit(
    "P2: yearly beta divides by the wrong variance",
    source="src/quanttoolbox/backtest/stats.py:350",
    inputs={"benchmark_returns": benchmark_returns.tolist(), "portfolio_returns": (2 * benchmark_returns).tolist()},
    expected_beta=2,
    actual_beta=float(yearly.beta[0, 0]),
    reproduced=True,
)

# Primary 4: a single reporting period should use a consistent return sample.
# stats.py:195-197 inserts weekends; stats.py:269/337 still uses sqrt(260).
dates7 = pd.bdate_range("2023-01-02", periods=7)
prices7 = np.array([100.0, 101.0, 100.0, 102.0, 101.0, 103.0, 102.0])
observed_returns = prices7[1:] / prices7[:-1] - 1
expected_sigma = float(np.sqrt(260) * np.std(observed_returns, ddof=1))
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    report = reporting.backtest_reporting(dates7, prices7)
assert report is not None
assert np.isclose(report.sigma[0], expected_sigma)
assert report.yearly_stats.sigma[0, 0] < expected_sigma
assert not np.isclose(report.yearly_stats.sigma[0, 0], expected_sigma)
emit(
    "P2: annual volatility is diluted by inserted weekend zero returns",
    source="src/quanttoolbox/backtest/stats.py:195-197,269,337",
    inputs={"dates": dates7.strftime("%Y-%m-%d").tolist(), "prices": prices7.tolist()},
    expected_sigma_from_observed_business_day_returns=expected_sigma,
    actual_headline_sigma=float(report.sigma[0]),
    actual_yearly_sigma=float(report.yearly_stats.sigma[0, 0]),
    explanation="The headline and annual breakdown cover the same seven observations. The latter silently inserts two weekend zero returns before applying sqrt(260).",
    reproduced=True,
)

# Secondary 5: stats module explicitly documents integer YYYYMMDD bounds.
# stats.py:217-218/296-297 and reporting.py:344-345 use pd.Timestamp(int).
prices3 = np.array([100.0, 101.0, 102.0])
monthly_int, _ = monthly_statistics(dates3, prices3, 20230102, 20230104)
yearly_int = yearly_statistics(dates3, prices3, prices3, 20230102, 20230104)
assert monthly_int.years.tolist() == [1970]
assert yearly_int.years.tolist() == [1970]
assert np.isnan(monthly_int.mu).all()
assert np.isnan(yearly_int.mu).all()
try:
    reporting.backtest_reporting(dates3, prices3, begin_date=20230102, end_date=20230104)
except IndexError as exc:
    report_error = f"{type(exc).__name__}: {exc}"
else:
    raise AssertionError("Expected the documented integer-bound report failure")
emit(
    "P2, secondary: documented YYYYMMDD integers are parsed as nanoseconds",
    source="src/quanttoolbox/backtest/stats.py:217-218,296-297; src/quanttoolbox/backtest/reporting.py:344-345",
    inputs={"begin_date": 20230102, "end_date": 20230104, "prices": prices3.tolist()},
    expected_years=[2023],
    expected_return=0.02,
    actual_monthly_years=monthly_int.years.tolist(),
    actual_yearly_years=yearly_int.years.tolist(),
    actual_returns="NaN",
    actual_report_error=report_error,
    actual_integer_interpretation=str(pd.Timestamp(20230102)),
    reproduced=True,
)

# Secondary 6: an unavailable funding series is distinct from a zero rate.
# returns.py:144/185 discards the asset return when the funding return is NaN;
# returns.py:259-265 treats an entirely missing LIBOR index as a zero rate.
asset_prices = np.array([100.0, 110.0, 121.0])
missing_funding = np.full((3, 1), np.nan)
unfunded = price_to_unfunded(asset_prices, missing_funding)
funded = unfunded_to_price(asset_prices, missing_funding)
spread_index = capitalized_libor_plus(dates3, missing_funding, np.array([0.0]))
assert np.allclose(unfunded.ravel(), [100, 100, 100])
assert np.allclose(funded.ravel(), [100, 100, 100])
assert np.allclose(spread_index.ravel(), [100, 100, 100])
emit(
    "P2, secondary: entirely missing funding data fabricates flat performance",
    source="src/quanttoolbox/backtest/returns.py:144,185,259-265",
    inputs={"asset_prices": asset_prices.tolist(), "funding_index": "three NaNs", "spread": 0.0},
    expected="Preserve unavailable results or reject the missing funding input explicitly; do not report a known flat path.",
    actual_price_to_unfunded=unfunded.ravel().tolist(),
    actual_unfunded_to_price=funded.ravel().tolist(),
    actual_capitalized_libor_plus=spread_index.ravel().tolist(),
    explanation="Even if a zero-funding fallback were intended, the first two conversions should preserve the asset's 10% period returns rather than erase them.",
    reproduced=True,
)

print("All six reported behaviors reproduced; no package files were edited.")

"""Compare complete rolling-volatility calls, including adapter construction."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from quanttoolbox.stats.distributions import inverse_gaussian_cdf
from quanttoolbox.stats.moments import rolling_correlation, rolling_volatility

ROOT = Path(__file__).resolve().parents[2]
BASE = "e93ff12042143e8c01afa2df652dc05e6e0c0dcc"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    source = subprocess.check_output(
        ["git", "show", f"{BASE}:src/quanttoolbox/stats/moments.py"], cwd=ROOT, text=True
    )
    original = {}
    exec(compile(source, "baseline_moments.py", "exec"), original)
    rng = np.random.default_rng(591)
    returns = rng.normal(0.0001, 0.01, (6000, 4))
    missing = returns.copy()
    missing[rng.random(missing.shape) < 0.12] = np.nan
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    results = []
    for label, values, method in [
        ("returns", returns, 0),
        ("missing", missing, 0),
        ("prices", prices, 1),
    ]:
        old_fun = original["rolling_volatility"]
        old, new = old_fun(values, 60, method), rolling_volatility(values, 60, method)
        np.testing.assert_allclose(new, old, rtol=1e-10, atol=1e-13, equal_nan=True)
        old_times, new_times = [], []
        for _ in range(5):
            for fn, times in [(old_fun, old_times), (rolling_volatility, new_times)]:
                started = time.perf_counter()
                fn(values, 60, method)
                times.append(time.perf_counter() - started)
        results.append(
            {
                "case": label,
                "shape": list(values.shape),
                "n_lags": 60,
                "method": method,
                "old_seconds": old_times,
                "new_seconds": new_times,
                "median_speedup": median(old_times) / median(new_times),
                "max_absolute_difference": float(np.nanmax(np.abs(old - new))),
            }
        )
    x = 1e9 + np.arange(12.0)
    y = 2e9 + 2 * np.arange(12.0)
    correlation = {
        "local": rolling_correlation(x, y, 4)[0][4:, 0].tolist(),
        "pandas": pd.Series(x).rolling(5, min_periods=2).corr(pd.Series(y)).iloc[4:].tolist(),
        "expected": 1.0,
    }
    report = {
        "baseline": BASE,
        "python": sys.version,
        "versions": {name: version(name) for name in ("numpy", "scipy", "pandas")},
        "timing_scope": "one warm-up, five paired repeats, complete calls; imports cached",
        "rolling_volatility": results,
        "rolling_correlation_counterexample": correlation,
        "inverse_gaussian_concentrated_cdf": inverse_gaussian_cdf([0.9, 1, 1.1], 1, 1000).tolist(),
        "source_files": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "src/quanttoolbox/stats").glob("*.py")
        },
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({row["case"]: row["median_speedup"] for row in results}))


if __name__ == "__main__":
    main()

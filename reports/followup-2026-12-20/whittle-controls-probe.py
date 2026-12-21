"""Compare only Whittle fits on the teaching series and frozen pilot origins."""

import hashlib
import importlib.util
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from quanttoolbox.config import EstimationConfig
from quanttoolbox.econometrics.whittle import whittle_local_linear_trend

ROOT = Path(__file__).resolve().parents[3]
source = ROOT / "QuantToolBox/src/quanttoolbox/econometrics/whittle.py"
before = Path(__file__).with_name("whittle-controls-before.py")
spec = importlib.util.spec_from_file_location("whittle_before_controls", before)
legacy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = legacy
spec.loader.exec_module(legacy)


def fit_one(function, y, sv, config=None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(y, sv, config=config)
    return {
        "converged": bool(result.converged),
        "theta": result.theta.tolist(),
        "sum_log_l": float(result.sum_log_l),
        "warnings": [str(w.message) for w in caught],
    }


ce = np.array([57.8, 58.4, 57.9, 55.1, 51.6, 48.3, 47.1, 46.1, 44.4, 42.7, 41.4, 40.2, 41.9, 45.0])
configs = [
    ("legacy_default", legacy.whittle_local_linear_trend, None),
    ("current_default", whittle_local_linear_trend, None),
    ("current_requested", whittle_local_linear_trend, EstimationConfig(tol=1e-6, max_iters=600)),
]
answer = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "before_source_sha256": hashlib.sha256(before.read_bytes()).hexdigest(),
    "teaching_14_points": {},
    "pilot_22_origins": {},
}
for label, function, config in configs:
    answer["teaching_14_points"][label] = fit_one(function, ce, np.ones(3), config)

path = ROOT / "hsf-notebooks/data/chap8_anthropogenic_ghg1.xlsx"
if len(sys.argv) > 2:
    series = json.loads(Path(sys.argv[2]).read_text())
    assert series["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    years = np.array(series["years"], dtype=int)
    y = np.array(series["y"], dtype=float)
else:
    df = pd.read_excel(path)
    df = df.loc[
        (df.country == "World") & (df.year >= 1960),
        ["year", "fossil_emissions_excluding_carbonation"],
    ].sort_values("year")
    years = df.year.to_numpy(dtype=int)
    y = df.iloc[:, 1].to_numpy(dtype=float) / 1000
answer["data_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
assert np.all(np.diff(years) == 1) and np.isfinite(y).all()
for label, function, config in configs:
    rows = []
    for i in np.flatnonzero(years >= 2000):
        training = y[:i]
        scale = max(float(np.std(np.diff(training))), 0.01)
        fits = [
            fit_one(function, training, scale * np.array(m), config)
            for m in [[1.0, 0.5, 0.1], [0.1, 1.0, 0.1]]
        ]
        ok = [
            r
            for r in fits
            if r["converged"] and np.isfinite(r["theta"]).all() and np.isfinite(r["sum_log_l"])
        ]
        rows.append({"forecast_year": int(years[i]), "fits": fits, "usable": bool(ok)})
    answer["pilot_22_origins"][label] = {
        "usable_origins": sum(r["usable"] for r in rows),
        "successful_fits": sum(f["converged"] for r in rows for f in r["fits"]),
        "rows": rows,
    }
assert answer["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
Path(sys.argv[1]).write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n")
print(
    json.dumps(
        {
            "python": answer["python"],
            "teaching": answer["teaching_14_points"],
            "pilot": {
                k: {a: b for a, b in v.items() if a != "rows"}
                for k, v in answer["pilot_22_origins"].items()
            },
        },
        indent=2,
    )
)

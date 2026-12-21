"""Compare regression implementations on fixed, reproducible workloads.

Run with the checkout's src directory on PYTHONPATH and one BLAS thread:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
        reports/integration-2026-12-21/regression_benchmark.py --output /tmp/result.json

The legacy ridge code is read from the recorded Git revision. Timings include
each public call's validation and decomposition/model setup, after import and
one warm-up. They are shared-host measurements, not universal speed guarantees.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from quanttoolbox.stats.regression import lasso as lasso_module
from quanttoolbox.stats.regression import ridge as ridge_module

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "762ca07d202fe1e73de9d99dcdf440b82c362261"


def paired_timings(before, after, repeats=5):
    before_result, after_result = before(), after()
    durations = {"before": [], "after": []}
    for i in range(repeats):
        calls = [("before", before), ("after", after)]
        if i % 2:
            calls.reverse()
        for label, fn in calls:
            start = time.perf_counter()
            fn()
            durations[label].append(time.perf_counter() - start)
    medians = {label: float(np.median(values)) for label, values in durations.items()}
    return (
        {
            "seconds": durations,
            "median_seconds": medians,
            "median_speed_ratio": medians["before"] / medians["after"],
        },
        before_result,
        after_result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for module in (ridge_module, lasso_module):
        assert Path(module.__file__).resolve().is_relative_to(ROOT / "src")
    assert os.environ.get("OPENBLAS_NUM_THREADS") == "1"
    assert os.environ.get("OMP_NUM_THREADS") == "1"
    old_source = subprocess.check_output(
        ["git", "show", f"{BASELINE}:src/quanttoolbox/stats/regression/ridge.py"],
        cwd=ROOT,
        text=True,
    )
    old = {"__name__": "legacy_ridge_reference"}
    exec(compile(old_source, "legacy_ridge_reference.py", "exec"), old)
    rng = np.random.default_rng(20261221)
    x = rng.normal(size=(300, 20))
    y = x @ rng.normal(size=20) + rng.normal(size=300) * 0.1
    cases = {}
    for label, grid in [("ridge_single", 2.0), ("ridge_grid_80", np.geomspace(0.01, 100, 80))]:
        timing, before, after = paired_timings(
            lambda grid=grid: old["ridge"](y, x, grid),
            lambda grid=grid: ridge_module.ridge(y, x, grid),
        )
        for a, b in zip(before, after, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)
        timing.update(
            shape=list(x.shape),
            penalties=int(np.size(grid)),
            coefficient_max_abs_difference=float(np.max(np.abs(before[0] - after[0]))),
        )
        cases[label] = timing
    targets = np.array([0.25, 0.5, 0.75, 1.0])
    timing, before, after = paired_timings(
        lambda: old["ridge_tau_targeted"](y, x, targets, relative=True),
        lambda: ridge_module.ridge_tau_targeted(y, x, targets, relative=True),
    )
    for a, b in zip(before, after, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)
    timing.update(shape=list(x.shape), penalties=10000, targets=targets.tolist())
    cases["ridge_budget_default_grid"] = timing
    for label, shape in [("lasso_teaching_size", (120, 12)), ("lasso_correlated", (600, 50))]:
        x = rng.normal(size=shape)
        x[:, 1 : min(10, shape[1])] += 0.7 * x[:, :1]
        beta = np.zeros(shape[1])
        beta[:3] = [2.0, -1.0, 0.5]
        y = x @ beta + rng.normal(size=shape[0]) * 0.1
        positive = np.geomspace(np.max(np.abs(x.T @ y)), 0.1, 80)
        # Include unsorted, repeated and zero penalties in the public call.
        grid = np.r_[positive[30:][::-1], 0.0, positive[:30], positive[[10, 30]]]
        timing, before, after = paired_timings(
            lambda x=x, y=y, grid=grid: np.array(
                [lasso_module.lasso_fit(y, x, lam).beta for lam in grid]
            ),
            lambda x=x, y=y, grid=grid: (
                lasso_module.lasso_regularization_path(
                    y, x, grid, backend="sklearn", n_iters=10000
                ).beta
            ),
        )
        fitted_before, fitted_after = x @ before.T, x @ after.T
        objective_before = 0.5 * np.sum((y[:, None] - fitted_before) ** 2, axis=0)
        objective_after = 0.5 * np.sum((y[:, None] - fitted_after) ** 2, axis=0)
        objective_before += grid * np.abs(before).sum(axis=1)
        objective_after += grid * np.abs(after).sum(axis=1)
        np.testing.assert_allclose(fitted_before, fitted_after, atol=2e-6)
        np.testing.assert_allclose(objective_before, objective_after, atol=1e-8)
        timing.update(
            shape=list(shape),
            penalties=len(grid),
            prediction_max_abs_difference=float(np.max(np.abs(fitted_before - fitted_after))),
            objective_max_abs_difference=float(np.max(np.abs(objective_before - objective_after))),
        )
        cases[label] = timing
    source_files = [Path(m.__file__).resolve() for m in (ridge_module, lasso_module)]
    report = {
        "baseline_ref": BASELINE,
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ["numpy", "scipy", "scikit-learn"]},
        "source_files": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_files
        },
        "threads": {name: os.environ[name] for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]},
        "timing_scope": "Five paired repeats after one warm-up; full public call, imports cached.",
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: row["median_speed_ratio"] for name, row in cases.items()}, indent=2))


if __name__ == "__main__":
    main()

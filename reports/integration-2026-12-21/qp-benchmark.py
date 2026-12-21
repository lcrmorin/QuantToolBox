"""Compare portfolio QP reuse with one-shot solves, including construction.

Run from the repository root with its src directory on PYTHONPATH. This is a
bounded engineering comparison, not a financial model validation experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from quanttoolbox.portfolio import mean_variance as mvo
from quanttoolbox.portfolio import tracking_error as te


def one_shot_mvo_solver(mu, cov, **kwargs):
    def solve(gamma, *, warm_start=True):
        return mvo.mvo_portfolio(mu, cov, gamma, **kwargs)

    return solve


def one_shot_te_solver(benchmark, mu, cov, **kwargs):
    def solve(gamma, *, warm_start=True):
        return te.te_portfolio(benchmark, mu, cov, gamma, **kwargs)

    return solve


def workload(kind, n, points):
    rng = np.random.default_rng(20261221 + n)
    factors = rng.normal(size=(n, 4))
    cov = 0.003 * factors @ factors.T + np.diag(rng.uniform(0.02, 0.05, n))
    mu = rng.uniform(0.02, 0.09, n)
    benchmark = np.ones(n) / n
    constraints = dict(lb=0, ub=max(0.65 if n == 4 else 0.15, 1 / n))
    gammas = np.linspace(0.0, 3.0, points)
    if kind == "mvo_frontier":
        call = lambda: mvo.mvo_frontier(mu, cov, gammas, **constraints)
        baseline = lambda: [mvo.mvo_portfolio(mu, cov, g, **constraints) for g in gammas]
    elif kind == "te_frontier":
        call = lambda: te.te_frontier(benchmark, mu, cov, gammas, **constraints)
        baseline = lambda: [te.te_portfolio(benchmark, mu, cov, g, **constraints) for g in gammas]
    elif kind == "mvo_targets":
        targets = [mvo.mvo_portfolio(mu, cov, g, **constraints).volatility for g in np.linspace(0.05, 0.7, points)]
        call = lambda: mvo.mvo_target_portfolio(mu, cov, targets, gamma_max=3.0, **constraints)
        baseline = call
    else:
        targets = [te.te_portfolio(benchmark, mu, cov, g, **constraints).tracking_error for g in np.linspace(0.05, 0.7, points)]
        call = lambda: te.te_target_portfolio(benchmark, mu, cov, targets, gamma_max=3.0, **constraints)
        baseline = call
    return call, baseline, constraints


def compare(kind, n, points, repeats):
    call, baseline, constraints = workload(kind, n, points)

    def measure(reuse):
        context = nullcontext()
        if not reuse and kind == "mvo_targets":
            context = patch.object(mvo, "_mvo_solver", one_shot_mvo_solver)
        elif not reuse and kind == "te_targets":
            context = patch.object(te, "_te_solver", one_shot_te_solver)
        with context:
            start = time.perf_counter()
            results = (call if reuse else baseline)()
            elapsed = time.perf_counter() - start
        return elapsed, results

    # Initialize shared imports/solver libraries, then construct a new problem
    # on every measured call. Compilation and first solve stay in the timings.
    measure(False)
    measure(True)
    times = {"one_shot": [], "reused": []}
    weights = {}
    for repetition in range(repeats):
        for reuse in ([False, True] if repetition % 2 == 0 else [True, False]):
            elapsed, results = measure(reuse)
            name = "reused" if reuse else "one_shot"
            times[name].append(elapsed)
            weights[name] = np.array([r.weights for r in results])
    w = weights["reused"]
    difference = float(np.max(np.abs(w - weights["one_shot"])))
    violation = max(float(np.max(np.abs(w.sum(axis=1) - 1))), float(np.max(-w)), float(np.max(w - constraints["ub"])), 0.0)
    assert difference < 2e-6 and violation < 1e-7
    medians = {name: statistics.median(values) for name, values in times.items()}
    return dict(kind=kind, assets=n, points=points, repeats=repeats, seconds=times,
                median_seconds=medians, speedup=medians["one_shot"] / medians["reused"],
                max_weight_difference=difference, max_constraint_violation=violation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("reports/integration-2026-12-21/qp-timings.json"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    cases = [("mvo_frontier", 4, 40), ("mvo_frontier", 24, 80),
             ("te_frontier", 24, 80), ("mvo_targets", 8, 4), ("te_targets", 8, 4)]
    rows = []
    for case in cases:
        row = compare(*case, args.repeats)
        rows.append(row)
        print(json.dumps(row), flush=True)
    repo = Path(__file__).resolve().parents[2]
    source_files = ["src/quanttoolbox/portfolio/_qp.py", "src/quanttoolbox/portfolio/mean_variance.py", "src/quanttoolbox/portfolio/tracking_error.py", "src/quanttoolbox/optim/quadprog.py"]
    report = dict(python=platform.python_version(), platform=platform.platform(),
                  imported_module=mvo.__file__, includes_construction_and_first_solve=True,
                  versions={name: importlib.metadata.version(name) for name in ["numpy", "scipy", "cvxpy", "osqp", "clarabel"]},
                  source_sha256={rel: hashlib.sha256((repo / rel).read_bytes()).hexdigest() for rel in source_files},
                  results=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

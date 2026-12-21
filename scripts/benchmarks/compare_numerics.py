"""Reproducible solver and library comparisons; no package implementation changes.

Run from any directory with the checkout and optional comparison dependencies:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/benchmarks/compare_numerics.py
Results are descriptive measurements on fixed synthetic inputs, not CI timing gates.
"""

# Imports below the path setup deliberately select this checkout.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cvxpy as cp
import numpy as np
import statsmodels.api as sm
from csaps import csaps
from scipy.interpolate import CubicSpline
from scipy.optimize import elementwise
from scipy.sparse import csc_matrix
from sklearn.linear_model import Lasso
from sklearn.svm import SVC
from statsmodels.tsa import tsatools
from statsmodels.tsa.api import VAR

from quanttoolbox.config import BisectionConfig
from quanttoolbox.econometrics.var import varx_estimate
from quanttoolbox.linalg.special_matrices import (
    commutation_matrix,
    duplication_matrix,
    elimination_matrix,
)
from quanttoolbox.optim.bisection import bisection, bisection2
from quanttoolbox.optim.quadprog import solve_qp
from quanttoolbox.spline.spline import evaluate_spline, fit_smoothing_spline
from quanttoolbox.stats.regression.lasso import lasso_ccd
from quanttoolbox.stats.regression.ols import ols
from quanttoolbox.svm.svm import svm_classification_primal

SOURCE_FILES = [
    "config.py",
    "econometrics/var.py",
    "linalg/special_matrices.py",
    "optim/bisection.py",
    "optim/quadprog.py",
    "spline/spline.py",
    "stats/regression/lasso.py",
    "stats/regression/ols.py",
    "svm/svm.py",
]


def hashes():
    return {
        name: hashlib.sha256((ROOT / "src/quanttoolbox" / name).read_bytes()).hexdigest()
        for name in SOURCE_FILES
    }


def serial(value):
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, np.generic):
        return serial(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def timed(fn, repeats=7):
    """One warm-up followed by measured calls; report spread, not one fastest run."""
    fn()
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        elapsed.append(time.perf_counter() - start)
    return {
        "repeats": repeats,
        "median_seconds": float(np.median(elapsed)),
        "min_seconds": min(elapsed),
        "max_seconds": max(elapsed),
        "samples_seconds": elapsed,
    }


def roots():
    tol = 1e-10
    cfg = BisectionConfig(tol=tol, max_iters=100)
    tolerances = {"xatol": tol, "xrtol": 0, "fatol": 0, "frtol": 0}
    cases = [
        (
            "broadcast",
            np.array([[0.0], [1.0]]),
            np.array([3.0, 4.0, 5.0]),
            np.array([[2.0, 4.0, 8.0], [3.0, 7.0, 12.0]]),
            100,
            "square",
        ),
        (
            "endpoints",
            np.zeros(4),
            np.array([2.0, 1.0, 3.0, 3.0]),
            np.array([0.0, 1.0, 4.0, 9.0]),
            100,
            "square",
        ),
        (
            "invalid_bracket_isolated",
            np.zeros(3),
            np.full(3, 2.0),
            np.array([2.0, -1.0, 4.0]),
            100,
            "square",
        ),
        (
            "nonfinite_endpoint_isolated",
            np.zeros(2),
            np.full(2, 2.0),
            np.array([2.0, np.nan]),
            100,
            "square",
        ),
        (
            "nonfinite_interior_all",
            np.array([0.0]),
            np.array([2.0]),
            np.array([2.0]),
            100,
            "interior_nan",
        ),
        (
            "isolated_nonfinite_point",
            np.array([0.0]),
            np.array([2.0]),
            np.array([2.0]),
            100,
            "hole",
        ),
        ("iteration_exhaustion", np.zeros(2), np.full(2, 2.0), np.array([2.0, 3.0]), 1, "cube"),
        ("reversed_bounds", np.array([2.0]), np.array([0.0]), np.array([2.0]), 100, "square"),
    ]
    rows = []
    for name, a, b, targets, max_iters, kind in cases:

        def f(x, c, kind=kind):
            if kind == "interior_nan":
                return np.where((x > 0) & (x < 2), np.nan, x * x - c)
            if kind == "hole":
                return np.where(x == 1, np.nan, x * x - c)
            return x ** (3 if kind == "cube" else 2) - c

        local = np.asarray(
            bisection(
                lambda x, targets=targets, f=f: f(x, targets),
                a,
                b,
                BisectionConfig(tol=tol, max_iters=max_iters),
            )
        )
        ext = elementwise.find_root(
            f, (a, b), args=(targets,), tolerances=tolerances, maxiter=max_iters
        )
        adapted = np.where(ext.success, ext.x, np.nan)
        same_success = bool(np.array_equal(np.isfinite(local), ext.success))
        if name not in {"reversed_bounds", "isolated_nonfinite_point"}:
            assert same_success, name
            np.testing.assert_allclose(local, adapted, atol=tol, rtol=0, equal_nan=True)
        rows.append(
            {
                "case": name,
                "local_roots": local,
                "scipy_raw_x": ext.x,
                "scipy_status": ext.status,
                "scipy_success": ext.success,
                "scipy_nan_on_failure_adapter": adapted,
                "same_success_mask": same_success,
                "scipy_nfev": ext.nfev,
                "note": "An isolated NaN can be visited by one algorithm and avoided by the other; this function is outside the continuous-function guarantee."
                if kind == "hole"
                else None,
            }
        )

    targets = np.array([2.0, -1.0, 4.0])
    calls = []

    def stateful(x, state):
        calls.append(x.copy())
        return x * x - targets, np.column_stack([x, state[:, 1] + 1])

    local_roots, final_state = bisection2(
        stateful, np.zeros(3), np.full(3, 2.0), np.zeros((3, 2)), cfg
    )
    np.testing.assert_allclose(final_state[[0, 2], 0], np.asarray(local_roots)[[0, 2]])
    assert final_state[1, 0] == 0 and np.isnan(local_roots[1])
    timings = []
    for size in [1, 100, 10000]:
        c = np.linspace(0.5, 5.0, size)
        a, b = np.zeros(size), np.full(size, 3.0)

        def local_fn(c=c, a=a, b=b):
            return bisection(lambda x: x * x - c, a, b, cfg)

        def scipy_fn(a=a, b=b, c=c):
            return elementwise.find_root(
                lambda x, y: x * x - y, (a, b), args=(c,), tolerances=tolerances, maxiter=100
            )

        np.testing.assert_allclose(local_fn(), np.sqrt(c), atol=tol, rtol=0)
        ext = scipy_fn()
        assert np.all(ext.success)
        np.testing.assert_allclose(ext.x, np.sqrt(c), atol=tol, rtol=0)
        timings.append({"roots": size, "local": timed(local_fn), "scipy": timed(scipy_fn)})
    return {
        "absolute_bracket_tolerance": tol,
        "cases": rows,
        "stateful": {
            "roots": local_roots,
            "state_columns": ["last_x", "evaluation_count"],
            "final_state": final_state,
            "callback_calls": len(calls),
            "contract": "Successful states are evaluated at final roots; failed slots use the original lower bound. SciPy's elementwise function contract has no equivalent auxiliary-state return.",
        },
        "timings": timings,
        "decision": "Retain existing API. A future pure-function adapter must mask unsuccessful SciPy results, map tolerances, and retain a SciPy<1.15 fallback; bisection2 needs separate state semantics.",
    }


def qp_comparisons(rng):
    from qpsolvers import solve_qp as direct_qp

    rows = []
    for n in [10, 50, 100]:
        m = rng.normal(size=(n, n))
        q = m.T @ m / n + 0.5 * np.eye(n)
        center = np.full(n, 1 / n)
        objectives = [q @ center + rng.normal(scale=0.04, size=n) for _ in range(10)]
        lb, ub = np.zeros(n), np.full(n, min(1.0, 4 / n))
        eq = np.ones((1, n))
        budget = np.ones(1)
        # Carbon-like inequality with a feasible equally-weighted point.
        intensity = np.linspace(0.2, 1.8, n)[None, :]
        cap = np.array([1.1])
        x = cp.Variable(n)
        linear = cp.Parameter(n)
        cons = [eq @ x == budget, intensity @ x <= cap, x >= lb, x <= ub]
        problem = cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, cp.psd_wrap(q)) - linear @ x), cons)
        assert problem.is_dpp()

        def cached(r, warm_start=False, linear=linear, problem=problem, x=x):
            linear.value = r
            problem.solve(solver=cp.OSQP, eps_abs=1e-8, eps_rel=1e-8, warm_start=warm_start)
            assert problem.status == "optimal" and x.value is not None
            return x.value.copy()

        def local(r, q=q, eq=eq, budget=budget, intensity=intensity, cap=cap, lb=lb, ub=ub):
            return solve_qp(q, r, a_eq=eq, b_eq=budget, c_ineq=intensity, d_ineq=cap, lb=lb, ub=ub)

        q_sparse, eq_sparse, ineq_sparse = csc_matrix(q), csc_matrix(eq), csc_matrix(intensity)

        def direct(
            r,
            q_sparse=q_sparse,
            ineq_sparse=ineq_sparse,
            cap=cap,
            eq_sparse=eq_sparse,
            budget=budget,
            lb=lb,
            ub=ub,
        ):
            value = direct_qp(
                q_sparse,
                -r,
                ineq_sparse,
                cap,
                eq_sparse,
                budget,
                lb=lb,
                ub=ub,
                solver="osqp",
                eps_abs=1e-8,
                eps_rel=1e-8,
                polishing=True,
            )
            assert value is not None
            return value

        def reference(
            r, n=n, q=q, eq=eq, budget=budget, intensity=intensity, cap=cap, lb=lb, ub=ub
        ):
            xx = cp.Variable(n)
            pp = cp.Problem(
                cp.Minimize(0.5 * cp.quad_form(xx, cp.psd_wrap(q)) - r @ xx),
                [eq @ xx == budget, intensity @ xx <= cap, xx >= lb, xx <= ub],
            )
            pp.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_feas=1e-10, tol_gap_rel=1e-10)
            assert pp.status == "optimal" and xx.value is not None
            return xx.value

        def obj(v, r, q=q):
            return 0.5 * v @ q @ v - r @ v

        validation = []
        methods = {
            "full_wrapper": local,
            "cached_cold_solver": cached,
            "cached_warm_solver": lambda r, cached=cached: cached(r, True),
            "direct_osqp": direct,
        }
        # Validate every timed objective before any timing begins.
        for r in objectives:
            ref = reference(r)
            record = {}
            for name, fn in methods.items():
                v = fn(r)
                violation = max(
                    float(np.max(np.abs(eq @ v - budget))),
                    float(np.max(intensity @ v - cap)),
                    float(np.max(lb - v)),
                    float(np.max(v - ub)),
                    0.0,
                )
                gap = abs(obj(v, r) - obj(ref, r))
                assert violation < 2e-7 and gap < 2e-7, (n, name, violation, gap)
                record[name] = {
                    "max_constraint_violation": violation,
                    "absolute_objective_gap_to_clarabel": float(gap),
                    "max_weight_difference_to_clarabel": float(np.max(abs(v - ref))),
                }
            validation.append(record)
        measurements = {}
        for name, fn in methods.items():
            measurements[name] = timed(
                lambda f=fn, objectives=objectives: [f(r) for r in objectives], repeats=5
            )
        base = measurements["full_wrapper"]["median_seconds"]
        rows.append(
            {
                "assets": n,
                "objectives_per_batch": len(objectives),
                "validation": validation,
                "timings_per_batch": measurements,
                "speedup_vs_wrapper": {
                    k: base / v["median_seconds"] for k, v in measurements.items()
                },
                "fixed_between_solves": ["covariance", "constraints", "bounds"],
                "changing_between_solves": ["linear_objective"],
            }
        )
    return {
        "workload": "Dense positive-definite long-only budget/carbon-constrained QPs; rebuilding versus fixed-matrix parameter updates.",
        "rows": rows,
        "decision": "A reusable problem is a measured optimization candidate only when matrices/constraints stay fixed. Preserve the general wrapper until a separately tested cache API covers invalidation, failure diagnostics and fallback behavior. Direct calls do not cover the wrapper's arbitrary L1/turnover expressions unchanged.",
    }


def library_comparisons(rng, require_rank_safe=False):
    n, p = 300, 6
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    y = x @ np.array([0.3, 1.0, -0.7, 0.0, 0.2, 0.1]) + rng.normal(scale=0.4, size=n)
    lo = ols(y, x)
    so = sm.OLS(y, x).fit()
    beta_gap = float(np.max(abs(lo.beta - so.params)))
    assert beta_gap < 1e-10
    # The legacy helper reports sample residual variance (n-1), not residual df n-p.
    normalized_gap = float(np.max(abs(lo.vcv / lo.sigma**2 - so.normalized_cov_params)))
    assert normalized_gap < 1e-10
    covariance_ratio = np.diag(lo.vcv) / np.diag(so.cov_params())
    rank_x = np.column_stack([x, x[:, 1]])
    try:
        legacy_rank = ols(y, rank_x)
        rank_status = {
            "result": "returned",
            "prediction_error_vs_lstsq": float(
                np.max(
                    abs(
                        rank_x @ legacy_rank.beta
                        - rank_x @ np.linalg.lstsq(rank_x, y, rcond=None)[0]
                    )
                )
            ),
        }
    except np.linalg.LinAlgError as e:
        rank_status = {"result": "LinAlgError", "message": str(e)}
    if require_rank_safe:
        assert rank_status["result"] == "returned", rank_status
        assert rank_status["prediction_error_vs_lstsq"] < 1e-10, rank_status
    rank_safe = (
        rank_status["result"] == "returned" and rank_status["prediction_error_vs_lstsq"] < 1e-10
    )
    ols_result = {
        "beta_max_abs_error": beta_gap,
        "normalized_covariance_max_error": normalized_gap,
        "legacy_to_statsmodels_covariance_ratio": covariance_ratio,
        "legacy_rank_deficient": rank_status,
        "full_rank_timings": {
            "toolbox": timed(lambda: ols(y, x)),
            "statsmodels": timed(lambda: sm.OLS(y, x).fit()),
        },
        "rank_safe_prediction_check": bool(rank_safe),
        "decision": "Compare residual-variance normalization, identified inference and result layout before replacing this helper. The duplicate-column prediction check is rank-safe."
        if rank_safe
        else "The duplicate-column prediction check fails; correct inverse-normal-equation solving before using this helper as a numerical oracle.",
    }

    x_l = rng.normal(size=(300, 12))
    x_l -= x_l.mean(axis=0)
    y_l = x_l @ np.r_[np.array([1.0, -0.8, 0.5]), np.zeros(9)] + rng.normal(scale=0.4, size=300)
    y_l -= y_l.mean()
    lam = 5.0

    def lf():
        return lasso_ccd(y_l, x_l, lambda_=lam, n_iters=200)[0]

    def sf():
        return Lasso(alpha=lam / len(y_l), fit_intercept=False, tol=1e-12, max_iter=20000).fit(
            x_l, y_l
        )

    beta = lf()
    fit = sf()
    gap = float(np.max(abs(beta - fit.coef_)))
    assert gap < 1e-8
    wrong = Lasso(alpha=lam / (2 * len(y_l)), fit_intercept=False, tol=1e-12, max_iter=20000).fit(
        x_l, y_l
    )
    residual = x_l.T @ (x_l @ beta - y_l)
    active = abs(beta) > 1e-9
    kkt = max(
        float(np.max(abs(residual[active] + lam * np.sign(beta[active])))),
        float(np.max(np.maximum(abs(residual[~active]) - lam, 0))) if np.any(~active) else 0.0,
    )
    lasso_result = {
        "n": 300,
        "p": 12,
        "lambda": lam,
        "sklearn_alpha": lam / 300,
        "coefficient_max_error": gap,
        "kkt_max_error": kkt,
        "incorrect_unhalved_sse_mapping_max_error": float(np.max(abs(beta - wrong.coef_))),
        "timings": {"toolbox": timed(lf), "sklearn": timed(sf)},
        "decision": "Standard penalized lasso can reuse sklearn after alpha=lambda/n conversion. Keep L1-budget solvers, path-result conventions, and iteration trajectories separate; the matching objective is half-SSE plus lambda times the L1 norm.",
    }

    series = np.zeros((600, 2))
    phi = np.array([[0.4, 0.15], [-0.1, 0.3]])
    for t in range(1, len(series)):
        series[t] = phi @ series[t - 1] + rng.normal(scale=0.3, size=2)
    lv = varx_estimate(series, p=1)
    sv = VAR(series).fit(maxlags=1, ic=None, trend="n")
    pg = float(np.max(abs(lv.phi - sv.coefs[0])))
    sg = float(np.max(abs(lv.sigma - sv.sigma_u)))
    assert pg < 1e-10 and sg < 1e-10
    var_result = {
        "coefficient_max_error": pg,
        "covariance_max_error": sg,
        "timings": {
            "toolbox": timed(lambda: varx_estimate(series, p=1)),
            "statsmodels": timed(lambda: VAR(series).fit(maxlags=1, ic=None, trend="n")),
        },
        "decision": "Reuse statsmodels for unrestricted VAR after setting trend='n' to match the toolbox default. Retain arbitrary coefficient restrictions/GLS and NaN-padding conventions until an adapter validates them; missing-row compression is not a chronology-preserving imputation.",
    }

    xs = rng.normal(size=(70, 3))
    ys = np.where(xs @ np.array([1.0, -0.7, 0.4]) + rng.normal(scale=0.3, size=70) > 0, 1.0, -1.0)

    def qsvm():
        return svm_classification_primal(ys, xs, c=0.7, loss="hinge")

    def ssvm():
        return SVC(C=0.7, kernel="linear", tol=1e-10, shrinking=False).fit(xs, ys)

    lsv = qsvm()
    ssv = ssvm()
    local_scores = xs @ lsv.beta + lsv.beta0
    ext_scores = ssv.decision_function(xs)
    pred = float(np.mean(np.sign(local_scores) == np.sign(ext_scores)))
    score_gap = float(np.max(abs(local_scores - ext_scores)))

    def svm_obj(beta, intercept):
        return 0.5 * (beta @ beta) + 0.7 * np.sum(np.maximum(0, 1 - ys * (xs @ beta + intercept)))

    objgap = abs(svm_obj(lsv.beta, lsv.beta0) - svm_obj(ssv.coef_[0], ssv.intercept_[0]))
    assert pred == 1.0 and objgap < 1e-5
    svm_result = {
        "training_label_agreement": pred,
        "decision_score_max_error": score_gap,
        "objective_gap": float(objgap),
        "timings": {"toolbox_primal": timed(qsvm, 5), "sklearn_svc": timed(ssvm, 5)},
        "decision": "Use sklearn for standalone linear/kernel SVM. Toolbox QP composition, hard-margin options, slack/dual result fields are separate compatibility requirements.",
    }

    knots = np.linspace(0, 4, 40)
    ysp = np.sin(knots) + 0.06 * rng.normal(size=len(knots))
    grid = np.linspace(0, 4, 301)
    spline_rows = []
    for smoothing in [0.0, 0.5, 1.0]:
        lfit = fit_smoothing_spline(knots, ysp, p=smoothing)
        lv = evaluate_spline(lfit, grid)
        cv = csaps(knots, ysp, grid, smooth=smoothing)
        gap = float(np.max(abs(lv - cv)))
        assert gap < 1e-9
        spline_rows.append({"p": smoothing, "csaps_max_error": gap})
    interp = CubicSpline(knots, ysp, bc_type="natural")
    gap = float(
        np.max(abs(evaluate_spline(fit_smoothing_spline(knots, ysp, p=1), grid) - interp(grid)))
    )
    assert gap < 1e-10
    extrap = np.array([-1.0, 5.0])
    legacy = fit_smoothing_spline(knots, ysp, p=1)
    spline_result = {
        "smoothing_comparisons": spline_rows,
        "natural_cubic_in_domain_max_error": gap,
        "outside_domain": {
            "x": extrap,
            "toolbox": evaluate_spline(legacy, extrap),
            "scipy_default_cubic": interp(extrap),
        },
        "timings": {
            "toolbox_interpolation": timed(
                lambda: evaluate_spline(fit_smoothing_spline(knots, ysp, p=1), grid)
            ),
            "scipy_natural_cubic": timed(lambda: CubicSpline(knots, ysp, bc_type="natural")(grid)),
            "toolbox_smoothing": timed(
                lambda: evaluate_spline(fit_smoothing_spline(knots, ysp, p=0.5), grid)
            ),
            "csaps_smoothing": timed(lambda: csaps(knots, ysp, grid, smooth=0.5)),
        },
        "decision": "Natural CubicSpline matches interpolation inside the knot range, but default extrapolation differs. csaps matches the p convention for smoothing after weight normalization. The matching objective is p times weighted SSE plus (1-p) times roughness.",
    }
    return {
        "ols": ols_result,
        "lasso": lasso_result,
        "var": var_result,
        "svm": svm_result,
        "spline": spline_result,
    }


def upstream_probes():
    from statsmodels.distributions.copula.api import StudentTCopula

    checks = []
    for n in [2, 3, 4]:
        for name, local in [
            ("duplication_matrix", duplication_matrix),
            ("elimination_matrix", elimination_matrix),
        ]:
            value = local(n)
            reference = getattr(tsatools, name)(n)
            gap = float(np.max(abs(value - reference)))
            assert gap == 0
            checks.append({"function": name, "n": n, "max_error": gap})
    for m, n in [(2, 3), (3, 2), (4, 4)]:
        gap = float(np.max(abs(commutation_matrix(m, n) - tsatools.commutation_matrix(m, n))))
        assert gap == 0
        checks.append({"function": "commutation_matrix", "m": m, "n": n, "max_error": gap})
    try:
        value = StudentTCopula(corr=0.4, df=5).cdf(np.array([[0.3, 0.7]]))
        student = {"implemented": True, "value": value}
    except NotImplementedError as e:
        student = {"implemented": False, "exception": str(e)}
    return {"statsmodels_special_matrices": checks, "statsmodels_student_t_cdf": student}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "reports/followup-2026-12-20/comparisons.json"
    )
    parser.add_argument(
        "--require-ols-rank-safety",
        action="store_true",
        help="Require duplicate-column predictions to agree with independent least squares.",
    )
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    before = hashes()
    rng = np.random.default_rng(20261220)
    result = {
        "started_at": started,
        "seed": 20261220,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            n: importlib.metadata.version(n)
            for n in [
                "numpy",
                "scipy",
                "pandas",
                "cvxpy",
                "qpsolvers",
                "statsmodels",
                "scikit-learn",
                "csaps",
                "osqp",
                "clarabel",
            ]
        },
        "source_files_before": before,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for key, fn in [
            ("root_finding", roots),
            ("repeated_qp", lambda: qp_comparisons(rng)),
            ("library_reuse", lambda: library_comparisons(rng, args.require_ols_rank_safety)),
            ("upstream_probes", upstream_probes),
        ]:
            print(f"Running {key}", flush=True)
            result[key] = fn()
    result["warnings"] = [
        {"category": k[0], "message": k[1], "count": v}
        for k, v in Counter((w.category.__name__, str(w.message)) for w in caught).items()
    ]
    result["source_files_after"] = hashes()
    assert before == result["source_files_after"], "Compared source changed during execution"
    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    result["status"] = "passed"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(serial(result), indent=2, allow_nan=False) + "\n")
    print(f"PASS: comparisons saved to {args.report}", flush=True)


if __name__ == "__main__":
    main()

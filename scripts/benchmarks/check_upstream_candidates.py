"""Small independent checks supporting the local upstream proposal assessments.

These are functional examples, not empirical estimator-performance studies.
"""

# Select the current checkout rather than a separately installed distribution.
# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import statsmodels.api as sm
from scipy.optimize import elementwise
from statsmodels.distributions.copula.api import StudentTCopula

from quanttoolbox.copula.families import student_copula_pdf
from quanttoolbox.econometrics.estimation import ols_estimation
from quanttoolbox.econometrics.whittle import periodogram, whittle_estimation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "reports/followup-2026-12-20/upstream-probes.json"
    )
    args = parser.parse_args()
    rng = np.random.default_rng(20261221)
    y = rng.normal(size=256)
    frequencies, _, intensity = periodogram(y, scaling=True)
    weights = 0.5 + np.linspace(0, 1, len(frequencies))

    def density(lam, theta):
        return np.full_like(lam, np.exp(theta[0]) + theta[1])

    def jacobian(lam, theta):
        return np.column_stack([np.full_like(lam, np.exp(theta[0])), np.ones(len(lam))])

    result = whittle_estimation(
        y,
        density,
        np.array([-0.8]),
        restriction=(np.array([[1.0], [0.0]]), np.zeros(2)),
        weights=weights,
        sdf_jacobian_fn=jacobian,
    )
    expected = float(np.log(np.sum(weights * intensity) / weights.sum()))
    error = float(abs(result.theta[0] - expected))
    assert result.converged and error < 1e-6 and result.theta[1] == 0

    x = np.column_stack([np.ones(200), rng.normal(size=(200, 3))])
    y = x @ np.array([0.5, 1.0, 1.0, 0.25]) + rng.normal(scale=0.3, size=200)
    rr = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    offset = np.array([0.0, 0.0, 0.0, 0.25])
    constraints = np.array([[0.0, 1.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    values = np.array([0.0, 0.25])
    restricted = ols_estimation(y, x, restriction=(rr, offset))
    transformed = offset + rr @ np.linalg.lstsq(x @ rr, y - x @ offset, rcond=None)[0]
    glm = sm.GLM(y, x, family=sm.families.Gaussian()).fit_constrained((constraints, values))
    beta_gap = float(np.max(abs(restricted.beta - glm.params)))
    analytic_gap = float(np.max(abs(restricted.beta - transformed)))
    cov_gap = float(np.max(abs(restricted.vcv - glm.cov_params())))
    assert max(beta_gap, analytic_gap, cov_gap) < 1e-10

    corr = np.array([[1.0, 0.4], [0.4, 1.0]])
    points = np.array([[0.2, 0.7], [0.5, 0.5], [0.8, 0.4]])
    host = StudentTCopula(corr=corr, df=5)
    pdf_gap = float(np.max(abs(student_copula_pdf(points, corr, 5) - host.pdf(points))))
    assert pdf_gap < 1e-10
    try:
        host.cdf(points)
        unavailable = False
    except NotImplementedError:
        unavailable = True

    # Retain this deliberately noncontinuous diagnostic separately from valid-root cases.
    def hole(x):
        return np.where(x == 1, np.nan, x * x - 2)

    root = elementwise.find_root(
        hole,
        (np.array([0.0]), np.array([2.0])),
        tolerances={"xatol": 1e-10, "xrtol": 0, "fatol": 0, "frtol": 0},
    )
    root_recheck = hole(root.x)
    files = ["econometrics/estimation.py", "econometrics/whittle.py", "copula/families.py"]
    report = {
        "date": datetime.now(timezone.utc).isoformat(),
        "seed": 20261221,
        "packages": {n: importlib.metadata.version(n) for n in ["numpy", "scipy", "statsmodels"]},
        "source_files": {
            n: hashlib.sha256((ROOT / "src/quanttoolbox" / n).read_bytes()).hexdigest()
            for n in files
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "whittle_weighted_restricted_constant_spectrum": {
            "observations": 256,
            "converged": bool(result.converged),
            "estimated_log_density": float(result.theta[0]),
            "analytic_log_density": expected,
            "absolute_error": error,
            "fixed_parameter": float(result.theta[1]),
            "limitation": "One functional identity; no Monte Carlo bias, coverage or empirical forecasting conclusion.",
        },
        "restricted_gaussian_regression": {
            "parameterization": "beta1=beta2; beta3=.25; other two coordinates free",
            "coefficient_error_vs_transformed_lstsq": analytic_gap,
            "coefficient_error_vs_statsmodels_GLM": beta_gap,
            "covariance_error_vs_statsmodels_GLM": cov_gap,
            "max_constraint_violation": float(np.max(abs(constraints @ restricted.beta - values))),
        },
        "student_t_copula": {
            "pdf_max_error_vs_statsmodels": pdf_gap,
            "statsmodels_0_14_6_cdf_unimplemented": unavailable,
        },
        "noncontinuous_scipy_diagnostic": {
            "success": bool(root.success[0]),
            "returned_x": float(root.x[0]),
            "reported_f_x_is_finite": bool(np.isfinite(root.f_x[0])),
            "independent_residual_is_finite": bool(np.isfinite(root_recheck[0])),
            "interpretation": "Outside the documented continuity guarantee: do not infer valid roots from success alone for nonfinite model evaluations; no upstream issue was posted.",
        },
        "status": "passed",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

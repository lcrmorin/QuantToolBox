"""Read-only, deterministic probes for the December 20 econometrics review.

Run with QuantToolBox/src on PYTHONPATH. These assertions document current
defects; they are intentionally not proposed as permanent passing tests.
No package files, data files, or notebook outputs are written.
"""

from importlib import import_module
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize as scipy_minimize
from scipy.stats import norm

from quanttoolbox.econometrics.estimation import gmm_estimation, ml_estimation
from quanttoolbox.econometrics.kalman import (
    StateSpaceModel,
    kalman_filter,
    steady_state,
)
from quanttoolbox.econometrics.whittle import periodogram, whittle_estimation


def probe_gmm_standard_errors():
    # Valid, exactly identified mean estimation. Asymptotic SE is sqrt(S / n).
    y = np.array([-10.0, -10.0, 10.0, 10.0])
    moments = lambda theta: (y - theta[0])[:, None]
    optimum_start = gmm_estimation(moments, np.array([0.0]))
    other_start = gmm_estimation(moments, np.array([1.0]))
    fixed_weight = gmm_estimation(moments, np.array([1.0]), weight_matrix=np.eye(1))
    expected_se = np.sqrt(np.mean((y - y.mean()) ** 2) / len(y))
    assert optimum_start.converged and other_start.converged and fixed_weight.converged
    assert np.allclose(optimum_start.theta, other_start.theta, atol=1e-6)
    assert np.isclose(optimum_start.stderr[0], 0.5)
    assert np.isclose(other_start.stderr[0], expected_se)
    assert np.isclose(fixed_weight.stderr[0], 0.5)
    print(
        "GMM: expected SE", expected_se,
        "; SE starting at optimum", optimum_start.stderr[0],
        "; SE starting at 1", other_start.stderr[0],
        "; fixed identity weight SE", fixed_weight.stderr[0],
    )


def probe_ml_invalid_trials():
    # A standard normal-scale likelihood with valid data and a positive start.
    # The unique MLE is sqrt(mean(y**2)) = 0.2. scipy.stats returns NaN for
    # negative trial scales; those trials must not become successful empty fits.
    y = np.array([-0.2, 0.2, -0.2, 0.2])
    result = ml_estimation(lambda theta: norm.logpdf(y, scale=theta[0]), np.array([0.5]))
    assert result.converged
    assert result.theta[0] < 0 and result.n_obs_valid == 0
    assert np.isnan(result.stderr).all() and result.sum_log_l == 0
    print(
        "ML: expected scale", np.sqrt(np.mean(y**2)),
        "; returned scale", result.theta[0],
        "; converged", result.converged,
        "; valid observations", result.n_obs_valid,
        "; reported log likelihood", result.sum_log_l,
    )


def probe_weighted_whittle_gradient():
    # Positive weights and a strictly positive smooth spectrum for every real
    # parameter. Capture the actual internal callback, not a copied formula.
    y = np.array([-1.0, 0.0, 1.0, 3.0])
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    _, _, intensity = periodogram(y, scaling=True)
    optimum = np.log(2 * np.pi * np.dot(weights, intensity) / weights.sum())

    def sdf(lam, theta):
        return np.full_like(lam, np.exp(theta[0]) / (2 * np.pi))

    def sdf_jacobian(lam, theta):
        return sdf(lam, theta)[:, None]

    observed = {}

    def inspect_minimize(fun, x0, **kwargs):
        at_optimum = np.array([optimum])
        delta = np.array([1e-6])
        observed["analytical"] = float(kwargs["jac"](at_optimum)[0])
        observed["finite_difference"] = float(
            (fun(at_optimum + delta) - fun(at_optimum - delta)) / (2e-6)
        )
        return scipy_minimize(fun, x0, **kwargs)

    whittle_module = import_module("quanttoolbox.econometrics.whittle")
    with patch.object(whittle_module, "minimize", side_effect=inspect_minimize):
        analytical = whittle_estimation(
            y, sdf, np.array([0.0]), weights=weights, sdf_jacobian_fn=sdf_jacobian
        )
    numerical = whittle_estimation(y, sdf, np.array([0.0]), weights=weights)
    assert abs(observed["finite_difference"]) < 1e-7
    assert abs(observed["analytical"]) > 0.3
    assert numerical.converged and np.isclose(numerical.theta[0], optimum, atol=1e-6)
    assert not analytical.converged
    print(
        "Whittle: exact optimum", optimum,
        "; gradient there", observed,
        "; numerical fit", numerical.theta[0],
        "; analytical fit", analytical.theta[0],
        "; analytical convergence", analytical.converged,
    )


def make_model(phi, h=1.0, q=1.0):
    return StateSpaceModel(
        z=np.array([[1.0]]), d=np.zeros(1), h=np.array([[h]]),
        t=np.array([[phi]]), c=np.zeros(1), r=np.array([[1.0]]), q=np.array([[q]]),
    )


def probe_singular_kalman_likelihood():
    # Valid semidefinite covariance matrices: the model is deterministic and
    # its known state is zero. Observation 100 lies outside its support.
    model = make_model(1.0, h=0.0, q=0.0)
    zero = kalman_filter(model, np.array([[0.0]]), np.zeros(1), np.zeros((1, 1)))
    impossible = kalman_filter(model, np.array([[100.0]]), np.zeros(1), np.zeros((1, 1)))
    assert np.isfinite(impossible.log_l).all()
    assert np.array_equal(zero.log_l, impossible.log_l)
    print(
        "Kalman: deterministic observation 0 log likelihood", zero.log_l[0],
        "; impossible observation 100 log likelihood", impossible.log_l[0],
        "; expected for impossible observation: rejection or -inf",
    )


def probe_steady_state_validation():
    # This one deliberately violates the documented stable-model precondition:
    # it is a validation limitation, not a wrong result on a stable input.
    _, covariance = steady_state(make_model(2.0))
    assert covariance[0, 0] < 0
    print(
        "Steady-state validation: unstable T=2 accepted with covariance",
        covariance[0, 0], "; stationary covariance does not exist",
    )


if __name__ == "__main__":
    probe_gmm_standard_errors()
    probe_ml_invalid_trials()
    probe_weighted_whittle_gradient()
    probe_singular_kalman_likelihood()
    probe_steady_state_validation()

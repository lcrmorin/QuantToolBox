"""Whittle optimizer controls checked against a known spectral optimum."""

import numpy as np
import pytest

from quanttoolbox.config import EstimationConfig
from quanttoolbox.econometrics.whittle import (
    periodogram,
    whittle_estimation,
    whittle_local_level,
    whittle_local_linear_trend,
)


def _constant_sdf(lam, theta):
    return np.full_like(lam, np.exp(theta[0]) / (2 * np.pi))


def _constant_sdf_jacobian(lam, theta):
    return _constant_sdf(lam, theta)[:, None]


@pytest.fixture
def weighted_problem():
    y = np.array([-1.0, 0.0, 1.0, 3.0])
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    _, _, intensity = periodogram(y, scaling=True)
    optimum = np.log(2 * np.pi * np.dot(weights, intensity) / weights.sum())
    return y, weights, optimum


@pytest.mark.parametrize("jacobian", [None, _constant_sdf_jacobian])
def test_iteration_budget_controls_recovery_of_known_optimum(weighted_problem, jacobian):
    y, weights, optimum = weighted_problem
    fits = [
        whittle_estimation(
            y,
            _constant_sdf,
            np.array([-3.0]),
            weights=weights,
            sdf_jacobian_fn=jacobian,
            config=EstimationConfig(tol=1e-5, max_iters=budget),
        )
        for budget in (1, 100)
    ]
    limited, complete = fits
    assert not limited.converged
    assert abs(limited.theta[0] - optimum) > 1
    assert complete.converged
    np.testing.assert_allclose(complete.theta, [optimum], atol=1e-6)
    # Evaluate the weighted likelihood independently of the estimator's
    # reporting fields; the larger budget must improve the actual objective.
    _, _, intensity = periodogram(y, scaling=True)

    def objective(fit):
        spectral_density = np.exp(fit.theta[0]) / (2 * np.pi)
        return 0.5 * np.dot(weights, np.log(spectral_density) + intensity / spectral_density)

    assert objective(complete) < objective(limited)


def test_gradient_tolerance_changes_the_stopping_point(weighted_problem):
    y, weights, optimum = weighted_problem
    fits = [
        whittle_estimation(
            y,
            _constant_sdf,
            np.array([-3.0]),
            weights=weights,
            sdf_jacobian_fn=_constant_sdf_jacobian,
            config=EstimationConfig(tol=tol, max_iters=100),
        )
        for tol in (100.0, 1e-8)
    ]
    loose, strict = fits
    assert loose.converged and strict.converged
    # This closed-form derivative is independent of the optimizer callback.
    gradients = [0.5 * weights.sum() * (1 - np.exp(optimum - fit.theta[0])) for fit in fits]
    assert 1 < abs(gradients[0]) <= 100
    assert abs(gradients[1]) <= 1e-8
    assert abs(loose.theta[0] - optimum) > 1
    np.testing.assert_allclose(strict.theta, [optimum], atol=1e-8)


@pytest.mark.parametrize("wrapper", [whittle_local_level, whittle_local_linear_trend])
def test_model_wrappers_honor_iteration_limit(wrapper):
    rng = np.random.default_rng(42)
    y = np.cumsum(rng.normal(scale=0.2, size=300)) + rng.normal(scale=0.5, size=300)
    n_params = 2 if wrapper is whittle_local_level else 3
    result = wrapper(y, np.ones(n_params), config=EstimationConfig(max_iters=1))
    assert not result.converged
    assert np.isfinite(result.theta).all()


def test_bfgs_name_and_numpy_scalar_controls_are_accepted(weighted_problem):
    y, weights, optimum = weighted_problem
    result = whittle_estimation(
        y,
        _constant_sdf,
        np.array([-3.0]),
        weights=weights,
        sdf_jacobian_fn=_constant_sdf_jacobian,
        config=EstimationConfig(algorithm="BFGS", tol=np.float64(1e-8), max_iters=np.int64(100)),
    )
    assert result.converged
    np.testing.assert_allclose(result.theta, [optimum], atol=1e-8)


@pytest.mark.parametrize("tol", [0, -1, np.inf, np.nan, True, np.bool_(True), "1e-8", None])
def test_rejects_invalid_tolerance(tol):
    with pytest.raises(ValueError, match="config.tol must be finite and positive"):
        whittle_estimation(np.ones(8), _constant_sdf, np.zeros(1), config=EstimationConfig(tol=tol))


@pytest.mark.parametrize("budget", [0, -1, 1.5, np.inf, np.nan, True, np.bool_(True), "10", None])
def test_rejects_invalid_iteration_budget(budget):
    with pytest.raises(ValueError, match="config.max_iters must be a positive integer"):
        whittle_estimation(
            np.ones(8), _constant_sdf, np.zeros(1), config=EstimationConfig(max_iters=budget)
        )


@pytest.mark.parametrize("algorithm", ["cg", "newton", "scoring", "", None, 1])
def test_rejects_unsupported_algorithm(algorithm):
    with pytest.raises(ValueError, match="config.algorithm must be 'bfgs'"):
        whittle_estimation(
            np.ones(8), _constant_sdf, np.zeros(1), config=EstimationConfig(algorithm=algorithm)
        )

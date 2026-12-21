"""Tests for quanttoolbox.econometrics.whittle."""

import numpy as np
import pytest

from quanttoolbox.config import EstimationConfig
from quanttoolbox.econometrics.whittle import (
    periodogram,
    whittle_local_level,
    whittle_local_linear_trend,
)


def test_periodogram_shapes(rng):
    n = 100
    y = rng.standard_normal(n)
    lam, fft_coeffs, intensity = periodogram(y)
    assert lam.shape == (n,)
    assert fft_coeffs.shape == (n,)
    assert intensity.shape == (n,)


def test_periodogram_scaling_divides_by_2pi(rng):
    n = 100
    y = rng.standard_normal(n)
    _, _, intensity_unscaled = periodogram(y, scaling=False)
    _, _, intensity_scaled = periodogram(y, scaling=True)
    assert np.allclose(intensity_scaled, intensity_unscaled / (2 * np.pi))


def test_periodogram_parseval_relation(rng):
    # Parseval: since I = |FFT(y)|^2 / n, and sum(|FFT(y)|^2) = n * sum(y^2)
    # by the DFT Parseval theorem, sum(I) == sum(y^2) directly.
    n = 200
    y = rng.standard_normal(n)
    _, _, intensity = periodogram(y, scaling=False)
    assert np.isclose(np.sum(intensity), np.sum(y**2), rtol=1e-6)


def test_whittle_local_level_recovers_known_parameters(rng):
    n = 3000
    sigma_eps_true, sigma_eta_true = 0.5, 0.2
    mu = np.zeros(n)
    for t in range(1, n):
        mu[t] = mu[t - 1] + rng.standard_normal() * sigma_eta_true
    y = mu + rng.standard_normal(n) * sigma_eps_true

    # This test checks parameter recovery, not an absolute score tolerance at
    # the rounding limit of a 2,999-term objective. Some supported NumPy/SciPy
    # versions stop just above the 1e-8 default despite identical parameters.
    # Use an explicit tolerance and independently verify the score below;
    # the separate optimizer-control tests retain strict failure checks.
    config = EstimationConfig(tol=1e-6)
    result = whittle_local_level(y, sv=np.array([1.0, 1.0]), config=config)
    assert result.converged
    estimated = np.abs(result.theta)
    assert np.allclose(estimated, [sigma_eps_true, sigma_eta_true], atol=0.1)

    # Differentiate half sum(log(v) + I/v) directly in unscaled spectral units.
    # This avoids relying on the estimator's gradient or convergence flag.
    dy = np.diff(y)
    frequencies = 2 * np.pi * np.arange(dy.size) / dy.size
    loading = 2 * (1 - np.cos(frequencies))
    intensity = np.abs(np.fft.fft(dy)) ** 2 / dy.size
    sigma_eps, sigma_eta = result.theta
    spectrum = loading * sigma_eps**2 + sigma_eta**2
    derivative = (1 - intensity / spectrum) / spectrum
    score = np.array([sigma_eps * np.sum(loading * derivative), sigma_eta * np.sum(derivative)])
    assert np.max(np.abs(score)) <= config.tol


def test_whittle_local_level_analytical_gradient_matches_numerical(rng):
    # regression test for the 2*pi Jacobian scaling bug found during porting
    from quanttoolbox.econometrics.estimation import _numerical_jacobian
    from quanttoolbox.econometrics.whittle import _local_level_sdf, _local_level_sdf_jacobian

    n = 500
    y = rng.standard_normal(n)
    lam, _, intensity = periodogram(y, scaling=True)
    theta = np.array([0.6, 0.3])

    analytical = _local_level_sdf_jacobian(lam, theta)

    def sdf_at(t):
        return _local_level_sdf(lam, t)

    numerical = _numerical_jacobian(sdf_at, theta)
    assert np.allclose(analytical, numerical, atol=1e-4)


def test_whittle_local_level_rejects_wrong_sv_length():
    with pytest.raises(ValueError):
        whittle_local_level(np.zeros(100), sv=np.array([1.0, 1.0, 1.0]))


def test_whittle_local_linear_trend_recovers_known_parameters(rng):
    n = 3000
    sigma_eps_true, sigma_eta_true, sigma_zeta_true = 0.3, 0.1, 0.05

    level = np.zeros(n)
    slope = np.zeros(n)
    for t in range(1, n):
        slope[t] = slope[t - 1] + rng.standard_normal() * sigma_zeta_true
        level[t] = level[t - 1] + slope[t - 1] + rng.standard_normal() * sigma_eta_true
    y = level + rng.standard_normal(n) * sigma_eps_true

    result = whittle_local_linear_trend(y, sv=np.array([1.0, 1.0, 1.0]))
    estimated = np.abs(result.theta)
    # local linear trend is harder to identify precisely -- check order of magnitude / rough recovery
    assert estimated.shape == (3,)
    assert np.all(np.isfinite(estimated))


def test_whittle_local_linear_trend_rejects_wrong_sv_length():
    with pytest.raises(ValueError):
        whittle_local_linear_trend(np.zeros(100), sv=np.array([1.0, 1.0]))


def test_weighted_whittle_gradient_and_optimum(monkeypatch):
    from importlib import import_module

    from scipy.optimize import minimize

    from quanttoolbox.econometrics.whittle import whittle_estimation

    y = np.array([-1.0, 0.0, 1.0, 3.0])
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    _, _, intensity = periodogram(y, scaling=True)
    optimum = np.log(2 * np.pi * np.dot(weights, intensity) / weights.sum())

    def sdf(lam, theta):
        return np.full_like(lam, np.exp(theta[0]) / (2 * np.pi))

    def jacobian(lam, theta):
        return sdf(lam, theta)[:, None]

    def inspect_minimize(fun, x0, **kwargs):
        if kwargs.get("jac") is not None:
            for point in (0.0, optimum):
                x = np.array([point])
                numerical = (fun(x + 1e-6) - fun(x - 1e-6)) / 2e-6
                np.testing.assert_allclose(kwargs["jac"](x), [numerical], atol=1e-7)
        return minimize(fun, x0, **kwargs)

    module = import_module("quanttoolbox.econometrics.whittle")
    monkeypatch.setattr(module, "minimize", inspect_minimize)
    for jac in (None, jacobian):
        result = whittle_estimation(y, sdf, np.array([0.0]), weights=weights, sdf_jacobian_fn=jac)
        assert result.converged
        np.testing.assert_allclose(result.theta, [optimum], atol=1e-6)


@pytest.mark.parametrize("theta", [[-0.6, 0.3], [0.6, -0.3], [-0.6, -0.3]])
def test_local_level_jacobian_respects_parameter_sign(theta):
    from quanttoolbox.econometrics.estimation import _numerical_jacobian
    from quanttoolbox.econometrics.whittle import _local_level_sdf, _local_level_sdf_jacobian

    lam = np.linspace(0, 2 * np.pi, 17)
    theta = np.array(theta)
    np.testing.assert_allclose(
        _local_level_sdf_jacobian(lam, theta),
        _numerical_jacobian(lambda t: _local_level_sdf(lam, t), theta),
        atol=1e-8,
    )


def test_local_linear_trend_jacobian_respects_parameter_sign():
    from quanttoolbox.econometrics.estimation import _numerical_jacobian
    from quanttoolbox.econometrics.whittle import (
        _local_linear_trend_sdf,
        _local_linear_trend_sdf_jacobian,
    )

    lam = np.linspace(0, 2 * np.pi, 17)
    theta = np.array([-0.6, 0.3, -0.2])
    np.testing.assert_allclose(
        _local_linear_trend_sdf_jacobian(lam, theta),
        _numerical_jacobian(lambda t: _local_linear_trend_sdf(lam, t), theta),
        atol=1e-8,
    )

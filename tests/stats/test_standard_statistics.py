"""Independent numerical contracts for the standard-library adapters."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from quanttoolbox.stats.distributions import (
    inverse_gaussian_cdf,
    inverse_gaussian_pdf,
    lognormal_cdf,
    lognormal_pdf,
)
from quanttoolbox.stats.moments import kurtosis, rolling_correlation, rolling_volatility, skewness


@pytest.mark.parametrize(
    "cdf,pdf,args",
    [
        (lognormal_cdf, lognormal_pdf, (0.3, 0.7)),
        (inverse_gaussian_cdf, inverse_gaussian_pdf, (1.4, 3.2)),
    ],
)
def test_positive_distribution_support_shapes_and_missing_values(cdf, pdf, args):
    x = np.array([[-np.inf, -1, 0], [1, np.inf, np.nan]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        probabilities, densities = cdf(x, *args), pdf(x, *args)
    assert probabilities.shape == densities.shape == x.shape
    assert_allclose(probabilities[0], 0)
    assert probabilities[1, 1] == 1
    assert_allclose(densities[0], 0)
    assert densities[1, 1] == 0
    assert np.isnan(probabilities[1, 2]) and np.isnan(densities[1, 2])
    assert np.shape(cdf(1.0, *args)) == np.shape(pdf(1.0, *args)) == ()
    assert cdf(np.empty((0, 3)), *args).shape == (0, 3)
    assert pdf(np.empty((0, 3)), *args).shape == (0, 3)


@pytest.mark.parametrize("mu,sigma", [(-2, 0.2), (0, 1), (2, 0.8)])
def test_lognormal_median_and_jacobian(mu, sigma):
    median = np.exp(mu)
    assert_allclose(lognormal_cdf(median, mu, sigma), 0.5)
    assert_allclose(lognormal_pdf(median, mu, sigma), 1 / (median * sigma * np.sqrt(2 * np.pi)))
    total, _ = quad(lambda x: float(lognormal_pdf(x, mu, sigma)), 0, np.inf)
    assert_allclose(total, 1, atol=2e-8)


@pytest.mark.parametrize("mu", [-1000.0, 1000.0])
def test_lognormal_extreme_log_location_does_not_require_exp_mu(mu):
    # At x=1, sigma=abs(mu), the transformed normal density is phi(1)/sigma.
    sigma = abs(mu)
    assert_allclose(lognormal_pdf(1, mu, sigma), np.exp(-0.5) / (sigma * np.sqrt(2 * np.pi)))
    expected = 0.15865525393145707 if mu > 0 else 0.8413447460685429
    assert_allclose(lognormal_cdf(1, mu, sigma), expected)


def test_distribution_parameter_broadcasting_preserves_axes():
    x = np.array([[0.5], [1], [2]])
    for fun in (lognormal_cdf, lognormal_pdf, inverse_gaussian_cdf, inverse_gaussian_pdf):
        actual = fun(x, np.array([0.6, 1.4]), np.array([0.8, 2.2]))
        expected = np.column_stack([fun(x[:, 0], 0.6, 0.8), fun(x[:, 0], 1.4, 2.2)])
        assert actual.shape == (3, 2)
        assert_allclose(actual, expected)


@pytest.mark.parametrize("lam", [1000.0, 1e6])
def test_inverse_gaussian_concentrated_cdf_against_density_quadrature(lam):
    # Integrate in standard-deviation units so a narrow density is resolved.
    scale = np.sqrt(lam)

    def density_in_standard_units(z):
        x = 1 + z / scale
        return np.exp(-z * z / (2 * x)) / np.sqrt(2 * np.pi * x**3)

    z = np.array([-3.0, 0.0, 3.0])
    expected = [quad(density_in_standard_units, -12, float(t), epsabs=1e-13)[0] for t in z]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = inverse_gaussian_cdf(1 + z / scale, 1, lam)
    assert_allclose(actual, expected, atol=3e-13, rtol=3e-11)
    assert np.all(np.diff(actual) > 0)
    assert np.all((actual >= 0) & (actual <= 1))


@pytest.mark.parametrize("mu,lam", [(0.8, 1.2), (2.0, 5.0)])
def test_inverse_gaussian_density_normalization_mean_and_variance(mu, lam):
    integrals = [
        quad(lambda x, k=k: x**k * float(inverse_gaussian_pdf(x, mu, lam)), 0, np.inf)[0]
        for k in range(3)
    ]
    assert_allclose(integrals, [1, mu, mu**2 + mu**3 / lam], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    "function,args",
    [
        (lognormal_cdf, (0, -1)),
        (lognormal_pdf, (0, -1)),
        (inverse_gaussian_cdf, (-1, 2)),
        (inverse_gaussian_pdf, (1, 0)),
    ],
)
def test_invalid_distribution_parameters_return_nan(function, args):
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.isnan(function(1.0, *args))


@pytest.mark.parametrize("offset,scale", [(0.0, 1.0), (2.0**40, 2.0**-10), (0.0, 1e-40)])
def test_standardized_moments_keep_raw_biased_and_translation_conventions(offset, scale):
    x = offset + scale * np.array([-1, -1, 2.0])
    assert_allclose(skewness(x), [1 / np.sqrt(2)], atol=1e-14)
    assert_allclose(kurtosis(x), [1.5], atol=1e-14)
    assert skewness(x).shape == kurtosis(x).shape == (1,)


@pytest.mark.parametrize("function,expected", [(skewness, 1 / np.sqrt(2)), (kurtosis, 1.5)])
def test_moments_omit_missing_values_per_column_and_keep_undefined_columns(function, expected):
    data = np.array(
        [
            [-1, 5, np.nan, 1],
            [-1, 5, np.nan, np.inf],
            [2, np.nan, np.nan, 2],
            [np.nan, 5, np.nan, 3],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        actual = function(data)
        empty = function(np.empty((0, 2)))
    assert_allclose(actual, [expected, np.nan, np.nan, np.nan], equal_nan=True)
    assert empty.shape == (2,) and np.isnan(empty).all()


@pytest.mark.parametrize("lags", [0, 1, 4, 5, 12, 100])
@pytest.mark.parametrize("method", [0, 1])
def test_rolling_volatility_against_independent_window_statistics(lags, method):
    rng = np.random.default_rng(26)
    data = 100 + rng.normal(size=(45, 3))
    data[[3, 8, 20], 0] = np.nan
    data[8:17, 1] = np.nan
    values = data[1:] / data[:-1] - 1 if method else data
    expected = np.full(values.shape, np.nan)
    for i in range(lags, len(values)):
        for j in range(values.shape[1]):
            sample = values[i - lags : i + 1, j]
            sample = sample[~np.isnan(sample)].astype(np.longdouble)
            if len(sample) >= max(2, np.ceil(lags / 2)):
                expected[i, j] = np.std(sample, ddof=1)
    assert_allclose(
        rolling_volatility(data, lags, method), expected, atol=2e-13, rtol=1e-10, equal_nan=True
    )


def test_rolling_volatility_large_location_and_infinite_window_recovery():
    values = 2.0**40 + np.arange(20) * 2.0**-10
    actual = rolling_volatility(values, 4)
    assert_allclose(actual[4:, 0], np.sqrt(2.5) * 2.0**-10, atol=1e-16)
    values[7] = np.inf
    actual = rolling_volatility(values, 4)
    assert np.isnan(actual[7:12]).all()
    assert_allclose(actual[12:, 0], np.sqrt(2.5) * 2.0**-10, atol=1e-16)


@pytest.mark.parametrize("scale", [1e-200, 1e200, 1e308])
def test_rolling_volatility_does_not_square_extreme_scales_directly(scale):
    values = scale * np.array([1.0, -1.0, 1.0, -1.0])
    actual = rolling_volatility(values, 2)[2:, 0]
    assert np.isfinite(actual).all() and np.all(actual > 0)
    assert_allclose(actual / scale, np.sqrt(4 / 3), rtol=2e-15)


@pytest.mark.parametrize("shape", [(0,), (0, 3), (3, 0)])
def test_rolling_volatility_empty_shapes(shape):
    expected = (0, 1) if shape == (0,) else shape
    assert rolling_volatility(np.empty(shape), 4).shape == expected


@pytest.mark.parametrize("lags", [-1, 1.5, True])
def test_rolling_volatility_rejects_invalid_window(lags):
    with pytest.raises(ValueError, match="nonnegative integer"):
        rolling_volatility(np.arange(6.0), lags)


def test_local_rolling_correlation_keeps_translation_invariance():
    x = 1e9 + np.arange(12.0)
    y = 2e9 + 2 * np.arange(12.0)
    rho, sx, sy = rolling_correlation(x, y, 4)
    assert_allclose(rho[4:], 1, atol=1e-14)
    assert_allclose(sx[4:], np.sqrt(2.5))
    assert_allclose(sy[4:], 2 * np.sqrt(2.5))

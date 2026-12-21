"""Independent shape, support and moment checks for uniform means."""

import numpy as np
import pytest
from scipy.integrate import quad

from quanttoolbox.stats.distributions import bates_cdf, bates_pdf


@pytest.mark.parametrize("n", [1, 2, 5, 50, 200])
def test_bates_support_symmetry_and_probability_bounds(n):
    x = np.linspace(0, 1, 101)
    cdf, pdf = bates_cdf(x, n), bates_pdf(x, n)
    assert np.all(np.isfinite(cdf)) and np.all(np.isfinite(pdf))
    assert np.all((cdf >= 0) & (cdf <= 1))
    assert np.all(np.diff(cdf) >= -1e-14)
    assert np.all(pdf >= 0)
    np.testing.assert_allclose(cdf + cdf[::-1], 1, atol=2e-13)
    np.testing.assert_allclose(pdf, pdf[::-1], atol=2e-12)
    np.testing.assert_array_equal(bates_cdf([-np.inf, -0.5, 1.5, np.inf], n), [0, 0, 1, 1])
    np.testing.assert_array_equal(bates_pdf([-np.inf, -0.5, 1.5, np.inf], n), [0, 0, 0, 0])
    np.testing.assert_array_equal(bates_pdf([0, 1], n), [1, 1] if n == 1 else [0, 0])


def test_bates_two_uniforms_has_triangular_density():
    x = np.array([[0, 0.1, 0.25], [0.5, 0.75, 1]])
    np.testing.assert_allclose(bates_pdf(x, 2), 4 * np.minimum(x, 1 - x))
    expected = np.where(x <= 0.5, 2 * x**2, 1 - 2 * (1 - x) ** 2)
    np.testing.assert_allclose(bates_cdf(x, 2), expected)


@pytest.mark.parametrize("n", [1, 3, 30])
def test_bates_integrated_moments(n):
    mass = quad(lambda x: float(bates_pdf(x, n)), 0, 1)[0]
    mean = quad(lambda x: x * float(bates_pdf(x, n)), 0, 1)[0]
    variance = quad(lambda x: (x - 0.5) ** 2 * float(bates_pdf(x, n)), 0, 1)[0]
    np.testing.assert_allclose([mass, mean, variance], [1, 0.5, 1 / (12 * n)], atol=2e-8)


@pytest.mark.parametrize("function", [bates_cdf, bates_pdf])
def test_bates_shapes_and_nan(function):
    assert function(0.5, np.int64(3)).shape == ()
    assert function(np.empty((0, 2)), 3).shape == (0, 2)
    values = function([[0.5, np.nan]], 3)
    assert values.shape == (1, 2) and np.isnan(values[0, 1])


@pytest.mark.parametrize("n", [0, -1, 2.5, 3.0, True, np.nan, np.inf, [2]])
@pytest.mark.parametrize("function", [bates_cdf, bates_pdf])
def test_bates_rejects_invalid_count(function, n):
    with pytest.raises(ValueError, match="positive integer"):
        function([0.5], n)

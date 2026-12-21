"""Independent checks of weighted/restricted least-squares fitting."""

import numpy as np
import pytest
import statsmodels.api as sm
from numpy.testing import assert_allclose
from scipy.linalg import lstsq

from quanttoolbox.econometrics.estimation import ols_estimation


def test_nearly_collinear_weighted_fit_matches_pivoted_qr():
    z = np.linspace(-1.0, 1.0, 50)
    x = np.column_stack([np.ones(50), z, z + 1e-8 * np.cos(np.arange(50))])
    y = x @ np.array([0.75, 2.0, -1.0]) + 0.01 * np.sin(np.arange(50))
    w = np.linspace(0.5, 2.0, 50)
    expected, _, _, _ = lstsq(np.sqrt(w)[:, None] * x, np.sqrt(w) * y, lapack_driver="gelsy")
    result = ols_estimation(y, x, weights=w)
    assert_allclose(x @ result.beta, x @ expected, atol=1e-8, rtol=0)
    assert np.isfinite(result.stderr).all()
    assert_allclose(x.T @ (w * result.residuals), 0, atol=1e-7)


def test_ordinary_weighted_covariance_matches_statsmodels():
    rng = np.random.default_rng(413)
    x = np.column_stack([np.ones(80), rng.normal(size=(80, 2))])
    y = x @ np.array([1.0, -0.5, 2.0]) + rng.normal(size=80)
    w = np.linspace(0.2, 2.0, 80)
    expected = sm.WLS(y, x, weights=w).fit()
    result = ols_estimation(y, x, weights=w)
    assert_allclose(result.beta, expected.params, atol=1e-13)
    assert_allclose(result.vcv, expected.cov_params(), rtol=1e-12, atol=1e-14)
    assert_allclose(result.sigma2, expected.scale, rtol=1e-13)


def test_affine_restriction_is_preserved_and_uncertainty_maps_from_free_fit():
    rng = np.random.default_rng(86)
    x = np.column_stack([np.ones(40), rng.normal(size=(40, 2))])
    rr = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    offset = np.array([0.0, 0.5, -0.5])
    w = np.linspace(0.3, 1.7, 40)
    y = x @ (rr @ [0.2, 1.5] + offset) + rng.normal(size=40)
    reference = sm.WLS(y - x @ offset, x @ rr, weights=w).fit()
    result = ols_estimation(y, x, restriction=(rr, offset), weights=w)
    assert_allclose(result.beta, rr @ reference.params + offset, atol=1e-13)
    assert_allclose(result.beta[1] - result.beta[2], 1.0, atol=1e-13)
    assert_allclose(result.vcv, rr @ reference.cov_params() @ rr.T, atol=1e-13)
    assert result.df_residual == 38


def test_zero_weight_and_nan_rows_are_excluded_from_residual_degrees_of_freedom():
    x = np.column_stack([np.ones(6), np.arange(6.0)])
    y = np.array([1.0, 3.0, 1000.0, np.nan, 10.0, 12.0])
    w = np.array([1.0, 2.0, 0.0, 1.0, 3.0, 1.0])
    valid = np.array([True, True, False, False, True, True])
    reference = sm.WLS(y[valid], x[valid], weights=w[valid]).fit()
    result = ols_estimation(y, x, weights=w)
    assert result.n_obs == 6 and result.n_obs_valid == 4
    assert result.df_residual == 2
    assert np.isnan(result.residuals[~valid]).all()
    assert_allclose(result.beta, reference.params, atol=1e-13)
    assert_allclose(result.vcv, reference.cov_params(), atol=1e-13)


def test_nonidentifiable_free_design_fails_explicitly():
    z = np.arange(10.0)
    x = np.column_stack([np.ones(10), z, z])
    with pytest.raises(ValueError, match="not identifiable"):
        ols_estimation(z, x)
    # The same design is identifiable after imposing equality of the duplicate slopes.
    rr = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    result = ols_estimation(1.0 + z, x, restriction=(rr, np.zeros(3)))
    assert_allclose(result.beta, [1.0, 0.5, 0.5], atol=1e-13)


def test_fixed_coefficients_need_no_free_design_inversion():
    x = np.column_stack([np.ones(4), np.arange(4.0)])
    y = x @ np.array([1.0, 2.0]) + np.array([-1.0, 1.0, -1.0, 1.0])
    result = ols_estimation(y, x, restriction=(np.empty((2, 0)), np.array([1.0, 2.0])))
    assert_allclose(result.beta, [1.0, 2.0])
    assert_allclose(result.vcv, 0)
    assert result.df_residual == 4
    assert np.isnan(result.f_stat)


@pytest.mark.parametrize(
    "weights", [[1.0, -1.0, 1.0], [1.0, np.nan, 1.0], [1.0, np.inf, 1.0], [1.0]]
)
def test_invalid_weights_are_rejected(weights):
    with pytest.raises(ValueError, match="finite nonnegative"):
        ols_estimation([1.0, 2.0, 3.0], np.ones((3, 1)), weights=weights)


def test_empty_or_saturated_estimation_is_rejected():
    with pytest.raises(ValueError, match="positive-weight observation"):
        ols_estimation([1.0, 2.0], np.ones((2, 1)), weights=[0.0, 0.0])
    with pytest.raises(ValueError, match="positive residual degrees"):
        ols_estimation([1.0, 2.0], np.eye(2))

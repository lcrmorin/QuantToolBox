"""Independent coefficient and inference checks for ill-conditioned OLS."""

import numpy as np
import pytest
import statsmodels.api as sm
from numpy.testing import assert_allclose
from scipy.linalg import lstsq

from quanttoolbox.stats.regression.ols import ols


def test_duplicate_columns_return_minimum_norm_fit_without_false_inference():
    t = np.arange(-2.0, 3.0)
    x = np.column_stack([np.ones(5), t, t])
    noise = np.array([1.0, -2.0, 2.0, -2.0, 1.0])
    y = 1.0 + 2.0 * t + noise
    result = ols(y, x)
    assert_allclose(result.beta, [1.0, 1.0, 1.0], atol=1e-14)
    assert_allclose(result.residuals, noise, atol=1e-14)
    assert result.rank == 2
    assert result.df_residual == 3
    assert_allclose(result.sigma**2, 14 / 3)
    assert np.isnan(result.vcv).all()
    assert np.isnan(result.stderr).all()


def test_nearly_collinear_design_matches_independent_qr_predictions():
    t = np.linspace(-1.0, 1.0, 50)
    x = np.column_stack([np.ones(t.size), t, t + 1e-8 * np.cos(np.arange(t.size))])
    y = x @ np.array([0.75, 2.0, -1.0]) + 0.01 * np.sin(np.arange(t.size))
    beta_qr, _, rank_qr, _ = lstsq(x, y, lapack_driver="gelsy")
    result = ols(y, x)
    assert result.rank == rank_qr == 3
    assert_allclose(x @ result.beta, x @ beta_qr, atol=1e-8, rtol=0)
    assert_allclose(x.T @ result.residuals, 0, atol=1e-7)
    assert np.isfinite(result.stderr).all()


@pytest.mark.parametrize("intercept", [False, True])
def test_full_rank_homoskedastic_inference_matches_statsmodels(intercept):
    rng = np.random.default_rng(20261220)
    x = rng.normal(size=(80, 3))
    if intercept:
        x = np.column_stack([np.ones(80), x])
    y = 2.5 + x @ np.linspace(-1.0, 1.0, x.shape[1]) + rng.normal(size=80)
    expected = sm.OLS(y, x).fit()
    result = ols(y, x)
    assert_allclose(result.beta, expected.params, atol=2e-14)
    assert_allclose(result.sigma**2, expected.scale, rtol=1e-13)
    assert_allclose(result.vcv, expected.cov_params(), rtol=1e-12, atol=1e-14)
    assert_allclose(result.stderr, expected.bse, rtol=1e-12)
    assert result.nobs == result.nobs_valid == 80
    assert result.df_residual == 80 - x.shape[1]


def test_missing_rows_preserve_layout_but_use_observed_degrees_of_freedom():
    x = np.column_stack([np.ones(6), np.arange(6.0)])
    y = np.array([2.0, 3.0, np.nan, 7.0, 8.0, 12.0])
    x[4, 1] = np.nan
    valid = np.array([True, True, False, True, False, True])
    reference = sm.OLS(y[valid], x[valid]).fit()
    result = ols(y, x)
    assert result.nobs == 6
    assert result.nobs_valid == 4
    assert result.df_residual == 2
    assert np.isnan(result.residuals[~valid]).all()
    assert_allclose(result.residuals[valid], reference.resid, atol=1e-14)
    assert_allclose(result.vcv, reference.cov_params(), rtol=1e-12)


@pytest.mark.parametrize(
    "x,y,expected",
    [
        (np.eye(2), [2.0, 3.0], [2.0, 3.0]),
        (np.array([[1.0, 1.0]]), [2.0], [1.0, 1.0]),
    ],
)
def test_no_residual_degrees_of_freedom_returns_fit_but_no_inference(x, y, expected):
    result = ols(y, x)
    assert_allclose(result.beta, expected, atol=1e-14)
    assert result.df_residual == 0
    assert np.isnan(result.sigma)
    assert np.isnan(result.vcv).all()
    assert np.isnan(result.stderr).all()


def test_zero_rank_has_zero_fitted_values_and_unidentified_coefficients():
    result = ols([1.0, 2.0, 3.0], np.zeros((3, 2)))
    assert_allclose(result.beta, 0)
    assert result.rank == 0
    assert result.df_residual == 3
    assert_allclose(result.sigma**2, 14 / 3)
    assert np.isnan(result.vcv).all()


@pytest.mark.parametrize(
    "x,y,match",
    [
        (np.ones((2, 1)), [np.nan, np.nan], "valid observation"),
        (np.empty((0, 1)), [], "valid observation"),
        (np.ones(2), [1.0, 2.0], "2-D design"),
        (np.ones((3, 1)), [1.0, 2.0], "one row per response"),
        (np.empty((2, 0)), [1.0, 2.0], "nonempty-column"),
        (np.array([[1.0], [np.inf]]), [1.0, 2.0], "infinite"),
        (np.ones((2, 1)), [1.0, np.inf], "infinite"),
    ],
)
def test_invalid_or_empty_ols_data_is_rejected(x, y, match):
    with pytest.raises(ValueError, match=match):
        ols(y, x)

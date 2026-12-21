"""Independent omnibus-diagnostic checks for weighted and restricted designs."""

import numpy as np
import pytest
import statsmodels.api as sm
from numpy.testing import assert_allclose

from quanttoolbox.econometrics.estimation import ols_estimation


@pytest.mark.parametrize("constant_kind", ["absent", "explicit", "implicit"])
@pytest.mark.parametrize("weighted", [False, True])
def test_f_and_adjusted_r_squared_match_statsmodels(constant_kind, weighted):
    z = np.linspace(-1.0, 1.0, 25)
    if constant_kind == "explicit":
        x = np.column_stack([np.ones(25), z, z * z])
    elif constant_kind == "implicit":
        # Neither column is constant, but their sum is one.
        x = np.column_stack([z, 1 - z, z * z])
    else:
        x = np.column_stack([z, z * z])
    y = 1 + 2 * z + 3 * z * z + 0.1 * np.cos(np.arange(25))
    w = np.linspace(0.5, 2.0, 25) if weighted else np.ones(25)
    reference = sm.WLS(y, x, weights=w).fit()
    result = ols_estimation(y, x, weights=w)
    assert result.has_intercept == (constant_kind != "absent")
    assert result.df_model == reference.df_model
    assert result.f_test_available
    assert_allclose(result.f_stat, reference.fvalue, rtol=2e-12)
    assert_allclose(result.f_pvalue, reference.f_pvalue, rtol=2e-12)
    adjusted = result.r_squared_centered_adj if result.has_intercept else result.r_squared_adj
    assert_allclose(adjusted, reference.rsquared_adj, atol=1e-14)
    # Both explicit fields retain their own centered/uncentered definitions.
    rss = np.sum(w * result.residuals**2)
    assert_allclose(result.r_squared_adj, 1 - (rss / result.df_residual) / (np.sum(w * y**2) / 25))


def test_near_constant_single_column_is_not_an_intercept():
    z = np.linspace(-1.0, 1.0, 30)
    x = (1 + 1e-8 * z)[:, None]
    y = 2 + z + 0.1 * np.sin(np.arange(30))
    reference = sm.OLS(y, x).fit()
    result = ols_estimation(y, x)
    assert result.has_intercept is False
    assert result.df_model == 1
    assert result.f_test_available
    assert_allclose(result.f_stat, reference.fvalue, rtol=1e-12)


@pytest.mark.parametrize("keep_intercept", [False, True])
def test_homogeneous_restriction_uses_effective_free_design(keep_intercept):
    z = np.linspace(-1.0, 1.0, 30)
    x = np.column_stack([np.ones(30), z, z * z])
    y = 0.5 + 2 * z + 0.2 * np.cos(np.arange(30))
    w = np.linspace(0.5, 1.5, 30)
    rr = np.eye(3)[:, [0, 1] if keep_intercept else [1, 2]]
    reference = sm.WLS(y, x @ rr, weights=w).fit()
    result = ols_estimation(y, x, restriction=(rr, np.zeros(3)), weights=w)
    assert result.has_intercept == keep_intercept
    assert result.df_model == reference.df_model
    assert result.f_test_available
    assert_allclose(result.f_stat, reference.fvalue, rtol=1e-12)
    assert_allclose(result.f_pvalue, reference.f_pvalue, rtol=1e-12)


@pytest.mark.parametrize("fixed_intercept", [False, True])
def test_nonzero_affine_offsets_do_not_invent_an_omnibus_null(fixed_intercept):
    z = np.linspace(-1.0, 1.0, 25)
    x = np.column_stack([np.ones(25), z, z * z])
    y = 1 + 2 * z + 0.1 * np.cos(np.arange(25))
    if fixed_intercept:
        rr, offset = np.eye(3)[:, 1:], np.array([1.0, 0.0, 0.0])
    else:
        rr, offset = np.eye(3)[:, :2], np.array([0.0, 0.0, 0.5])
    result = ols_estimation(y, x, restriction=(rr, offset))
    assert result.has_intercept == (not fixed_intercept)
    assert not result.f_test_available
    assert np.isnan(result.f_stat)
    assert np.isnan(result.f_pvalue)


def test_intercept_detection_uses_only_positive_weight_observed_rows():
    z = np.linspace(-1.0, 1.0, 20)
    x = np.column_stack([np.ones(20), z])
    y = 1 + 2 * z + 0.1 * np.cos(np.arange(20))
    w = np.linspace(1.0, 2.0, 20)
    w[0] = 0.0
    x[0, 0] = 999.0  # excluded row must not erase the free intercept
    y[1] = np.nan
    reference = sm.WLS(y[2:], x[2:], weights=w[2:]).fit()
    result = ols_estimation(y, x, weights=w)
    assert result.has_intercept
    assert result.n_obs_valid == 18
    assert_allclose(result.f_stat, reference.fvalue, rtol=1e-12)
    assert_allclose(result.r_squared_centered_adj, reference.rsquared_adj, atol=1e-14)


def test_intercept_only_and_zero_variation_have_no_omnibus_test():
    y = np.array([1.0, 3.0, 2.0, 5.0])
    only_intercept = ols_estimation(y, np.ones((4, 1)))
    assert only_intercept.has_intercept
    assert only_intercept.df_model == 0
    assert not only_intercept.f_test_available
    assert np.isnan(only_intercept.f_stat)
    no_variation = ols_estimation(np.zeros(4), np.arange(1.0, 5.0)[:, None])
    assert not no_variation.f_test_available
    assert np.isnan(no_variation.f_stat)
    assert np.isnan(no_variation.f_pvalue)

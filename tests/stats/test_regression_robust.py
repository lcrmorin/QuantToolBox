"""Tests for quanttoolbox.stats.regression.robust."""

import numpy as np

from quanttoolbox.stats.regression.ols import ols
from quanttoolbox.stats.regression.quantile import quantile_regression
from quanttoolbox.stats.regression.robust import (
    RobustRegressionConfig,
    huber_regression,
    inverse_quantile_m_regression,
    lad_regression,
    quantile_m_regression,
)


def test_lad_regression_recovers_coefficients_no_outliers(rng):
    n = 500
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0])
    y = x @ true_beta + rng.standard_normal(n) * 0.1

    result = lad_regression(y, x)
    # LAD's reciprocal-absolute-residual weighting is not smooth near zero, so it often
    # doesn't hit the strict `converged` flag even once beta has
    # stabilized -- check coefficient accuracy directly instead.
    assert np.allclose(result.beta, true_beta, atol=0.1)


def test_lad_regression_robust_to_outliers_vs_ols(rng):
    n = 300
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0])
    y = x @ true_beta + rng.standard_normal(n) * 0.1

    # inject a few large outliers
    y_contaminated = y.copy()
    outlier_idx = rng.choice(n, size=10, replace=False)
    y_contaminated[outlier_idx] += rng.choice([-1, 1], size=10) * 50.0

    lad_result = lad_regression(y_contaminated, x)
    ols_result = ols(y_contaminated, x)

    # LAD should stay much closer to the true slope than OLS under outliers
    lad_error = np.abs(lad_result.beta[1] - true_beta[1])
    ols_error = np.abs(ols_result.beta[1] - true_beta[1])
    assert lad_error < ols_error


def test_huber_regression_matches_ols_without_outliers(rng):
    n = 500
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    true_beta = np.array([0.5, -1.5])
    y = x @ true_beta + rng.standard_normal(n) * 0.2

    huber_result = huber_regression(y, x, c=1.345)
    ols_result = ols(y, x)
    assert np.allclose(huber_result.beta, ols_result.beta, atol=0.05)


def test_huber_regression_robust_to_outliers_vs_ols(rng):
    n = 300
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    true_beta = np.array([0.5, -1.5])
    y = x @ true_beta + rng.standard_normal(n) * 0.2

    y_contaminated = y.copy()
    outlier_idx = rng.choice(n, size=8, replace=False)
    y_contaminated[outlier_idx] += 30.0

    huber_result = huber_regression(y_contaminated, x, c=1.345)
    ols_result = ols(y_contaminated, x)

    huber_error = np.abs(huber_result.beta[1] - true_beta[1])
    ols_error = np.abs(ols_result.beta[1] - true_beta[1])
    assert huber_error < ols_error


def test_quantile_m_regression_median_close_to_lad(rng):
    n = 500
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0])
    y = x @ true_beta + rng.standard_normal(n) * 0.2

    q50 = quantile_m_regression(y, x, alpha=0.5)
    lad = lad_regression(y, x)
    # alpha=0.5 quantile M-regression should closely match LAD (both estimate the median)
    assert np.allclose(q50.beta, lad.beta, atol=0.1)


def test_quantile_m_regression_matches_lp_quantile_regression(rng):
    n = 1000
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0])
    y = x @ true_beta + rng.standard_normal(n) * 0.3

    for alpha in [0.25, 0.5, 0.75]:
        irls_result = quantile_m_regression(y, x, alpha=alpha)
        lp_beta, _, _ = quantile_regression(y, x, tau=alpha)
        # IRLS is an approximation of the same LP problem -- should agree reasonably
        assert np.allclose(irls_result.beta, lp_beta, atol=0.15)


def test_inverse_quantile_m_regression_alpha_half_matches_quantile():
    rng = np.random.default_rng(3)
    n = 500
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0])
    y = x @ true_beta + rng.standard_normal(n) * 0.2

    q = quantile_m_regression(y, x, alpha=0.5)
    iq = inverse_quantile_m_regression(y, x, alpha=0.5)
    # at alpha=0.5 both loss functions coincide (symmetric case)
    assert np.allclose(q.beta, iq.beta, atol=0.1)


def test_robust_regression_returns_full_diagnostics(rng):
    n = 200
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    y = x @ np.array([1.0, 2.0]) + rng.standard_normal(n) * 0.2

    result = lad_regression(y, x)
    assert result.beta.shape == (2,)
    assert result.stderr.shape == (2,)
    assert result.vcv.shape == (2, 2)
    assert result.residuals.shape == (n,)
    assert 0 <= result.r_squared <= 1
    assert result.df_residual == n - 2
    assert result.n_obs == n
    assert result.n_obs_valid == n
    assert result.n_obs_missing == 0


def test_robust_regression_drops_nan_rows(rng):
    n = 200
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    y = x @ np.array([1.0, 2.0]) + rng.standard_normal(n) * 0.1
    y[10] = np.nan

    result = lad_regression(y, x)
    assert result.n_obs == n
    assert result.n_obs_valid == n - 1
    assert result.n_obs_missing == 1
    assert np.isnan(result.residuals[10])


def test_custom_config_tighter_tolerance_converges(rng):
    # use Huber (smooth loss) rather than LAD here, since LAD's weight
    # function is not smooth near zero residuals and often won't hit a
    # strict convergence tolerance even once beta has stabilized (see
    # lad_regression's docstring).
    n = 200
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    y = x @ np.array([1.0, 2.0]) + rng.standard_normal(n) * 0.1

    config = RobustRegressionConfig(eps=1e-8, max_iters=1000)
    result = huber_regression(y, x, c=1.345, config=config)
    assert result.converged


def test_huber_uses_standard_loss_and_score():
    # Four central observations and two symmetric high outliers give the
    # exact estimating equation -4*intercept + 2*c = 0, with zero slope.
    from scipy.special import huber

    x = np.column_stack([np.ones(6), [-1, 1, -1, 1, -1, 1]])
    y = np.array([0, 0, 0, 0, 10, 10], dtype=float)
    c = 1.345
    result = huber_regression(y, x, c=c, config=RobustRegressionConfig(eps=1e-10))
    assert result.converged
    assert np.allclose(result.beta, [c / 2, 0], atol=1e-9)
    assert np.allclose(x.T @ np.clip(result.residuals, -c, c), 0, atol=1e-8)
    # The previously implemented half-sized tail score has a larger standard loss.
    wrong_beta = np.array([c / 4, 0])
    assert huber(c, result.residuals).sum() < huber(c, y - x @ wrong_beta).sum()


def test_loss_rescaling_preserves_covariance_and_inference():
    from quanttoolbox.stats.regression.robust import robust_regression

    rng = np.random.default_rng(42)
    x = np.column_stack([np.ones(60), np.linspace(-2, 2, 60)])
    y = x @ [0.7, 1.2] + rng.normal(size=60) * (0.1 + np.abs(x[:, 1]))
    results = [
        robust_regression(
            y,
            x,
            lambda u, s=scale: s * u**2 / 2,
            lambda u, s=scale: s * u,
            rho_second=lambda u, s=scale: np.full_like(u, s),
        )
        for scale in [0.1, 1.0, 2.0, 100.0]
    ]
    for result in results:
        assert result.inference_available
        assert np.allclose(result.beta, results[0].beta, atol=1e-12)
        assert np.allclose(result.vcv, results[0].vcv, atol=1e-12)
        assert np.allclose(result.p_value, results[0].p_value, atol=1e-12)


def test_quadratic_loss_matches_ols_hc1_covariance():
    from statsmodels.regression.linear_model import OLS

    from quanttoolbox.stats.regression.robust import robust_regression

    rng = np.random.default_rng(12)
    x = np.column_stack([np.ones(80), rng.normal(size=80)])
    y = x @ [1.1, -0.5] + rng.normal(size=80) * (0.2 + np.abs(x[:, 1]))
    result = robust_regression(y, x, lambda u: u**2 / 2, lambda u: u)
    reference = OLS(y, x).fit(cov_type="HC1", use_t=False)
    assert result.converged and result.inference_available
    assert np.allclose(result.beta, reference.params, atol=1e-10)
    assert np.allclose(result.vcv, reference.cov_params(), rtol=1e-7)
    assert np.allclose(result.p_value, reference.pvalues, atol=1e-9)


def test_numerical_score_fallback_matches_quadratic_fit():
    from quanttoolbox.stats.regression.robust import robust_regression

    x = np.column_stack([np.ones(8), np.arange(8)])
    y = np.array([0, 2, 1, 4, 7, 6, 8, 11], dtype=float)
    numerical = robust_regression(y, x, lambda u: u**2 / 2)
    analytical = robust_regression(y, x, lambda u: u**2 / 2, lambda u: u)
    assert numerical.inference_available
    assert np.allclose(numerical.beta, analytical.beta, atol=1e-7)
    assert np.allclose(numerical.vcv, analytical.vcv, rtol=1e-4)


def test_huber_cutoff_scales_with_response_units():
    x = np.column_stack([np.ones(6), [-1, 1, -1, 1, -1, 1]])
    y = np.array([0, 0, 0, 0, 10, 10], dtype=float)
    config = RobustRegressionConfig(eps=1e-10)
    original = huber_regression(y, x, c=1.345, config=config)
    scaled = huber_regression(7 * y, x, c=7 * 1.345, config=config)
    assert np.allclose(scaled.beta, 7 * original.beta, atol=1e-8)
    assert np.allclose(scaled.vcv, 49 * original.vcv, atol=1e-8)


def test_huber_intercept_only_and_constant_response_diagnostics():
    x = np.ones((6, 1))
    y = np.array([0, 0, 0, 0, 10, 10], dtype=float)
    result = huber_regression(y, x)
    assert result.converged and result.inference_available
    assert np.allclose(result.beta, [1.345 / 2], atol=1e-6)
    assert np.isnan(result.f_stat) and np.isnan(result.f_pvalue)
    constant = huber_regression(np.ones(6), x)
    assert np.allclose(constant.beta, [1])
    assert np.isnan(constant.r_squared_centered)
    assert np.isnan(constant.f_stat) and np.isnan(constant.f_pvalue)


def test_nonsmooth_scores_do_not_report_spurious_inference():
    x = np.column_stack([np.ones(9), np.arange(9)])
    y = np.array([0, 2, 1, 4, 7, 6, 8, 11, 12], dtype=float)
    results = [
        lad_regression(y, x),
        quantile_m_regression(y, x, 0.3),
        inverse_quantile_m_regression(y, x, 0.3),
    ]
    for result in results:
        assert not result.inference_available
        assert np.isnan(result.vcv).all()
        assert np.isnan(result.stderr).all()
        assert np.isnan(result.p_value).all()
        assert np.isfinite(result.beta).all()
        assert np.all(result.weights >= 0)


def test_huber_near_zero_residual_weights_are_nonnegative():
    x = np.column_stack([np.ones(8), np.arange(8)])
    y = x @ [1.0, 2.0] + np.array([-1, 1, -1, 1, -1, 1, -1, 1]) * 1e-8
    result = huber_regression(y, x)
    assert result.converged
    assert np.isfinite(result.weights).all()
    assert np.all(result.weights >= 0)
    assert np.allclose(result.beta, [1, 2], atol=1e-7)


def test_unfinished_fit_does_not_report_inference():
    x = np.column_stack([np.ones(6), [-1, 1, -1, 1, -1, 1]])
    result = huber_regression(
        np.array([0, 0, 0, 0, 10, 10]), x, config=RobustRegressionConfig(eps=1e-12, max_iters=1)
    )
    assert not result.converged
    assert not result.inference_available
    assert np.isnan(result.vcv).all()


def test_invalid_cutoff_and_quantile_are_rejected():
    import pytest

    x, y = np.ones((5, 1)), np.arange(5)
    for c in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError, match="c must"):
            huber_regression(y, x, c=c)
    for alpha in [0, 1, -0.1, np.nan]:
        for fit in [quantile_m_regression, inverse_quantile_m_regression]:
            with pytest.raises(ValueError, match="alpha must"):
                fit(y, x, alpha)


def test_flat_huber_score_has_no_inference():
    # The objective is flat around any intercept between these two groups;
    # convergence alone cannot identify its curvature or a standard error.
    result = huber_regression(np.array([-100.0, -100.0, 100.0, 100.0]), np.ones((4, 1)))
    assert result.converged
    assert not result.inference_available
    assert np.isnan(result.vcv).all()
    assert "singular" in result.covariance_method

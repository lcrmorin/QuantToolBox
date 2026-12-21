"""Tests for quanttoolbox.econometrics.estimation."""

import numpy as np

from quanttoolbox.econometrics.estimation import (
    gmm_estimation,
    ml_estimation,
    ols_estimation,
    wald_test,
)


def test_ols_recovers_known_coefficients(rng):
    n = 500
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0])
    y = x @ true_beta + rng.standard_normal(n) * 0.1

    result = ols_estimation(y, x)
    assert np.allclose(result.beta, true_beta, atol=0.05)
    assert result.n_obs_valid == n
    assert 0 <= result.r_squared <= 1


def test_ols_matches_closed_form_ols(rng):
    n = 300
    x = np.column_stack([np.ones(n), rng.standard_normal(n), rng.standard_normal(n)])
    y = rng.standard_normal(n)

    result = ols_estimation(y, x)
    beta_ref, *_ = np.linalg.lstsq(x, y, rcond=None)
    assert np.allclose(result.beta, beta_ref, atol=1e-8)


def test_ols_with_equality_restriction(rng):
    n = 500
    x = np.column_stack([np.ones(n), rng.standard_normal(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0, 2.0])
    y = x @ true_beta + rng.standard_normal(n) * 0.05

    rr = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    r_vec = np.zeros(3)
    result = ols_estimation(y, x, restriction=(rr, r_vec))
    assert np.isclose(result.beta[1], result.beta[2], atol=1e-8)  # restriction exactly enforced
    assert np.allclose(result.beta, true_beta, atol=0.05)


def test_ols_drops_nan_rows(rng):
    n = 200
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    y = x @ np.array([1.0, 2.0])
    y[5] = np.nan
    result = ols_estimation(y, x)
    assert result.n_obs == n
    assert result.n_obs_valid == n - 1
    assert np.isnan(result.residuals[5])


def test_gmm_recovers_ols_via_moment_conditions(rng):
    n = 500
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0])
    y = x @ true_beta + rng.standard_normal(n) * 0.3

    def moments(theta):
        u = y - x @ theta
        return x * u[:, None]

    result = gmm_estimation(moments, sv=np.zeros(2))
    assert result.converged
    assert np.allclose(result.theta, true_beta, atol=0.1)
    assert np.all(result.stderr > 0)


def test_gmm_j_test_zero_when_exactly_identified(rng):
    n = 300
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    y = x @ np.array([1.0, 2.0]) + rng.standard_normal(n) * 0.3

    def moments(theta):
        u = y - x @ theta
        return x * u[:, None]

    result = gmm_estimation(moments, sv=np.zeros(2))
    # exactly identified (2 moments, 2 params) -> J-test is trivially 0
    assert result.j_test == 0.0


def test_ml_recovers_normal_regression_parameters(rng):
    n = 1000
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0])
    true_sigma = 0.5
    y = x @ true_beta + rng.standard_normal(n) * true_sigma

    def logpdf(theta):
        beta, sigma = theta[:2], np.abs(theta[2])
        u = y - x @ beta
        return -0.5 * np.log(2 * np.pi) - np.log(sigma) - 0.5 * (u / sigma) ** 2

    result = ml_estimation(logpdf, sv=np.array([0.0, 0.0, 1.0]))
    assert result.converged
    assert np.allclose(result.theta, [1.0, 2.0, true_sigma], atol=0.1)


def test_ml_covariance_types_all_run(rng):
    n = 500
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    y = x @ np.array([1.0, 2.0]) + rng.standard_normal(n) * 0.4

    def logpdf(theta):
        beta, sigma = theta[:2], np.abs(theta[2])
        u = y - x @ beta
        return -0.5 * np.log(2 * np.pi) - np.log(sigma) - 0.5 * (u / sigma) ** 2

    for cov_type in ["hessian", "opg", "hc"]:
        result = ml_estimation(logpdf, sv=np.array([0.0, 0.0, 1.0]), cov=cov_type)
        assert result.cov_type == cov_type
        assert np.all(np.isfinite(result.stderr))


def test_wald_test_fails_to_reject_true_null(rng):
    n = 500
    x = np.column_stack([np.ones(n), rng.standard_normal(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0, 2.0])  # slopes equal
    y = x @ true_beta + rng.standard_normal(n) * 0.1

    result = ols_estimation(y, x)

    def constraint(theta):
        return np.array([theta[1] - theta[2]])

    wr = wald_test(constraint, result.beta, result.vcv, n_obs=n)
    assert wr.chi2_pvalue > 0.05  # should not reject true null


def test_wald_test_rejects_false_null(rng):
    n = 500
    x = np.column_stack([np.ones(n), rng.standard_normal(n), rng.standard_normal(n)])
    true_beta = np.array([1.0, 2.0, -5.0])  # slopes very different
    y = x @ true_beta + rng.standard_normal(n) * 0.1

    result = ols_estimation(y, x)

    def constraint(theta):
        return np.array([theta[1] - theta[2]])

    wr = wald_test(constraint, result.beta, result.vcv, n_obs=n)
    assert wr.chi2_pvalue < 0.01  # should strongly reject false null


def test_gmm_mean_uncertainty_is_independent_of_start_and_fixed_weight():
    y = np.array([-10.0, -10.0, 10.0, 10.0])
    expected_se = np.std(y, ddof=0) / np.sqrt(len(y))
    for start in (0.0, 1.0):
        for weight in (None, np.array([[0.2]]), np.eye(1), np.array([[5.0]])):
            result = gmm_estimation(
                lambda theta: (y - theta[0])[:, None], np.array([start]), weight_matrix=weight
            )
            assert result.converged
            np.testing.assert_allclose(result.theta, [y.mean()], atol=1e-6)
            np.testing.assert_allclose(result.stderr, [expected_se], rtol=1e-6)


def test_gmm_fixed_weight_covariance_matches_linear_estimator():
    y = np.array([[-1.0, -2.0], [1.0, -2.0], [-1.0, 2.0], [1.0, 2.0]])
    # The criterion is (mean(y1)-theta)^2 + 4*(mean(y2)-2*theta)^2.
    # Its estimator is the mean of (y1+8*y2)/17.
    observations = (y[:, 0] + 8 * y[:, 1]) / 17
    result = gmm_estimation(
        lambda theta: y - theta[0] * np.array([1.0, 2.0]),
        np.array([0.0]),
        weight_matrix=np.diag([1.0, 4.0]),
    )
    assert result.converged
    np.testing.assert_allclose(result.theta, [observations.mean()], atol=1e-8)
    np.testing.assert_allclose(result.vcv, [[np.var(observations) / len(y)]], rtol=1e-6)


def test_gmm_covariance_respects_linear_restriction():
    y = np.array([-10.0, -10.0, 10.0, 10.0])
    rr = np.ones((2, 1))
    result = gmm_estimation(
        lambda theta: (y - theta.sum())[:, None],
        np.array([0.0]),
        restriction=(rr, np.zeros(2)),
    )
    # theta1=theta2=mean(y)/2, so every covariance entry is Var(mean(y))/4.
    assert result.converged
    np.testing.assert_allclose(result.vcv, np.full((2, 2), 6.25), rtol=1e-6)


def test_gmm_does_not_call_failed_inner_optimization_converged(monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    from quanttoolbox.config import EstimationConfig

    module = import_module("quanttoolbox.econometrics.estimation")
    monkeypatch.setattr(
        module, "minimize", lambda fun, x0, **kwargs: SimpleNamespace(x=x0.copy(), success=False)
    )
    result = gmm_estimation(
        lambda theta: np.array([[-1.0], [1.0]]) - theta,
        np.array([0.0]),
        config=EstimationConfig(max_iters=2),
    )
    assert not result.converged


def test_gmm_fixed_missing_rows_use_observed_sample_size():
    y = np.array([-10.0, np.nan, 10.0])
    result = gmm_estimation(lambda theta: (y - theta[0])[:, None], np.array([0.0]))
    assert result.n_obs == 3 and result.n_obs_valid == 2
    np.testing.assert_allclose(result.stderr, [10 / np.sqrt(2)], rtol=1e-6)


def test_ml_rejects_invalid_scale_trials_and_recovers_normal_scale():
    from scipy.stats import norm

    y = np.array([-0.2, 0.2, -0.2, 0.2])
    result = ml_estimation(lambda theta: norm.logpdf(y, scale=theta[0]), np.array([0.5]))
    assert result.converged
    assert result.n_obs_valid == len(y)
    np.testing.assert_allclose(result.theta, [0.2], atol=1e-6)
    np.testing.assert_allclose(result.stderr, [0.2 / np.sqrt(2 * len(y))], rtol=1e-4)


def test_ml_preserves_fixed_missing_rows():
    from scipy.stats import norm

    y = np.array([-0.2, np.nan, 0.2])
    result = ml_estimation(lambda theta: norm.logpdf(y, scale=theta[0]), np.array([0.5]))
    assert result.converged
    assert result.n_obs == 3 and result.n_obs_valid == 2
    assert np.isnan(result.log_l[1])
    np.testing.assert_allclose(result.theta, [0.2], atol=1e-6)


def test_ml_partial_invalid_trial_is_not_a_smaller_sample(monkeypatch):
    from importlib import import_module

    from scipy.optimize import minimize
    from scipy.stats import norm

    module = import_module("quanttoolbox.econometrics.estimation")
    y = np.array([-1.0, 1.0, 10.0])

    def logpdf(theta):
        out = norm.logpdf(y, loc=theta[0])
        if theta[0] < 0.5:
            out[-1] = np.nan
        return out

    def inspect_minimize(fun, x0, **kwargs):
        assert np.isposinf(fun(np.array([0.0])))
        return minimize(fun, x0, **kwargs)

    monkeypatch.setattr(module, "minimize", inspect_minimize)
    result = ml_estimation(logpdf, np.array([1.0]))
    assert result.converged and result.n_obs_valid == 3
    np.testing.assert_allclose(result.theta, [y.mean()], atol=1e-6)


def test_ml_rejects_no_observations_and_invalid_initial_likelihood():
    import pytest

    for logpdf in (
        lambda theta: np.array([np.nan, np.nan]),
        lambda theta: np.array([-np.inf, 0.0]),
    ):
        with pytest.raises(ValueError, match="initial|observation"):
            ml_estimation(logpdf, np.array([0.0]))


def test_ml_invalid_final_point_cannot_report_success(monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    from scipy.stats import norm

    module = import_module("quanttoolbox.econometrics.estimation")
    monkeypatch.setattr(
        module,
        "minimize",
        lambda *args, **kwargs: SimpleNamespace(x=np.array([-0.5]), success=True),
    )
    result = ml_estimation(lambda theta: norm.logpdf([-0.2, 0.2], scale=theta[0]), np.array([0.5]))
    assert not result.converged
    assert np.isneginf(result.sum_log_l)
    assert np.isnan(result.vcv).all()


def test_ml_weighted_objective_and_analytical_score_keep_fixed_sample():
    from scipy.stats import norm

    y = np.array([1.0, 2.0, np.nan, 3.0])
    weights = np.array([1.0, 2.0, 0.0, 1.0])
    result = ml_estimation(
        lambda theta: norm.logpdf(y, loc=theta[0]),
        np.array([0.0]),
        weights=weights,
        jacobian_fn=lambda theta: (y - theta[0])[:, None],
    )
    assert result.converged and result.n_obs_valid == 3
    np.testing.assert_allclose(result.theta, [2.0], atol=1e-6)
    np.testing.assert_allclose(result.vcv, [[0.25]], rtol=1e-6)
    np.testing.assert_allclose(
        result.sum_log_l, np.dot(weights[[0, 1, 3]], norm.logpdf(y[[0, 1, 3]], loc=2.0))
    )


def test_ml_covariance_respects_linear_restriction():
    from scipy.stats import norm

    y = np.array([1.0, 2.0, 3.0, 4.0])
    result = ml_estimation(
        lambda theta: norm.logpdf(y, loc=theta.sum()),
        np.array([0.0]),
        restriction=(np.ones((2, 1)), np.zeros(2)),
    )
    assert result.converged
    np.testing.assert_allclose(result.theta, [1.25, 1.25], atol=1e-6)
    np.testing.assert_allclose(result.vcv, np.full((2, 2), 1 / 16), rtol=1e-6)

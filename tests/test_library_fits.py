"""Independent objectives and failure contracts for general-use library fits."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from quanttoolbox.mixtures.gaussian_mixture import gaussian_mixture_fit, mixture_moments
from quanttoolbox.svm.svm import svm_regression

pytest.importorskip("sklearn")


@pytest.mark.parametrize("epsilon", [0.0, 0.15, 0.5])
def test_svr_matches_independent_epigraph_objective_and_dual_identity(epsilon):
    import cvxpy as cp

    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 2))
    y = 0.7 + x @ [1.2, -0.5] + rng.normal(scale=0.1, size=30)
    y[0] += 3
    result = svm_regression(y, x, c=0.8, epsilon=epsilon)
    beta, intercept, slack = cp.Variable(2), cp.Variable(), cp.Variable(30)
    problem = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(beta) + 0.8 * cp.sum(slack)),
        [
            slack >= 0,
            y - x @ beta - intercept <= epsilon + slack,
            x @ beta + intercept - y <= epsilon + slack,
        ],
    )
    optimum = problem.solve(solver="CLARABEL")
    assert_allclose(0.5 * result.beta @ result.beta + 0.8 * result.xi.sum(), optimum, atol=2e-6)
    assert_allclose(x.T @ result.alpha, result.beta, atol=1e-8)
    assert_allclose(result.alpha.sum(), 0, atol=1e-8)
    assert np.max(np.abs(result.alpha)) <= 0.8 + 1e-8


def test_svr_constant_response_has_zero_slope_and_finite_predictions():
    fit = svm_regression(np.full(10, 4.0), np.arange(10.0)[:, None])
    assert_allclose(fit.beta, 0, atol=1e-10)
    assert_allclose(fit.beta0, 4.0)
    assert np.isinf(fit.margin)


@pytest.mark.parametrize(
    "kwargs", [{"epsilon": -1}, {"c": 0}, {"tol": np.nan}, {"max_iter": True}, {"max_iter": 1.5}]
)
def test_svr_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        svm_regression(np.arange(4.0), np.arange(4.0)[:, None], **kwargs)


def test_svr_rejects_nonfinite_and_nonconvergence():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(60, 3)), rng.normal(size=60)
    with pytest.raises(RuntimeError, match="converge"):
        svm_regression(y, x, max_iter=1)
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        svm_regression(y, x)


@pytest.mark.parametrize("dimensions", [1, 2])
def test_mixture_responsibilities_likelihood_and_downstream_moments(dimensions):
    rng = np.random.default_rng(99)
    y = np.r_[rng.normal(-2, 0.4, (100, dimensions)), rng.normal(3, 0.6, (80, dimensions))]
    fit = gaussian_mixture_fit(np.vstack([y[:10], np.full((1, dimensions), np.nan), y[10:]]))
    p = fit.params
    terms = np.column_stack(
        [
            np.log(p.pi1) + multivariate_normal.logpdf(y, p.mu1, p.sigma1),
            np.log(p.pi2) + multivariate_normal.logpdf(y, p.mu2, p.sigma2),
        ]
    )
    log_density = logsumexp(terms, axis=1)
    assert_allclose(fit.log_l, log_density.sum(), atol=1e-8)
    assert_allclose(fit.pi1_t, np.exp(terms[:, 0] - log_density), atol=1e-10)
    assert_allclose(fit.pi1_t + fit.pi2_t, 1, atol=1e-12)
    assert p.mu1[0] <= p.mu2[0]
    mean, cov = mixture_moments(p)
    assert_allclose(mean, y.mean(axis=0), atol=1e-5)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_mixture_reproducibility_and_regularized_degenerate_data():
    y = np.r_[np.zeros(20), np.ones(20)]
    first, second = gaussian_mixture_fit(y), gaussian_mixture_fit(y)
    assert_allclose(first.params.mu1, second.params.mu1)
    assert_allclose(first.log_l, second.log_l)
    assert np.linalg.eigvalsh(first.params.sigma1).min() >= 1e-6


@pytest.mark.parametrize(
    "kwargs",
    [{"reg_covar": -1}, {"tol": 0}, {"n_init": False}, {"max_iter": 0}, {"random_state": -1}],
)
def test_mixture_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        gaussian_mixture_fit(np.arange(12.0), **kwargs)


@pytest.mark.parametrize("data", [[], [np.nan, 1.0], [1.0, np.inf], np.zeros((3, 0))])
def test_mixture_rejects_unusable_data(data):
    with pytest.raises(ValueError):
        gaussian_mixture_fit(data)


def test_mixture_iteration_exhaustion_is_explicit():
    with pytest.raises(RuntimeError, match="converge"):
        gaussian_mixture_fit(np.random.default_rng(9).normal(size=(100, 2)), max_iter=1)

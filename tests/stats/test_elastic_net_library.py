"""Elastic-net objective scaling, singular designs and deliberate endpoints."""

import builtins
import importlib.util

import numpy as np
import pytest

from quanttoolbox.stats.regression.lasso import elastic_net_fit, lasso_fit

requires_sklearn = pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="optional scikit-learn dependency"
)


@requires_sklearn
@pytest.mark.parametrize("mixing", [0.1, 0.5, 0.9])
def test_orthogonal_solution_checks_both_penalties_and_diagnostics(mixing):
    x = np.diag([2.0, 3.0, 4.0])
    y = np.array([3.0, -2.0, 0.1])
    penalty = 1.5
    result = elastic_net_fit(y, x, penalty, mixing)
    xy = x.T @ y
    expected = (
        np.sign(xy)
        * np.maximum(np.abs(xy) - penalty * mixing, 0)
        / (np.diag(x.T @ x) + penalty * (1 - mixing))
    )
    np.testing.assert_allclose(result.beta, expected, atol=1e-12)
    np.testing.assert_allclose(result.fitted, x @ expected)
    np.testing.assert_allclose(result.residuals, y - x @ expected)
    objective = (
        0.5 * np.sum((y - x @ expected) ** 2)
        + penalty * mixing * np.abs(expected).sum()
        + 0.5 * penalty * (1 - mixing) * (expected @ expected)
    )
    assert result.objective == pytest.approx(objective)
    assert abs(result.dual_gap) < 1e-10
    assert result.n_iters > 0


@requires_sklearn
def test_redundant_and_zero_columns_satisfy_kkt(rng):
    x = rng.normal(size=(60, 7))
    x[:, 5] = x[:, 0]
    x[:, 6] = 0
    y = 2 * x[:, 0] - x[:, 1] + rng.normal(size=60) * 0.05
    before_x, before_y = x.copy(), y.copy()
    penalty, mixing = 2.0, 0.4
    result = elastic_net_fit(y, x, penalty, mixing, tol=1e-11)
    subgradient = x.T @ result.residuals - penalty * (1 - mixing) * result.beta
    active = np.abs(result.beta) > 1e-8
    np.testing.assert_allclose(
        subgradient[active], penalty * mixing * np.sign(result.beta[active]), atol=2e-8
    )
    assert np.max(np.abs(subgradient[~active])) <= penalty * mixing + 2e-8
    assert result.beta[0] == pytest.approx(result.beta[5], abs=2e-8)
    assert result.beta[6] == 0
    np.testing.assert_array_equal(x, before_x)
    np.testing.assert_array_equal(y, before_y)


@pytest.mark.parametrize("penalty,mixing", [(0, 0.0), (0, 0.6), (0, 1.0), (2, 0.0)])
def test_direct_endpoints_require_no_optional_library(monkeypatch, penalty, mixing):
    original_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith("sklearn"):
            raise ImportError("test dependency unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    x = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    y = np.array([2.0, 4.0])
    result = elastic_net_fit(y, x, penalty, mixing)
    np.testing.assert_allclose(result.beta, [10 / (10 + penalty)] * 2 + [0])
    assert result.n_iters == 0 and result.dual_gap == 0
    with pytest.raises(ImportError, match=r"install quanttoolbox\[sklearn\]"):
        elastic_net_fit(y, x, 1, 0.5)


@requires_sklearn
def test_lasso_endpoint_matches_existing_general_fit(rng):
    x = rng.normal(size=(40, 6))
    y = rng.normal(size=40)
    expected = lasso_fit(y, x, 2)
    result = elastic_net_fit(y, x, 2, 1)
    np.testing.assert_array_equal(result.beta, expected.beta)
    assert result.objective == expected.objective
    assert result.dual_gap == expected.dual_gap
    assert result.n_iters == expected.n_iters


@requires_sklearn
def test_library_fit_handles_more_predictors_than_observations(rng):
    x = rng.normal(size=(12, 30))
    y = rng.normal(size=12)
    result = elastic_net_fit(y, x, 1, 0.3, tol=1e-10)
    gradient = x.T @ (result.fitted - y) + 0.7 * result.beta
    active = np.abs(result.beta) > 1e-7
    np.testing.assert_allclose(gradient[active], -0.3 * np.sign(result.beta[active]), atol=1e-8)
    assert np.max(np.abs(gradient[~active])) <= 0.3 + 1e-8


@requires_sklearn
def test_iteration_exhaustion_is_an_error(rng):
    x = rng.normal(size=(25, 50))
    y = rng.normal(size=25)
    with pytest.raises(RuntimeError, match="did not converge"):
        elastic_net_fit(y, x, 0.01, 0.5, max_iter=1, tol=1e-14)


@requires_sklearn
def test_nonfinite_library_fit_is_an_error(monkeypatch):
    from sklearn.linear_model import ElasticNet

    def nonfinite_fit(model, x, y):
        model.coef_ = np.full(x.shape[1], np.nan)
        model.n_iter_ = 1
        model.dual_gap_ = 0
        return model

    monkeypatch.setattr(ElasticNet, "fit", nonfinite_fit)
    with pytest.raises(RuntimeError, match="nonfinite"):
        elastic_net_fit(np.ones(3), np.eye(3), 1, 0.5)


@pytest.mark.parametrize("mixing", [-0.1, 1.1, np.nan, np.inf, [0.5]])
def test_invalid_mixing_fraction_rejected(mixing):
    with pytest.raises(ValueError, match="alpha"):
        elastic_net_fit(np.ones(3), np.eye(3), 1, mixing)


@pytest.mark.parametrize("penalty", [-1, np.inf, np.nan, [1]])
def test_invalid_penalty_rejected(penalty):
    with pytest.raises(ValueError, match="lambda_"):
        elastic_net_fit(np.ones(3), np.eye(3), penalty, 0.5)


@pytest.mark.parametrize("kwargs", [{"tol": 0}, {"max_iter": 0}, {"max_iter": True}])
def test_invalid_controls_rejected_even_for_direct_endpoint(kwargs):
    with pytest.raises(ValueError):
        elastic_net_fit(np.ones(3), np.eye(3), 0, 0, **kwargs)


def test_nonfinite_data_rejected():
    with pytest.raises(ValueError, match="finite"):
        elastic_net_fit(np.array([1.0, np.nan]), np.eye(2), 1, 0.5)

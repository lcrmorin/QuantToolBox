"""Objective, failure and compatibility checks for the library lasso adapter."""

import builtins
import importlib.util

import numpy as np
import pytest

from quanttoolbox.stats.regression.lasso import lasso_fit, lasso_regularization_path

requires_sklearn = pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="optional scikit-learn dependency"
)


@requires_sklearn
def test_orthogonal_solution_checks_penalty_scaling_and_diagnostics():
    x = np.diag([2.0, 3.0, 4.0])
    y = np.array([3.0, -2.0, 0.1])
    penalty = 1.5
    result = lasso_fit(y, x, penalty)
    xy = x.T @ y
    expected = np.sign(xy) * np.maximum(np.abs(xy) - penalty, 0) / np.diag(x.T @ x)
    np.testing.assert_allclose(result.beta, expected, atol=1e-12)
    np.testing.assert_allclose(result.fitted, x @ expected)
    np.testing.assert_allclose(result.residuals, y - x @ expected)
    expected_objective = 0.5 * np.sum((y - x @ expected) ** 2) + penalty * np.abs(expected).sum()
    assert result.objective == pytest.approx(expected_objective)
    assert abs(result.dual_gap) < 1e-10
    assert result.n_iters > 0


@requires_sklearn
def test_lasso_rank_deficient_and_zero_columns_satisfy_kkt(rng):
    x = rng.normal(size=(80, 5))
    x[:, 3] = x[:, 0]
    x[:, 4] = 0
    y = 2 * x[:, 0] - x[:, 1] + rng.normal(size=80) * 0.05
    original_x, original_y = x.copy(), y.copy()
    result = lasso_fit(y, x, 0.8, tol=1e-10)
    correlations = x.T @ result.residuals
    active = np.abs(result.beta) > 1e-8
    np.testing.assert_allclose(correlations[active], 0.8 * np.sign(result.beta[active]), atol=1e-6)
    assert np.max(np.abs(correlations[~active])) <= 0.8 + 1e-6
    assert result.beta[4] == 0
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)


def test_zero_penalty_is_minimum_norm_and_requires_no_optional_library(monkeypatch):
    original_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith("sklearn"):
            raise ImportError("test dependency unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    x = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    result = lasso_fit(np.array([2.0, 4.0]), x, 0)
    np.testing.assert_allclose(result.beta, [1, 1, 0])
    assert result.n_iters == 0
    assert result.dual_gap == 0
    with pytest.raises(ImportError, match=r"install quanttoolbox\[sklearn\]"):
        lasso_fit(np.array([2.0, 4.0]), x, 1)


@requires_sklearn
def test_path_preserves_unsorted_duplicate_grid_and_zero_boundary():
    x = np.diag([2.0, 3.0, 4.0])
    y = np.array([3.0, -2.0, 0.1])
    grid = np.array([2.0, 0.0, 20.0, 0.5, 2.0])
    result = lasso_regularization_path(y, x, grid, backend="sklearn")
    expected = (
        np.sign(x.T @ y)[None, :]
        * np.maximum(np.abs(x.T @ y)[None, :] - grid[:, None], 0)
        / np.diag(x.T @ x)[None, :]
    )
    np.testing.assert_array_equal(result.lambda_grid, grid)
    np.testing.assert_allclose(result.beta, expected, atol=1e-12)
    np.testing.assert_allclose(result.l1_norm, np.abs(expected).sum(axis=1))
    np.testing.assert_array_equal(result.df, (np.abs(expected) >= 1e-6).sum(axis=1))
    assert np.isinf(result.complexity[2])


@requires_sklearn
def test_iteration_exhaustion_is_an_error_for_fit_and_path(rng):
    x = rng.normal(size=(25, 50))
    y = rng.normal(size=25)
    with pytest.raises(RuntimeError, match="did not converge"):
        lasso_fit(y, x, 0.01, max_iter=1, tol=1e-14)
    with pytest.raises(RuntimeError, match="did not converge"):
        lasso_regularization_path(y, x, [0.01], n_iters=1, backend="sklearn", tol=1e-14)


@pytest.mark.parametrize("penalty", [-1, np.inf, np.nan, [1]])
def test_invalid_penalty_rejected(penalty):
    with pytest.raises(ValueError, match="lambda_"):
        lasso_fit(np.ones(3), np.eye(3), penalty)


@pytest.mark.parametrize(
    "kwargs", [{"tol": 0}, {"tol": np.nan}, {"max_iter": 0}, {"max_iter": 1.5}, {"max_iter": True}]
)
def test_invalid_solver_controls_rejected(kwargs):
    with pytest.raises(ValueError):
        lasso_fit(np.ones(3), np.eye(3), 0, **kwargs)


@pytest.mark.parametrize(
    "y,x",
    [
        (np.ones(2), np.eye(3)),
        (np.ones((3, 2)), np.eye(3)),
        (np.ones(3), np.ones(3)),
        (np.ones(3), np.empty((3, 0))),
        (np.array([np.nan, 1, 2]), np.eye(3)),
        (np.ones(3), np.full((3, 2), np.inf)),
    ],
)
def test_invalid_data_rejected(y, x):
    with pytest.raises(ValueError):
        lasso_fit(y, x, 0)


def test_path_rejects_unknown_backend_and_invalid_grid():
    with pytest.raises(ValueError, match="backend"):
        lasso_regularization_path(np.ones(3), np.eye(3), [1], backend="automatic")
    for grid in [[-1], [np.nan], [[1, 2]]]:
        with pytest.raises(ValueError, match="lambda_grid"):
            lasso_regularization_path(np.ones(3), np.eye(3), grid)


@requires_sklearn
def test_reused_path_agrees_with_independent_fits_on_correlated_design(rng):
    x = rng.normal(size=(80, 8))
    x[:, 1:4] += x[:, :1]
    y = x @ np.array([2.0, -1.0, 0.5, 0, 0, 0, 0, 0]) + rng.normal(size=80) * 0.1
    grid = np.array([0.3, 10.0, 1.0, 0.0, 10.0, 0.1])
    before_x, before_y = x.copy(), y.copy()
    path = lasso_regularization_path(y, x, grid, backend="sklearn", tol=1e-11)
    for penalty, beta in zip(grid, path.beta, strict=True):
        independent = lasso_fit(y, x, penalty, tol=1e-11)
        np.testing.assert_allclose(x @ beta, independent.fitted, atol=1e-8)
        objective = 0.5 * np.sum((y - x @ beta) ** 2) + penalty * np.abs(beta).sum()
        assert objective == pytest.approx(independent.objective, abs=1e-10)
    np.testing.assert_array_equal(path.beta[1], path.beta[4])
    np.testing.assert_array_equal(x, before_x)
    np.testing.assert_array_equal(y, before_y)


@requires_sklearn
def test_reused_path_on_redundant_design_checks_objective_not_unique_coefficients(rng):
    x = rng.normal(size=(30, 40))
    x[:, -1] = x[:, 0]
    x[:, -2] = 0
    y = 2 * x[:, 0] + rng.normal(size=30) * 0.1
    grid = np.array([0.5, 1.0, 20.0, 0.5, 0.0])
    path = lasso_regularization_path(y, x, grid, backend="sklearn", tol=1e-10, n_iters=10000)
    for penalty, beta in zip(grid, path.beta, strict=True):
        if penalty == 0:
            np.testing.assert_allclose(beta, np.linalg.lstsq(x, y, rcond=None)[0])
            continue
        correlations = x.T @ (y - x @ beta)
        active = np.abs(beta) > 1e-8
        np.testing.assert_allclose(correlations[active], penalty * np.sign(beta[active]), atol=2e-7)
        assert np.max(np.abs(correlations[~active])) <= penalty + 2e-7
    np.testing.assert_array_equal(path.beta[0], path.beta[3])


def test_zero_only_and_empty_paths_require_no_optional_library(monkeypatch):
    original_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith("sklearn"):
            raise ImportError("test dependency unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    x = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    y = np.array([2.0, 4.0])
    path = lasso_regularization_path(y, x, [0, 0], backend="sklearn")
    np.testing.assert_allclose(path.beta, [[1, 1, 0], [1, 1, 0]])
    empty = lasso_regularization_path(y, x, [], backend="sklearn")
    assert empty.beta.shape == (0, 3)
    assert empty.df.shape == empty.complexity.shape == (0,)
    with pytest.raises(ImportError, match=r"install quanttoolbox\[sklearn\]"):
        lasso_regularization_path(y, x, [0, 1], backend="sklearn")


@requires_sklearn
def test_nonfinite_path_is_not_returned(monkeypatch):
    from sklearn import linear_model

    def nonfinite_path(x, y, **kwargs):
        alphas = kwargs["alphas"]
        return alphas, np.full((x.shape[1], len(alphas)), np.nan), np.zeros(len(alphas))

    monkeypatch.setattr(linear_model, "lasso_path", nonfinite_path)
    with pytest.raises(RuntimeError, match="nonfinite"):
        lasso_regularization_path(np.ones(3), np.eye(3), [1, 2], backend="sklearn")


@pytest.mark.parametrize("kwargs", [{"n_iters": 0}, {"n_iters": True}, {"tol": 0}])
def test_library_path_validates_convergence_controls(kwargs):
    with pytest.raises(ValueError):
        lasso_regularization_path(np.ones(3), np.eye(3), [0], backend="sklearn", **kwargs)

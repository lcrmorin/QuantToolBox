"""Independent QP and KKT checks for the ordinary linear classifier adapter."""

import builtins
import importlib.util

import numpy as np
import pytest

from quanttoolbox.svm.svm import svm_classification, svm_classification_primal

requires_sklearn = pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="optional scikit-learn dependency"
)


@requires_sklearn
def test_classifier_matches_independent_primal_objective_and_kkt(rng):
    x = rng.normal(size=(60, 3))
    y = np.where(x[:, 0] - 0.6 * x[:, 1] + 0.5 * rng.normal(size=60) > 0.2, 1.0, -1.0)
    c = 0.8
    result = svm_classification(y, x, c, tol=1e-10)
    primal = svm_classification_primal(y, x, c)
    objective = 0.5 * result.beta @ result.beta + c * result.xi.sum()
    reference = 0.5 * primal.beta @ primal.beta + c * primal.xi.sum()
    assert objective == pytest.approx(reference, abs=1e-6)
    np.testing.assert_allclose(result.beta, primal.beta, atol=1e-5)
    assert result.beta0 == pytest.approx(primal.beta0, abs=1e-5)
    np.testing.assert_allclose(result.beta, x.T @ (result.alpha * y), atol=1e-10)
    assert abs(result.alpha @ y) < 1e-10
    assert np.all(result.alpha >= 0) and np.all(result.alpha <= c + 1e-10)
    signed = y * (result.beta0 + x @ result.beta)
    np.testing.assert_allclose(result.alpha * (signed - 1 + result.xi), 0, atol=1e-6)
    np.testing.assert_allclose((c - result.alpha) * result.xi, 0, atol=1e-6)
    np.testing.assert_array_equal(np.sort(result.support_vectors), np.flatnonzero(result.alpha))
    assert result.margin == pytest.approx(1 / (result.beta @ result.beta))


@requires_sklearn
def test_all_support_vectors_at_bound_and_zero_normal_are_finite():
    x = np.zeros((4, 2))
    y = np.array([1.0, -1.0, 1.0, -1.0])
    result = svm_classification(y, x, c=0.1)
    np.testing.assert_allclose(result.beta, 0)
    np.testing.assert_allclose(result.alpha, 0.1)
    np.testing.assert_array_equal(np.sort(result.support_vectors), np.arange(4))
    assert np.isfinite(result.beta0)
    assert np.all(np.isfinite(result.xi))
    assert np.isinf(result.margin)


@requires_sklearn
def test_classifier_iteration_exhaustion_is_an_error(rng):
    x = rng.normal(size=(80, 4))
    y = np.where(x[:, 0] + rng.normal(size=80) > 0, 1.0, -1.0)
    with pytest.raises(RuntimeError, match="did not converge"):
        svm_classification(y, x, max_iter=1, tol=1e-12)


def test_optional_dependency_error_is_actionable(monkeypatch):
    original_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith("sklearn"):
            raise ImportError("test dependency unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(ImportError, match=r"install quanttoolbox\[sklearn\]"):
        svm_classification(np.array([-1, 1]), np.eye(2))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"c": 0},
        {"c": -1},
        {"c": np.inf},
        {"c": np.nan},
        {"c": [1]},
        {"tol": 0},
        {"tol": np.nan},
        {"max_iter": 0},
        {"max_iter": 1.5},
        {"max_iter": True},
    ],
)
def test_invalid_solver_controls_rejected(kwargs):
    with pytest.raises(ValueError):
        svm_classification(np.array([-1, 1]), np.eye(2), **kwargs)


@pytest.mark.parametrize(
    "y,x",
    [
        (np.array([0, 1]), np.eye(2)),
        (np.array([1, 1]), np.eye(2)),
        (np.array([-1, 0, 1]), np.eye(3)),
        (np.array([-1, 1]), np.eye(3)),
        (np.array([[-1, 1], [1, -1]]), np.eye(2)),
        (np.array([-1, 1]), np.ones(2)),
        (np.array([-1, 1]), np.empty((2, 0))),
        (np.array([np.nan, 1]), np.eye(2)),
        (np.array([-1, 1]), np.full((2, 1), np.inf)),
    ],
)
def test_invalid_data_rejected(y, x):
    with pytest.raises(ValueError):
        svm_classification(y, x)

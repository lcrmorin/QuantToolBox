"""Tests for quanttoolbox.svm.svm."""

import numpy as np
import pytest

from quanttoolbox.svm.svm import (
    svm_classification_dual,
    svm_classification_primal,
    svm_regression_dual,
    svm_regression_primal,
)


@pytest.fixture
def separable_classification_data(rng):
    x = np.vstack([rng.standard_normal((30, 2)) + 2, rng.standard_normal((30, 2)) - 2])
    y = np.concatenate([np.ones(30), -np.ones(30)])
    return x, y


def test_svm_classification_primal_matches_dual(separable_classification_data):
    x, y = separable_classification_data
    dual = svm_classification_dual(y, x, c=1.0, loss="hinge")
    primal = svm_classification_primal(y, x, c=1.0, loss="hinge")
    assert np.allclose(dual.beta, primal.beta, atol=1e-3)
    assert np.isclose(dual.beta0, primal.beta0, atol=1e-3)


def test_svm_classification_hard_margin_primal_matches_dual(separable_classification_data):
    x, y = separable_classification_data
    dual = svm_classification_dual(y, x, c=None)
    primal = svm_classification_primal(y, x, c=None)
    assert np.allclose(dual.beta, primal.beta, atol=1e-3)


def test_svm_classification_squared_hinge_runs(separable_classification_data):
    x, y = separable_classification_data
    result = svm_classification_dual(y, x, c=1.0, loss="squared_hinge")
    assert result.beta.shape == (2,)
    # correctly classifies well-separated data
    preds = np.sign(result.beta0 + x @ result.beta)
    assert np.mean(preds == y) > 0.95


def test_svm_regression_ls_svm_dual_matches_primal(rng):
    n = 100
    x = rng.standard_normal((n, 2))
    true_beta = np.array([1.5, -0.8])
    y = x @ true_beta + rng.standard_normal(n) * 0.05

    dual = svm_regression_dual(y, x, c=10.0, epsilon=None)
    primal = svm_regression_primal(y, x, c=10.0, epsilon=None)
    assert np.allclose(dual.beta, primal.beta, atol=1e-3)
    assert np.isclose(dual.beta0, primal.beta0, atol=1e-3)


def test_svm_regression_ls_svm_recovers_true_coefficients(rng):
    n = 200
    x = rng.standard_normal((n, 2))
    true_beta = np.array([1.5, -0.8])
    y = x @ true_beta + rng.standard_normal(n) * 0.05

    result = svm_regression_dual(y, x, c=100.0, epsilon=None)
    assert np.allclose(result.beta, true_beta, atol=0.1)


def test_svm_regression_epsilon_svm_recovers_true_coefficients(rng):
    n = 300
    x = rng.standard_normal((n, 2))
    true_beta = np.array([1.5, -0.8])
    y = x @ true_beta + rng.standard_normal(n) * 0.05

    result = svm_regression_dual(y, x, c=10.0, epsilon=0.05)
    assert np.allclose(result.beta, true_beta, atol=0.15)


def test_svm_regression_epsilon_svm_primal_matches_dual(rng):
    n = 100
    x = rng.standard_normal((n, 2))
    y = x @ np.array([1.5, -0.8]) + rng.standard_normal(n) * 0.05

    dual = svm_regression_dual(y, x, c=10.0, epsilon=0.05)
    primal = svm_regression_primal(y, x, c=10.0, epsilon=0.05)
    assert np.allclose(dual.beta, primal.beta, atol=0.1)
    assert np.isclose(dual.beta0, primal.beta0, atol=0.1)


def test_svm_regression_epsilon_zero_dual_runs(rng):
    n = 100
    x = rng.standard_normal((n, 2))
    y = x @ np.array([1.0, -1.0]) + rng.standard_normal(n) * 0.1
    result = svm_regression_dual(y, x, c=10.0, epsilon=0.0)
    assert result.beta.shape == (2,)


@pytest.mark.parametrize("shift", [0.0, 4.0])
def test_hinge_dual_without_free_support_uses_kkt_interval(shift):
    y = np.array([-1.0, 1.0])
    x = y[:, None] + shift
    result = svm_classification_dual(y, x, c=0.1)
    assert result.support_vectors.size == 0
    np.testing.assert_allclose(result.alpha, 0.1)
    np.testing.assert_allclose(result.beta, [0.2])
    np.testing.assert_allclose(result.beta0, -0.2 * shift, atol=1e-10)
    np.testing.assert_allclose(result.xi, [0.8, 0.8])
    primal_objective = 0.5 * (result.beta @ result.beta) + 0.1 * result.xi.sum()
    dual_objective = result.alpha.sum() - 0.5 * (result.beta @ result.beta)
    assert primal_objective == pytest.approx(dual_objective)


def test_hinge_intercept_bounds_include_non_support_points():
    x = np.array([[-6.0], [-1.0], [1.0], [8.0]])
    result = svm_classification_dual([-1, -1, 1, 1], x, c=0.1)
    # The far observations tighten the interval from [-0.8, 0.8] to [-0.6, 0.2].
    np.testing.assert_allclose(result.alpha, [0.0, 0.1, 0.1, 0.0])
    assert result.beta0 == pytest.approx(-0.2)
    np.testing.assert_allclose(result.xi, [0.0, 0.6, 1.0, 0.0], atol=1e-10)


def test_identical_opposite_examples_have_infinite_margin_convention():
    result = svm_classification_dual([-1, 1], [[0.0], [0.0]], c=1.0)
    assert result.beta0 == pytest.approx(0.0)
    assert result.margin == np.inf
    np.testing.assert_allclose(result.xi, [1.0, 1.0])


def test_squared_hinge_dual_intercept_matches_primal_with_unequal_slacks():
    x = np.array([[-1.0], [-0.5], [1.0]])
    y = np.array([-1, -1, 1])
    dual = svm_classification_dual(y, x, c=0.1, loss="squared_hinge")
    primal = svm_classification_primal(y, x, c=0.1, loss="squared_hinge")
    assert dual.beta0 == pytest.approx(primal.beta0)
    np.testing.assert_allclose(dual.xi, primal.xi, atol=1e-8)

"""Independent ridge objectives, rank boundaries and budget-grid contracts."""

import importlib.util

import numpy as np
import pytest

from quanttoolbox.stats.regression.ridge import ridge, ridge_tau_targeted


@pytest.mark.parametrize("wide", [False, True])
def test_zero_penalty_uses_minimum_norm_with_redundant_predictors(wide):
    x = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]])
    if wide:
        x = x[:2]
    y = 2 * x[:, 0]
    beta, df, complexity = ridge(y, x, 0)
    np.testing.assert_allclose(beta, [1, 1, 0], atol=1e-14)
    np.testing.assert_allclose(x @ beta, y, atol=1e-14)
    assert df == 1
    assert complexity == 1


@pytest.mark.parametrize("penalty", [1e-8, 0.1, 100.0])
def test_positive_penalty_matches_augmented_least_squares(rng, penalty):
    x = rng.normal(size=(8, 12))
    x[:, 10] = x[:, 0]
    x[:, 11] = 0
    y = rng.normal(size=len(x))
    original_x, original_y = x.copy(), y.copy()
    beta, df, complexity = ridge(y, x, penalty)
    augmented_x = np.vstack([x, np.sqrt(penalty) * np.eye(x.shape[1])])
    augmented_y = np.r_[y, np.zeros(x.shape[1])]
    expected = np.linalg.lstsq(augmented_x, augmented_y, rcond=None)[0]
    np.testing.assert_allclose(beta, expected, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(x.T @ (x @ beta - y) + penalty * beta, 0, atol=2e-13)
    assert 0 < df < np.linalg.matrix_rank(x)
    assert complexity == pytest.approx(1 / df)
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)


def test_ridge_effective_df_matches_independent_hat_matrix(rng):
    x = rng.normal(size=(40, 4))
    y = rng.normal(size=40)
    penalties = np.array([10.0, 0.0, 0.25, 10.0])
    beta, df, complexity = ridge(y[:, None], x, penalties)
    for i, penalty in enumerate(penalties):
        hat = x @ np.linalg.solve(x.T @ x + penalty * np.eye(4), x.T)
        np.testing.assert_allclose(x @ beta[i], hat @ y, atol=2e-14)
        assert df[i] == pytest.approx(np.trace(hat))
    np.testing.assert_array_equal(beta[0], beta[3])
    np.testing.assert_allclose(complexity, 1 / df)


def test_large_design_scale_does_not_square_into_overflow():
    x = np.diag([1e160, 2e160])
    y = np.array([1.0, -4.0])
    with np.errstate(over="raise", invalid="raise"):
        beta, df, _ = ridge(y, x, [0.0, 1e308])
    np.testing.assert_allclose(x @ beta.T, y[:, None] * np.ones((1, 2)), rtol=1e-11)
    assert np.all(np.isfinite(beta))
    np.testing.assert_allclose(df, 2)


def test_zero_design_and_empty_penalty_grid_have_defined_shapes():
    x, y = np.zeros((3, 5)), np.ones(3)
    with np.errstate(divide="raise", invalid="raise"):
        beta, df, complexity = ridge(y, x, [0.0, 2.0])
    np.testing.assert_array_equal(beta, np.zeros((2, 5)))
    np.testing.assert_array_equal(df, [0, 0])
    assert np.all(np.isposinf(complexity))
    beta, df, complexity = ridge(y, x, [])
    assert beta.shape == (0, 5)
    assert df.shape == complexity.shape == (0,)


def test_rank_cutoff_matches_default_lstsq_convention():
    x = np.diag([1.0, 1e-18])
    y = np.array([2.0, 3.0])
    beta, df, _ = ridge(y, x, 0)
    np.testing.assert_allclose(beta, np.linalg.lstsq(x, y, rcond=None)[0])
    assert df == 1


@pytest.mark.parametrize("relative", [False, True])
def test_budget_grid_preserves_targets_and_closest_supplied_penalty(relative):
    x = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    y = np.array([2.0, 4.0])
    penalties = np.array([8.0, 0.0, 2.0, 8.0])
    targets = np.array([0.0, 50.0, 0.7])
    # Equal duplicated columns have beta_1=beta_2=10/(10+lambda).
    expected_path = np.c_[10 / (10 + penalties), 10 / (10 + penalties), np.zeros(4)]
    expected_norms = np.sum(expected_path**2, axis=1) / (2 if relative else 1)
    indices = [np.argmin(np.abs(expected_norms - t)) for t in targets]
    beta, chosen, df, complexity = ridge_tau_targeted(
        y, x, targets, lambda_search=penalties, relative=relative
    )
    np.testing.assert_allclose(beta, expected_path[indices])
    np.testing.assert_array_equal(chosen, penalties[indices])
    np.testing.assert_allclose(df, 10 / (10 + chosen))
    np.testing.assert_allclose(complexity, 1 / df)


def test_relative_budget_requires_nonzero_reference_norm():
    with pytest.raises(ValueError, match="least-squares norm is zero"):
        ridge_tau_targeted(np.zeros(4), np.eye(4), 0.5, relative=True)
    beta, chosen, df, complexity = ridge_tau_targeted(
        np.ones(3), np.zeros((3, 2)), 0, lambda_search=[3.0, 0.0]
    )
    np.testing.assert_array_equal(beta, [0, 0])
    assert chosen == 3.0  # equal norms select the first supplied grid point
    assert df == 0 and np.isposinf(complexity)


@pytest.mark.skipif(importlib.util.find_spec("sklearn") is None, reason="optional sklearn")
def test_ordinary_ridge_matches_sklearn_svd(rng):
    from sklearn.linear_model import Ridge

    x = rng.normal(size=(60, 6))
    x[:, -1] = x[:, 0]
    y = rng.normal(size=len(x))
    for penalty in [0.25, 2.0, 100.0]:
        expected = Ridge(alpha=penalty, fit_intercept=False, solver="svd").fit(x, y).coef_
        np.testing.assert_allclose(ridge(y, x, penalty)[0], expected, atol=1e-13)


@pytest.mark.parametrize("penalty", [-1, [1, np.inf], [np.nan], [[1, 2]]])
def test_invalid_penalty_grid_rejected(penalty):
    with pytest.raises(ValueError, match="lambda_"):
        ridge(np.ones(3), np.eye(3), penalty)


@pytest.mark.parametrize("kwargs", [{"tau": -1}, {"tau": np.inf}, {"tau": 1, "lambda_search": []}])
def test_invalid_budget_grid_rejected(kwargs):
    with pytest.raises(ValueError):
        ridge_tau_targeted(np.ones(3), np.eye(3), **kwargs)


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
        ridge(y, x, 1)

"""Independent and one-shot comparisons for fixed-structure portfolio sweeps."""

import numpy as np
import pytest

from quanttoolbox.portfolio.mean_variance import (
    mvo_frontier,
    mvo_portfolio,
    mvo_target_portfolio,
)
from quanttoolbox.portfolio.tracking_error import (
    te_frontier,
    te_portfolio,
    te_target_portfolio,
)


@pytest.fixture
def data():
    mu = np.array([0.03, 0.06, 0.09, 0.02])
    cov = np.diag([0.04, 0.06, 0.09, 0.03]) + 0.01 * np.ones((4, 4))
    benchmark = np.array([0.4, 0.3, 0.2, 0.1])
    return mu, cov, benchmark


def _frontier(kind, mu, cov, benchmark, gammas, **kwargs):
    if kind == "mvo":
        return mvo_frontier(mu, cov, gammas, **kwargs)
    return te_frontier(benchmark, mu, cov, gammas, **kwargs)


def _one_shot(kind, mu, cov, benchmark, gamma, **kwargs):
    if kind == "mvo":
        return mvo_portfolio(mu, cov, gamma, **kwargs)
    return te_portfolio(benchmark, mu, cov, gamma, **kwargs)


@pytest.mark.parametrize("kind", ["mvo", "te"])
def test_frontier_matches_kkt_solution_in_supplied_order(kind, data):
    mu, cov, benchmark = data
    gammas = [2.0, 0.0, 0.2, 2.0, -0.5]
    results = _frontier(kind, mu, cov, benchmark, gammas)
    ones = np.ones(4)
    kkt = np.block([[cov, ones[:, None]], [ones[None, :], np.zeros((1, 1))]])
    for gamma, result in zip(gammas, results, strict=True):
        linear = gamma * mu + (cov @ benchmark if kind == "te" else 0)
        expected = np.linalg.solve(kkt, np.r_[linear, 1.0])[:4]
        np.testing.assert_allclose(result.weights, expected, atol=1e-7)
        assert result.weights.sum() == pytest.approx(1.0, abs=1e-8)
        if kind == "te":
            assert result.diagnostics.success
            assert result.diagnostics.max_constraint_violation < 1e-7
    duplicate = results[3].weights.copy()
    assert not np.shares_memory(results[0].weights, results[3].weights)
    results[0].weights[:] = 0
    np.testing.assert_array_equal(results[3].weights, duplicate)


@pytest.mark.parametrize("kind", ["mvo", "te"])
@pytest.mark.parametrize(
    "penalty", ["none", "ridge_scalar", "ridge_vector", "ridge_matrix", "lasso"]
)
def test_frontier_preserves_constraints_and_fixed_penalties(kind, penalty, data):
    mu, cov, benchmark = data
    a = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0]])
    b = np.array([[0.8], [0.35]])  # one-shot API flattens right-hand sides
    c = np.array([1.0, 2.0, 3.0, 0.5])  # one-row vector also remains accepted
    d = np.array([[1.2]])
    kwargs = dict(a_eq=a, b_eq=b, c_ineq=c, d_ineq=d, lb=0.02, ub=0.5)
    if penalty.startswith("ridge"):
        weight = {
            "ridge_scalar": 0.02,
            "ridge_vector": np.array([0.01, 0.03, 0.02, 0.04]),
            "ridge_matrix": 0.02 * np.eye(4) + 0.001 * np.ones((4, 4)),
        }[penalty]
        kwargs["ridge_penalty"] = (weight, benchmark[:, None])
    elif penalty == "lasso":
        kwargs["lasso_penalty"] = (np.array([0.01, 0.02, 0.03, 0.01]), benchmark[:, None])
    gammas = [0.0, 0.3, 3.0, 0.3]
    results = _frontier(kind, mu, cov, benchmark, gammas, **kwargs)
    for gamma, result in zip(gammas, results, strict=True):
        reference = _one_shot(kind, mu, cov, benchmark, gamma, **kwargs)
        np.testing.assert_allclose(result.weights, reference.weights, atol=2e-6)
        np.testing.assert_allclose(a @ result.weights, b.ravel(), atol=1e-7)
        assert c @ result.weights <= d.item() + 1e-7
        assert np.min(result.weights) >= 0.02 - 1e-7
        assert np.max(result.weights) <= 0.5 + 1e-7


@pytest.mark.parametrize("kind", ["mvo", "te"])
def test_frontier_preserves_default_budget_and_one_sided_bounds(kind, data):
    mu, cov, benchmark = data
    # A standalone b_eq has always been ignored when the default budget is used.
    kwargs = dict(b_eq=np.array([0.5]), lb=np.array([-np.inf, 0, 0, 0]), ub=0.8)
    results = _frontier(kind, mu, cov, benchmark, [0.1, 1.0], **kwargs)
    for gamma, result in zip([0.1, 1.0], results, strict=True):
        reference = _one_shot(kind, mu, cov, benchmark, gamma, **kwargs)
        np.testing.assert_allclose(result.weights, reference.weights, atol=1e-7)
        assert result.weights.sum() == pytest.approx(1.0, abs=1e-7)


@pytest.mark.parametrize("kind", ["mvo", "te"])
def test_frontier_empty_and_scalar_inputs(kind, data):
    mu, cov, benchmark = data
    assert _frontier(kind, mu, cov, benchmark, []) == []
    result = _frontier(kind, mu, cov, benchmark, 0.5)
    assert len(result) == 1
    np.testing.assert_allclose(
        result[0].weights, _one_shot(kind, mu, cov, benchmark, 0.5).weights, atol=1e-7
    )


@pytest.mark.parametrize("kind", ["mvo", "te"])
def test_frontier_failure_does_not_return_partial_or_poison_later_calls(kind, data):
    mu, cov, benchmark = data
    with pytest.raises(RuntimeError, match="failed"):
        _frontier(kind, mu, cov, benchmark, [0, 1], lb=0.4, ub=0.5)
    results = _frontier(kind, mu, cov, benchmark, [0, 1], lb=0.0, ub=0.5)
    assert len(results) == 2
    for gamma, result in zip([0, 1], results, strict=True):
        reference = _one_shot(kind, mu, cov, benchmark, gamma, lb=0.0, ub=0.5)
        np.testing.assert_allclose(result.weights, reference.weights, atol=1e-7)


@pytest.mark.parametrize("kind", ["mvo", "te"])
def test_unbounded_later_frontier_point_raises(kind):
    # The first point has a finite minimum; the second has an unpenalized
    # long-short direction. It must not be mistaken for the first solution.
    mu = np.array([0.0, 1.0, -1.0])
    cov = np.diag([1.0, 0.0, 0.0])
    benchmark = np.ones(3) / 3
    with pytest.raises(RuntimeError, match="unbounded"):
        _frontier(kind, mu, cov, benchmark, [0.0, 1.0])


@pytest.mark.parametrize("kind", ["mvo", "te"])
def test_target_search_keeps_boundary_nan_and_repeated_target_semantics(kind):
    mu, cov, benchmark = np.array([0.01, 0.02]), np.eye(2), np.array([0.5, 0.5])
    target = np.sqrt(0.52) if kind == "mvo" else np.sqrt(0.02)
    kwargs = dict(problem="sigma", lb=0, ub=1, gamma_max=30)
    targets = [-1.0, target, 2.0, target]
    if kind == "mvo":
        results = mvo_target_portfolio(mu, cov, targets, **kwargs)
    else:
        results = te_target_portfolio(benchmark, mu, cov, targets, **kwargs)
    assert np.isnan(results[0].weights).all()
    for index in (1, 3):
        np.testing.assert_allclose(results[index].weights, [0.4, 0.6], atol=1e-7)
        assert results[index].gamma == pytest.approx(20.0, abs=1e-5)
    np.testing.assert_allclose(results[2].weights, [0.35, 0.65], atol=1e-7)
    assert results[2].gamma == 30


@pytest.mark.parametrize("kind", ["mvo", "te"])
def test_separate_frontier_calls_can_change_structure(kind, data):
    mu, cov, benchmark = data
    _frontier(kind, mu, cov, benchmark, [0, 1], lb=0, ub=0.5)
    changed_cov = cov * 2
    kwargs = dict(a_eq=np.array([1, 1, 1, 1]), b_eq=0.7, lb=-0.1, ub=0.4)
    result = _frontier(kind, mu, changed_cov, benchmark, [1.0], **kwargs)[0]
    reference = _one_shot(kind, mu, changed_cov, benchmark, 1.0, **kwargs)
    np.testing.assert_allclose(result.weights, reference.weights, atol=1e-7)
    assert result.weights.sum() == pytest.approx(0.7, abs=1e-7)

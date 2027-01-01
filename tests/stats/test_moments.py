"""Tests for quanttoolbox.stats.moments."""

from itertools import product

import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew

from quanttoolbox.stats.moments import (
    active_share,
    active_share_greedy,
    active_share_upper_bound,
    asynchronous_cov,
    corr_to_cov,
    corrx,
    cov_to_corr,
    herfindahl_index,
    kurtosis,
    mean_absolute_difference,
    pearson_correlation,
    rolling_correlation,
    rolling_volatility,
    skewness,
    weekly_cov,
)


def test_skewness_matches_scipy(rng):
    x = rng.standard_normal((1000, 3))
    ours = skewness(x)
    ref = scipy_skew(x, axis=0, bias=True)
    assert np.allclose(ours, ref, atol=1e-8)


def test_kurtosis_matches_scipy_raw_convention(rng):
    x = rng.standard_normal((1000, 3))
    ours = kurtosis(x)
    ref = scipy_kurtosis(x, axis=0, bias=True, fisher=False)  # raw (Pearson) kurtosis
    assert np.allclose(ours, ref, atol=1e-8)


def test_herfindahl_index_equal_weights():
    x = np.full(10, 0.1)
    h, n, n_b = herfindahl_index(x)
    assert np.isclose(h, 0.1)
    assert np.isclose(n, 10.0)
    assert n_b is None


def test_herfindahl_index_concentrated():
    x = np.array([1.0, 0.0, 0.0, 0.0])
    h, n, _ = herfindahl_index(x)
    assert np.isclose(h, 1.0)
    assert np.isclose(n, 1.0)


def test_mean_absolute_difference_uniform_pair():
    x = np.array([0.0, 10.0])
    m = mean_absolute_difference(x)
    # |0-0|+|0-10|+|10-0|+|10-10| = 20, /4 = 5
    assert np.isclose(m[0], 5.0)


def test_cov_corr_roundtrip(rng):
    a = rng.standard_normal((5, 5))
    cov = a @ a.T + 5 * np.eye(5)  # guaranteed PD
    sigma, rho = cov_to_corr(cov)
    cov_back = corr_to_cov(sigma, rho)
    assert np.allclose(cov_back, cov)
    assert np.allclose(np.diag(rho), 1.0)


def test_corrx_matches_numpy(rng):
    x = rng.standard_normal((500, 4))
    rho, sigma_matrix = corrx(x)
    assert np.allclose(rho, np.corrcoef(x, rowvar=False), atol=1e-8)
    assert np.allclose(sigma_matrix, np.cov(x, rowvar=False), atol=1e-8)


def test_pearson_correlation_matching_columns():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1000, 3))
    y = x * 2 + rng.standard_normal((1000, 3)) * 0.01  # nearly perfectly correlated
    rho = pearson_correlation(x, y)
    assert np.all(rho > 0.99)


def test_active_share_identical_portfolios():
    x = np.array([0.2, 0.3, 0.5])
    assert active_share(x, x) == 0.0


def test_active_share_fully_disjoint():
    x = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert np.isclose(active_share(x, b), 1.0)


def test_active_share_upper_bound_feasible():
    b = np.array([0.5, 0.3, 0.2])
    as_max, x_max, retcode = active_share_upper_bound(b, x_minus=0.0, x_plus=1.0)
    assert retcode == 1
    assert np.isclose(x_max.sum(), 1.0)
    assert as_max == pytest.approx(0.8)
    np.testing.assert_allclose(x_max, [0, 0, 1])


def test_greedy_active_share_can_miss_the_maximum():
    b = np.array([0.40, 0.30, 0.20, 0.10])
    caps = np.array([0.40, 0.65, 0.25, 0.70])
    candidate, portfolio, code = active_share_greedy(b, x_plus=caps)
    assert code == 1
    assert candidate == pytest.approx(0.60)
    np.testing.assert_allclose(portfolio, [0, 0.30, 0, 0.70])

    maximum, weights, code = active_share_upper_bound(b, x_plus=caps)
    assert code == 1
    assert maximum == pytest.approx(0.65)
    assert active_share(weights, b) == pytest.approx(maximum)
    assert weights.sum() == pytest.approx(1)
    assert np.all((0 <= weights) & (weights <= caps))


@pytest.mark.parametrize(
    "benchmark, lower, upper",
    [
        ([0.4, 0.3, 0.2, 0.1], [0, 0, 0, 0], [0.4, 0.65, 0.25, 0.7]),
        ([0.6, 0.3, 0.1], [0.1, 0.1, 0.2], [0.3, 0.6, 0.7]),
        ([0.5, 0.2, 0.2, 0.1], [-0.3, 0.1, -0.2, 0.1], [0.3, 0.7, 0.9, 0.1]),
        ([0.5, 0.5], [0.5, 0.5], [0.5, 0.5]),
        ([0.1, 0.3], [0.0, 0.1], [0.75, 0.9]),
        ([1.0], [0.0], [1.0]),
        ([0.5, 0.5], [0.0, 0.0], [0.5000001, 0.5000002]),
    ],
)
def test_maximum_active_share_matches_all_box_vertices(benchmark, lower, upper):
    # At a vertex all but at most one weight are at a bound. A convex
    # objective attains a maximum at one of these vertices.
    vertices = []
    for free in range(len(benchmark)):
        for corner in product(*zip(lower, upper, strict=True)):
            w = np.array(corner, dtype=float)
            w[free] += 1 - w.sum()
            if lower[free] - 1e-12 <= w[free] <= upper[free] + 1e-12:
                vertices.append(0.5 * np.abs(w - benchmark).sum())

    maximum, weights, status = active_share_upper_bound(benchmark, lower, upper)
    assert status == 1
    assert maximum == pytest.approx(max(vertices), abs=1e-10)
    assert active_share(weights, benchmark) == pytest.approx(maximum)
    assert np.all(weights >= np.asarray(lower) - 1e-12)
    assert np.all(weights <= np.asarray(upper) + 1e-12)
    assert weights.sum() == pytest.approx(1)


@pytest.mark.parametrize("solve", [active_share_greedy, active_share_upper_bound])
@pytest.mark.parametrize("lower, upper", [(0.51, 1.0), (0.0, 0.49)])
def test_active_share_infeasible_budget(solve, lower, upper):
    value, weights, status = solve([0.5, 0.5], lower, upper)
    assert status == -1
    assert np.isnan(value) and weights is None


@pytest.mark.parametrize(
    "benchmark, lower, upper",
    [
        ([], 0.0, 1.0),
        ([0.5, np.nan], 0.0, 1.0),
        ([0.5, 0.5], -np.inf, 1.0),
        ([0.5, 0.5], 0.0, [np.inf, 0.8]),
        ([0.5, 0.5], [0.1, 0.4], [0.8, 0.3]),
        ([0.5, 0.5], 0.0, [0.7, 0.7, 0.7]),
    ],
)
def test_maximum_active_share_rejects_invalid_inputs(benchmark, lower, upper):
    with pytest.raises(ValueError):
        active_share_upper_bound(benchmark, lower, upper)


@pytest.mark.parametrize(
    "result",
    [
        OptimizeResult(success=False, x=None),
        OptimizeResult(success=True, x=np.array([0, 1, 5000]), fun=-5000, mip_dual_bound=None),
        OptimizeResult(success=True, x=np.array([0, 1, 5000]), fun=-5000, mip_dual_bound=-6000),
        OptimizeResult(success=True, x=np.array([0, 1, 4000]), fun=-4000, mip_dual_bound=-4000),
    ],
)
def test_active_share_rejects_uncertified_result(monkeypatch, result):
    monkeypatch.setattr("quanttoolbox.stats.moments.milp", lambda **kwargs: result)
    maximum, weights, status = active_share_upper_bound([0.5, 0.5])
    assert status == 0
    assert np.isnan(maximum) and weights is None


def test_asynchronous_cov_diagonal_matches_plain_cov(rng):
    x = rng.standard_normal((500, 3))
    cov1, cov2 = asynchronous_cov(x)
    assert np.allclose(np.diag(cov1), np.diag(cov2), atol=1e-8)
    assert np.allclose(cov1, np.cov(x, rowvar=False), atol=1e-8)


def test_weekly_cov_without_daily_matches_plain_cov(rng):
    x = rng.standard_normal((200, 3))
    vcv, rho, sigma = weekly_cov(x)
    assert np.allclose(vcv, np.cov(x, rowvar=False), atol=1e-8)
    assert rho is None


def test_weekly_cov_with_daily_uses_daily_vol(rng):
    x_weekly = rng.standard_normal((100, 2))
    x_daily = rng.standard_normal((500, 2)) * 0.1  # much lower daily vol scale
    vcv, rho, sigma_d = weekly_cov(x_weekly, x_daily)
    assert np.allclose(np.sqrt(np.diag(vcv)), sigma_d, atol=1e-8)


def test_rolling_volatility_shape_and_nan_prefix(rng):
    x = rng.standard_normal((100, 2))
    sigma = rolling_volatility(x, n_lags=20)
    assert sigma.shape == (100, 2)
    assert np.all(np.isnan(sigma[:20]))
    assert not np.any(np.isnan(sigma[20:]))


def test_rolling_correlation_perfectly_correlated(rng):
    x = rng.standard_normal((100, 1))
    y = x * 3.0
    rho, sigma_x, sigma_y = rolling_correlation(x, y, n_lags=20)
    assert np.allclose(rho[20:], 1.0, atol=1e-6)

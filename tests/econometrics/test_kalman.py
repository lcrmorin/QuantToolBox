"""Tests for quanttoolbox.econometrics.kalman."""

import numpy as np
import pytest

from quanttoolbox.econometrics.kalman import StateSpaceModel, kalman_filter, steady_state


def test_state_space_model_valid_time_invariant():
    ssm = StateSpaceModel(
        z=np.array([[1.0]]),
        d=np.array([0.0]),
        h=np.array([[0.5]]),
        t=np.array([[0.9]]),
        c=np.array([0.0]),
        r=np.array([[1.0]]),
        q=np.array([[1.0]]),
    )
    assert not ssm.time_varying
    assert ssm.n == 1 and ssm.m == 1 and ssm.g == 1


def test_state_space_model_rejects_bad_dimensions():
    with pytest.raises(ValueError):
        StateSpaceModel(
            z=np.array([[1.0, 0.0]]),
            d=np.array([0.0]),
            h=np.array([[0.5]]),
            t=np.array([[0.9]]),
            c=np.array([0.0]),
            r=np.array([[1.0]]),
            q=np.array([[1.0]]),
        )


def test_steady_state_matches_analytical_ar1():
    phi = 0.5
    q_var = 1.0
    ssm = StateSpaceModel(
        z=np.array([[1.0]]),
        d=np.array([0.0]),
        h=np.array([[0.1]]),
        t=np.array([[phi]]),
        c=np.array([0.0]),
        r=np.array([[1.0]]),
        q=np.array([[q_var]]),
    )
    a_bar, p_bar = steady_state(ssm)
    assert np.isclose(a_bar[0], 0.0)
    assert np.isclose(p_bar[0, 0], q_var / (1 - phi**2), atol=1e-8)


def test_steady_state_rejects_unstable_model():
    ssm = StateSpaceModel(
        z=np.array([[1.0]]),
        d=np.array([0.0]),
        h=np.array([[0.1]]),
        t=np.array([[1.0]]),
        c=np.array([0.0]),
        r=np.array([[1.0]]),
        q=np.array([[1.0]]),
    )
    with pytest.raises(ValueError):
        steady_state(ssm)


def test_kalman_filter_tracks_local_level_state(rng):
    n = 500
    sigma_eps, sigma_eta = 0.5, 0.1
    true_a = np.zeros(n)
    for t in range(1, n):
        true_a[t] = true_a[t - 1] + rng.standard_normal() * sigma_eta
    y = true_a + rng.standard_normal(n) * sigma_eps

    ssm = StateSpaceModel(
        z=np.array([[1.0]]),
        d=np.array([0.0]),
        h=np.array([[sigma_eps**2]]),
        t=np.array([[1.0]]),
        c=np.array([0.0]),
        r=np.array([[1.0]]),
        q=np.array([[sigma_eta**2]]),
    )
    result = kalman_filter(ssm, y[:, None], a0=np.array([0.0]), p0=np.array([[1e6]]))
    correlation = np.corrcoef(result.a_filt[:, 0], true_a)[0, 1]
    assert correlation > 0.85


def test_kalman_filter_shapes(rng):
    n = 100
    ssm = StateSpaceModel(
        z=np.array([[1.0]]),
        d=np.array([0.0]),
        h=np.array([[0.5]]),
        t=np.array([[0.9]]),
        c=np.array([0.0]),
        r=np.array([[1.0]]),
        q=np.array([[1.0]]),
    )
    y = rng.standard_normal((n, 1))
    result = kalman_filter(ssm, y, a0=np.array([0.0]), p0=np.array([[1.0]]))
    assert result.a_filt.shape == (n, 1)
    assert result.p_filt.shape == (1, 1, n)
    assert result.log_l.shape == (n,)


def test_kalman_filter_time_varying_matches_time_invariant(rng):
    n = 50
    sigma_eps, sigma_eta = 0.5, 0.1
    y = rng.standard_normal(n)

    ssm_const = StateSpaceModel(
        z=np.array([[1.0]]),
        d=np.array([0.0]),
        h=np.array([[sigma_eps**2]]),
        t=np.array([[1.0]]),
        c=np.array([0.0]),
        r=np.array([[1.0]]),
        q=np.array([[sigma_eta**2]]),
    )
    ssm_tv = StateSpaceModel(
        z=np.tile(np.array([[1.0]])[:, :, None], (1, 1, n)),
        d=np.tile(np.array([0.0])[:, None], (1, n)),
        h=np.tile(np.array([[sigma_eps**2]])[:, :, None], (1, 1, n)),
        t=np.tile(np.array([[1.0]])[:, :, None], (1, 1, n)),
        c=np.tile(np.array([0.0])[:, None], (1, n)),
        r=np.tile(np.array([[1.0]])[:, :, None], (1, 1, n)),
        q=np.tile(np.array([[sigma_eta**2]])[:, :, None], (1, 1, n)),
    )
    r_const = kalman_filter(ssm_const, y[:, None], a0=np.array([0.0]), p0=np.array([[1.0]]))
    r_tv = kalman_filter(ssm_tv, y[:, None], a0=np.array([0.0]), p0=np.array([[1.0]]))
    assert np.allclose(r_const.a_filt, r_tv.a_filt)
    assert np.allclose(r_const.log_l, r_tv.log_l)


def _scalar_model(phi=1.0, q=0.0, h=0.0):
    return StateSpaceModel(
        z=np.ones((1, 1)),
        d=np.zeros(1),
        h=np.array([[h]]),
        t=np.array([[phi]]),
        c=np.zeros(1),
        r=np.ones((1, 1)),
        q=np.array([[q]]),
    )


def test_deterministic_kalman_has_unit_mass_at_prediction():
    result = kalman_filter(_scalar_model(), np.zeros((2, 1)), np.zeros(1), np.zeros((1, 1)))
    np.testing.assert_array_equal(result.log_l, [0.0, 0.0])
    np.testing.assert_array_equal(result.p_filt, np.zeros((1, 1, 2)))


def test_deterministic_kalman_rejects_impossible_observation():
    with pytest.raises(ValueError, match="support"):
        kalman_filter(_scalar_model(), np.array([[100.0]]), np.zeros(1), np.zeros((1, 1)))


def test_singular_kalman_likelihood_matches_degenerate_normal():
    from scipy.stats import multivariate_normal

    model = StateSpaceModel(
        z=np.ones((2, 1)),
        d=np.zeros(2),
        h=np.zeros((2, 2)),
        t=np.ones((1, 1)),
        c=np.zeros(1),
        r=np.ones((1, 1)),
        q=np.ones((1, 1)),
    )
    observed = np.array([[2.0, 2.0]])
    result = kalman_filter(model, observed, np.zeros(1), np.zeros((1, 1)))
    expected = multivariate_normal.logpdf(
        observed[0], mean=np.zeros(2), cov=np.ones((2, 2)), allow_singular=True
    )
    np.testing.assert_allclose(result.log_l, [expected], atol=1e-12)
    np.testing.assert_allclose(result.a_filt, [[2.0]], atol=1e-12)
    np.testing.assert_allclose(result.p_filt, 0, atol=1e-12)
    with pytest.raises(ValueError, match="support"):
        kalman_filter(model, np.array([[2.0, 3.0]]), np.zeros(1), np.zeros((1, 1)))


def test_kalman_rejects_indefinite_innovation_covariance():
    with pytest.raises(ValueError, match="positive semidefinite"):
        kalman_filter(_scalar_model(h=-1.0), np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)))


@pytest.mark.parametrize("phi", [-2.0, -1.0, 1.0, 1.1, 2.0])
@pytest.mark.parametrize("q", [0.0, 1.0])
def test_steady_state_requires_spectral_stability(phi, q):
    with pytest.raises(ValueError, match="stable"):
        steady_state(_scalar_model(phi=phi, q=q))


def test_steady_state_preserves_small_variances_and_near_unit_stable_roots():
    for phi, q in ((0.5, 1e-12), (1 - 1e-10, 1.0)):
        _, covariance = steady_state(_scalar_model(phi=phi, q=q))
        np.testing.assert_allclose(covariance, [[q / (1 - phi**2)]], rtol=1e-10)

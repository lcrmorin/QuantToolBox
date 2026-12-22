"""Finite portfolios and migration probabilities against limiting identities."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import binom, norm

from quanttoolbox.credit.markov_chain import group_migration, transition_curves
from quanttoolbox.credit.vasicek import conditional_transition_probabilities, finite_default_pmf


@pytest.mark.parametrize("n,p,rho", [(0, 0.2, 0.5), (10, 0, 0.5), (10, 1, 0.5), (10, 0.2, 0)])
def test_finite_binomial_limits(n, p, rho):
    np.testing.assert_allclose(finite_default_pmf(n, p, rho), binom.pmf(np.arange(n + 1), n, p))


@pytest.mark.parametrize("p,rho", [(0.01, 0.2), (0.3, 0.8), (0.2, 0.999999), (0.2, 1)])
def test_finite_mass_and_mean(p, rho):
    mass = finite_default_pmf(20, p, rho)
    assert np.all(mass >= 0)
    assert mass.sum() == pytest.approx(1, abs=1e-8)
    assert np.arange(21) @ mass == pytest.approx(20 * p, abs=1e-8)
    if rho == 1:
        assert mass[0] == 1 - p and mass[-1] == p and np.count_nonzero(mass) == 2


def test_finite_scalar_quadrature_and_tolerance_convergence():
    n, p, rho = 12, 0.15, 0.6
    mass = finite_default_pmf(n, p, rho)
    tighter = finite_default_pmf(n, p, rho, epsabs=1e-12, epsrel=1e-11)
    np.testing.assert_allclose(mass, tighter, atol=1e-10)
    expected = quad(
        lambda z: (
            binom.pmf(3, n, norm.cdf((norm.ppf(p) - np.sqrt(rho) * z) / np.sqrt(1 - rho)))
            * norm.pdf(z)
        ),
        -10,
        10,
        epsabs=1e-12,
    )[0]
    assert mass[3] == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(
    "args", [(-1, 0.1, 0.2), (2.5, 0.1, 0.2), (10, -0.1, 0.2), (10, 0.1, 1.1), (10, np.nan, 0)]
)
def test_finite_invalid(args):
    with pytest.raises(ValueError):
        finite_default_pmf(*args)


def test_conditional_baseline_mass_and_shapes():
    p = np.array([[0.8, 0.1, 0.1], [0, 0.7, 0.3], [0, 0, 1]])
    np.testing.assert_allclose(conditional_transition_probabilities(p, 9, 0), p, atol=1e-15)
    grid = conditional_transition_probabilities(p, [-2, 0, 2], [0.1, 0.3, 0.9])
    assert grid.shape == (3, 3, 3)
    np.testing.assert_allclose(grid.sum(axis=-1), 1)
    assert (grid >= 0).all()
    # Integrating out the factor recovers each unconditional bucket.
    value = quad(
        lambda z: conditional_transition_probabilities(p, z, 0.6)[0, 2] * norm.pdf(z), -10, 10
    )[0]
    assert value == pytest.approx(0.1, abs=1e-9)
    truncated = conditional_transition_probabilities(p, 0, 0, inf_limit=1)
    np.testing.assert_allclose(truncated.sum(axis=-1), norm.cdf(1) - norm.cdf(-1))


@pytest.mark.parametrize("factor,rho", [(np.inf, 0.2), (0, 1), (0, -1)])
def test_conditional_invalid(factor, rho):
    with pytest.raises(ValueError):
        conditional_transition_probabilities(np.eye(2), factor, rho)


def test_transition_identity_semigroup_and_derivative():
    q = np.array([[-0.2, 0.15, 0.05], [0.1, -0.3, 0.2], [0, 0, 0]])
    p = transition_curves(q, [0, 1, 2])
    np.testing.assert_allclose(p[0], np.eye(3))
    np.testing.assert_allclose(p[1] @ p[1], p[2], atol=1e-14)
    np.testing.assert_allclose(p.sum(axis=2), 1)
    h = 1e-5
    diff = np.diff(transition_curves(q, [1 - h, 1 + h]), axis=0)[0] / (2 * h)
    np.testing.assert_allclose(transition_curves(q, 1, order=1)[0], diff, atol=1e-10)
    np.testing.assert_allclose(
        group_migration(q, [0, 1], [0, 1], [1, 2]), p[:2, :2, 1:].sum(axis=-1)
    )
    assert transition_curves(q, []).shape == (0, 3, 3)
    assert group_migration(q, [0], [0], []).item() == 0


@pytest.mark.parametrize(
    "q,t,order",
    [
        ([[1, -1], [0, 0]], [1], 0),
        ([[-1, 2], [0, 0]], [1], 0),
        ([[-1, 1], [0, 0]], [-1], 0),
        ([[-1, 1], [0, 0]], [1], 0.5),
    ],
)
def test_transition_invalid(q, t, order):
    with pytest.raises(ValueError):
        transition_curves(q, t, order=order)


def test_migration_indices():
    with pytest.raises(ValueError):
        group_migration([[-1, 1], [0, 0]], [1], [0], [1, 1])

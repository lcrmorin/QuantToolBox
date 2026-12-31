"""Tests for quanttoolbox.optim.projection."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from quanttoolbox.optim.projection import (
    projection_box_l2,
    projection_l1,
    projection_l2,
    projection_linfinity,
)
from quanttoolbox.optim.proximal import proximal_l2, proximal_linfinity, proximal_max


@pytest.mark.parametrize("radius", [-1.0, np.nan, np.inf])
def test_invalid_radius_or_penalty(radius):
    for operator in (
        projection_l1,
        projection_l2,
        projection_linfinity,
        proximal_l2,
        proximal_linfinity,
        proximal_max,
    ):
        with pytest.raises(ValueError, match="nonnegative"):
            operator([1.0], radius)


@pytest.mark.parametrize("v", [np.zeros(2), np.array([3.0, -4.0])])
def test_zero_radius_fixes_projections_and_zero_penalty_preserves_input(v):
    for projection in (projection_l1, projection_l2, projection_linfinity):
        assert_array_equal(projection(v, 0), np.zeros_like(v))
    for prox in (proximal_l2, proximal_linfinity, proximal_max):
        assert_array_equal(prox(v, 0), v)


@pytest.mark.parametrize("method", [1, 2])
def test_tiny_l1_budget_preserves_tied_coordinates(method):
    projected = projection_l1([2.0, -2.0, 0.1], 1e-20, method=method)
    assert_allclose(projected, [5e-21, -5e-21, 0.0], atol=0)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_norm_projection_proximal_decomposition(scale):
    v = np.array([3.0, -4.0]) * scale
    assert_allclose(projection_l2(v, scale), np.array([0.6, -0.8]) * scale, atol=0)
    assert_allclose(projection_l2(v, scale) + proximal_l2(v, scale), v, atol=0)
    for radius in (0.25 * scale, 4 * scale, 7 * scale, 10 * scale):
        prox = proximal_linfinity(v, radius)
        projection = projection_l1(v, radius)
        assert_allclose(projection + prox, v, atol=0)
        assert np.all(prox * np.sign(v) >= 0)
        assert_allclose(np.abs(projection).sum(), min(7 * scale, radius), atol=0)


def test_infinity_prox_does_not_reverse_sign_beyond_l1_norm():
    assert_array_equal(proximal_linfinity([1.0], 2.0), [0.0])
    assert_array_equal(proximal_linfinity([-2.0, 1.0], 3.0), [0.0, 0.0])
    assert_array_equal(proximal_max([1.0], 2.0), [-1.0])


def test_projection_l1_within_ball_unchanged():
    v = np.array([0.1, 0.2, 0.1])  # L1 norm 0.4
    out = projection_l1(v, radius=1.0)
    assert np.allclose(out, v)


def test_projection_l1_outside_ball_projects_to_boundary():
    v = np.array([2.0, 2.0])
    out = projection_l1(v, radius=1.0)
    assert np.isclose(np.sum(np.abs(out)), 1.0, atol=1e-6)


def test_projection_l1_methods_agree():
    v = np.array([3.0, -1.0, 2.0, 0.5])
    out1 = projection_l1(v, radius=2.0, method=1)
    out2 = projection_l1(v, radius=2.0, method=2)
    assert np.allclose(out1, out2, atol=1e-8)


def test_projection_l2_shrinks_appropriately():
    v = np.array([3.0, 4.0])  # norm 5
    out = projection_l2(v, lambda_=2.0)
    # projection_l2 = v - proximal_l2(v, lambda) -- removes the shrunk part
    assert np.isclose(np.linalg.norm(out), 2.0)


def test_projection_linfinity_clips():
    v = np.array([5.0, -5.0, 0.5])
    out = projection_linfinity(v, radius=2.0)
    assert np.allclose(out, [2.0, -2.0, 0.5])


def test_projection_box_l2_satisfies_box():
    v = np.array([3.0, -3.0])
    c = np.array([0.0, 0.0])
    x, retcode = projection_box_l2(v, x_minus=-1.0, x_plus=1.0, c=c, lambda_=5.0)
    assert np.all(x >= -1.0 - 1e-6)
    assert np.all(x <= 1.0 + 1e-6)


def test_projection_box_l2_within_constraints_stable():
    v = np.array([0.1, -0.1])
    c = np.array([0.0, 0.0])
    x, retcode = projection_box_l2(v, x_minus=-1.0, x_plus=1.0, c=c, lambda_=5.0)
    # already well within both box and ball -- should stay close to v
    assert np.allclose(x, v, atol=1e-3)

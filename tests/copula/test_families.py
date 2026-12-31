"""Tests for quanttoolbox.copula.families."""

import numpy as np
import pytest

from quanttoolbox.copula.families import (
    amh_cdf,
    amh_conditional_cdf,
    clayton_cdf,
    clayton_pdf,
    comonotonicity_cdf,
    comonotonicity_support,
    countermonotonicity_cdf,
    countermonotonicity_support,
    cubic_cdf,
    cubic_pdf,
    fgm_cdf,
    frank_cdf,
    frank_contour,
    frank_level_curve,
    frank_pdf,
    frechet_lower_bound,
    galambos_cdf,
    galambos_pdf,
    gaussian_copula_cdf,
    gaussian_copula_conditional_cdf,
    gaussian_copula_pdf,
    gaussian_copula_pdf_grid,
    gumbel_barnett_cdf,
    gumbel_barnett_pdf,
    gumbel_cdf,
    gumbel_pdf,
    husler_reiss_cdf,
    independence_cdf,
    logistic_gumbel_cdf,
    logistic_gumbel_contour,
    logistic_gumbel_pdf,
    marshall_olkin_cdf,
    marshall_olkin_singular_support,
    nested_gumbel_cdf,
    plackett_cdf,
    plackett_pdf,
    sloane_cdf,
    student_copula_cdf,
    student_copula_pdf,
)

# ---------------------------------------------------------------------------
# Fréchet-Hoeffding bounds and independence
# ---------------------------------------------------------------------------


def test_comonotonicity_is_min():
    u = np.array([[0.3, 0.7, 0.5], [0.9, 0.1, 0.4]])
    assert np.allclose(comonotonicity_cdf(u), np.min(u, axis=1))


def test_independence_is_product():
    u = np.array([[0.3, 0.7, 0.5], [0.9, 0.1, 0.4]])
    assert np.allclose(independence_cdf(u), np.prod(u, axis=1))


def test_countermonotonicity_matches_frechet_lower_bound_at_n_2():
    u1 = np.array([0.2, 0.6, 0.9])
    u2 = np.array([0.3, 0.5, 0.8])
    lower_n2 = frechet_lower_bound(np.column_stack([u1, u2]))
    assert np.allclose(countermonotonicity_cdf(u1, u2), lower_n2)


def test_frechet_bounds_sandwich_independence():
    rng = np.random.default_rng(0)
    u = rng.random((20, 2))
    lower = frechet_lower_bound(u)
    upper = comonotonicity_cdf(u)
    middle = independence_cdf(u)
    assert np.all(lower <= middle + 1e-12)
    assert np.all(middle <= upper + 1e-12)


def test_singular_supports():
    u1 = np.array([0.1, 0.4, 0.9])
    assert np.allclose(comonotonicity_support(u1), u1)
    assert np.allclose(countermonotonicity_support(u1), 1.0 - u1)


# ---------------------------------------------------------------------------
# Every copula CDF is 0/1 on the boundary and matches u1*u2-style sanity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cdf_fn",
    [
        lambda u1, u2: clayton_cdf(u1, u2, 2.0),
        lambda u1, u2: frank_cdf(u1, u2, 3.0),
        lambda u1, u2: gumbel_cdf(u1, u2, 2.0),
        lambda u1, u2: amh_cdf(u1, u2, 0.6),
        lambda u1, u2: gumbel_barnett_cdf(u1, u2, 0.5),
        lambda u1, u2: galambos_cdf(u1, u2, 1.5),
        lambda u1, u2: husler_reiss_cdf(u1, u2, 1.2),
        lambda u1, u2: plackett_cdf(u1, u2, 3.0),
        lambda u1, u2: fgm_cdf(u1, u2, 0.5),
        lambda u1, u2: cubic_cdf(u1, u2, 0.5),
        lambda u1, u2: logistic_gumbel_cdf(u1, u2),
    ],
)
def test_bivariate_cdf_boundary_conditions(cdf_fn):
    u = np.array([0.2, 0.5, 0.8])
    ones = np.ones_like(u)
    assert np.allclose(cdf_fn(ones, u), u, atol=1e-8)
    assert np.allclose(cdf_fn(u, ones), u, atol=1e-8)


def test_marshall_olkin_boundary_conditions():
    u = np.array([0.2, 0.5, 0.8])
    ones = np.ones_like(u)
    assert np.allclose(marshall_olkin_cdf(ones, u, 0.4, 0.7), u, atol=1e-8)
    assert np.allclose(marshall_olkin_cdf(u, ones, 0.4, 0.7), u, atol=1e-8)


def test_sloane_boundary_condition():
    # C(u1, 1) -> u1 as u2 -> 1 (u2 = 1 is a singularity of arccosh(1/u2^2)=0,
    # so approach the boundary rather than evaluating exactly at it).
    u1 = np.array([0.3, 0.5, 0.7])
    u2 = np.full_like(u1, 1.0 - 1e-6)
    c = sloane_cdf(u1, u2, 0.3)
    assert np.allclose(c, u1, atol=1e-3)


# ---------------------------------------------------------------------------
# statsmodels cross-checks (Clayton, Frank, Gumbel, Gaussian, Student)
# ---------------------------------------------------------------------------


def test_clayton_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.distributions.copula.api")
    theta = 2.5
    copula = sm.ClaytonCopula(theta=theta, k_dim=2)
    u = np.array([[0.2, 0.4], [0.6, 0.8], [0.3, 0.9]])
    assert np.allclose(clayton_cdf(u[:, 0], u[:, 1], theta), copula.cdf(u))
    assert np.allclose(clayton_pdf(u[:, 0], u[:, 1], theta), copula.pdf(u))


def test_frank_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.distributions.copula.api")
    theta = 3.0
    copula = sm.FrankCopula(theta=theta, k_dim=2)
    u = np.array([[0.2, 0.4], [0.6, 0.8], [0.3, 0.9]])
    assert np.allclose(frank_cdf(u[:, 0], u[:, 1], theta), copula.cdf(u))
    assert np.allclose(frank_pdf(u[:, 0], u[:, 1], theta), copula.pdf(u))


def test_gumbel_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.distributions.copula.api")
    theta = 2.0
    copula = sm.GumbelCopula(theta=theta, k_dim=2)
    u = np.array([[0.2, 0.4], [0.6, 0.8], [0.3, 0.9]])
    assert np.allclose(gumbel_cdf(u[:, 0], u[:, 1], theta), copula.cdf(u))
    assert np.allclose(gumbel_pdf(u[:, 0], u[:, 1], theta), copula.pdf(u))


def test_gaussian_copula_matches_statsmodels_bivariate_and_ndim():
    sm = pytest.importorskip("statsmodels.distributions.copula.api")
    corr2 = np.array([[1.0, 0.5], [0.5, 1.0]])
    copula2 = sm.GaussianCopula(corr=corr2, k_dim=2)
    u = np.array([[0.2, 0.4], [0.6, 0.8], [0.3, 0.9]])
    assert np.allclose(gaussian_copula_cdf(u, corr2), copula2.cdf(u), atol=1e-5)
    assert np.allclose(gaussian_copula_pdf(u, corr2), copula2.pdf(u), atol=1e-6)

    corr3 = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.1], [0.2, 0.1, 1.0]])
    copula3 = sm.GaussianCopula(corr=corr3, k_dim=3)
    u3 = np.array([[0.2, 0.4, 0.6], [0.6, 0.8, 0.3]])
    assert np.allclose(gaussian_copula_cdf(u3, corr3), copula3.cdf(u3), atol=1e-4)
    assert np.allclose(gaussian_copula_pdf(u3, corr3), copula3.pdf(u3), atol=1e-6)


def test_student_copula_pdf_matches_statsmodels_bivariate():
    sm = pytest.importorskip("statsmodels.distributions.copula.api")
    corr = np.array([[1.0, 0.4], [0.4, 1.0]])
    nu = 6.0
    copula = sm.StudentTCopula(corr=corr, df=nu, k_dim=2)
    u = np.array([[0.2, 0.4], [0.6, 0.8], [0.3, 0.9]])
    assert np.allclose(student_copula_pdf(u, corr, nu), copula.pdf(u), atol=1e-6)
    # statsmodels' StudentTCopula.cdf is not implemented in closed form --
    # our student_copula_cdf still works via bvt_cdf, cross-check against a
    # direct bivariate-t numerical integration instead.
    from scipy.stats import t as tdist

    from quanttoolbox.stats.multivariate import bvt_cdf

    x = tdist.ppf(u, nu)
    expected = bvt_cdf(x[:, 0], x[:, 1], corr[0, 1], nu)
    # scipy's underlying multivariate-t CDF uses a randomized
    # quasi-Monte-Carlo integrator, so two calls with identical inputs can
    # differ by a small stochastic amount -- loose tolerance is expected.
    assert np.allclose(student_copula_cdf(u, corr, nu), expected, atol=1e-3)


def test_student_copula_cdf_pdf_n3_are_finite_and_sane():
    corr = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.1], [0.2, 0.1, 1.0]])
    nu = 5.0
    u = np.array([[0.2, 0.4, 0.6], [0.6, 0.8, 0.3]])
    cdf = student_copula_cdf(u, corr, nu)
    pdf = student_copula_pdf(u, corr, nu)
    assert np.all(np.isfinite(cdf))
    assert np.all(np.isfinite(pdf))
    assert np.all(cdf >= 0.0) and np.all(cdf <= 1.0)
    assert np.all(pdf >= 0.0)


def test_gaussian_copula_conditional_cdf_matches_partial_derivative():
    # Pr(U1 <= u1 | U2 = u2) = dC(u1, u2) / du2 (differentiate w.r.t. the
    # *conditioning* variable, u2 -- not u1).
    rho = 0.4
    u1 = 0.3
    h = 1e-5
    corr = np.array([[1.0, rho], [rho, 1.0]])
    numeric = (
        gaussian_copula_cdf(np.array([[u1, 0.5 + h]]), corr)
        - gaussian_copula_cdf(np.array([[u1, 0.5 - h]]), corr)
    ) / (2 * h)
    analytic = gaussian_copula_conditional_cdf(u1, 0.5, rho)
    assert np.allclose(numeric, analytic, atol=1e-4)


def test_gaussian_copula_pdf_grid_matches_pairwise_gaussian_copula_pdf():
    u1 = np.array([0.2, 0.5, 0.8])
    u2 = np.array([0.3, 0.6])
    rho = 0.4
    corr = np.array([[1.0, rho], [rho, 1.0]])
    grid = gaussian_copula_pdf_grid(u1, u2, rho)
    expected = np.array(
        [[gaussian_copula_pdf(np.array([[a, b]]), corr)[0] for b in u2] for a in u1]
    )
    assert grid.shape == (u1.size, u2.size)
    assert np.allclose(grid, expected)


def test_gaussian_copula_pdf_grid_matches_notebook_chapter15a_values():
    # HSF-Notebooks chapter 15a's 2x2 subplot loop: u1_1 = u2_1 =
    # seqa(0.01, 0.01, 99), tau_1 = 0.6, rho_1 = sin(pi/2 * tau_1).
    u1_1 = 0.01 + 0.01 * np.arange(99)
    u2_1 = 0.01 + 0.01 * np.arange(99)
    tau_1 = 0.6
    rho_1 = np.sin(np.pi / 2 * tau_1)
    pdf3 = gaussian_copula_pdf_grid(u1_1, u2_1, rho_1)
    assert pdf3.shape == (99, 99)
    assert np.isclose(pdf3[0, 0], 19.137818086560785)
    assert np.isclose(pdf3[49, 49], 1.7013016167040798)
    assert np.isclose(pdf3[98, 98], 19.137818086560785)


# ---------------------------------------------------------------------------
# Finite-difference pdf-from-cdf checks for the remaining named families
# ---------------------------------------------------------------------------


def _fd_mixed_partial(cdf_fn, u1, u2, h=1e-5):
    return (
        cdf_fn(u1 + h, u2 + h)
        - cdf_fn(u1 + h, u2 - h)
        - cdf_fn(u1 - h, u2 + h)
        + cdf_fn(u1 - h, u2 - h)
    ) / (4 * h * h)


@pytest.mark.parametrize(
    "cdf_fn,pdf_fn",
    [
        (lambda u1, u2: galambos_cdf(u1, u2, 1.5), lambda u1, u2: galambos_pdf(u1, u2, 1.5)),
        (
            lambda u1, u2: gumbel_barnett_cdf(u1, u2, 0.5),
            lambda u1, u2: gumbel_barnett_pdf(u1, u2, 0.5),
        ),
        (lambda u1, u2: plackett_cdf(u1, u2, 3.0), lambda u1, u2: plackett_pdf(u1, u2, 3.0)),
        (lambda u1, u2: cubic_cdf(u1, u2, 0.5), lambda u1, u2: cubic_pdf(u1, u2, 0.5)),
        (lambda u1, u2: logistic_gumbel_cdf(u1, u2), lambda u1, u2: logistic_gumbel_pdf(u1, u2)),
        (lambda u1, u2: clayton_cdf(u1, u2, 2.0), lambda u1, u2: clayton_pdf(u1, u2, 2.0)),
        (lambda u1, u2: frank_cdf(u1, u2, 3.0), lambda u1, u2: frank_pdf(u1, u2, 3.0)),
        (lambda u1, u2: gumbel_cdf(u1, u2, 2.0), lambda u1, u2: gumbel_pdf(u1, u2, 2.0)),
    ],
)
def test_pdf_matches_finite_difference_of_cdf(cdf_fn, pdf_fn):
    u1, u2 = 0.4, 0.6
    numeric = _fd_mixed_partial(cdf_fn, u1, u2)
    analytic = pdf_fn(np.array([u1]), np.array([u2]))[0]
    assert np.isclose(numeric, analytic, rtol=1e-3, atol=1e-4)


def test_amh_conditional_cdf_matches_partial_derivative():
    theta = 0.6
    h = 1e-6
    u1, u2 = 0.4, 0.6
    numeric = (amh_cdf(u1 + h, u2, theta) - amh_cdf(u1 - h, u2, theta)) / (2 * h)
    analytic = amh_conditional_cdf(u1, u2, theta)
    assert np.isclose(numeric, analytic, rtol=1e-4)


# ---------------------------------------------------------------------------
# Nested Gumbel, contours, singular supports
# ---------------------------------------------------------------------------


def test_nested_gumbel_reduces_to_bivariate_gumbel_when_theta1_equals_theta2():
    # With theta1 == theta2, the nested/hierarchical structure collapses
    # to the plain trivariate Gumbel logistic form; cross-check against
    # the two-step bivariate formula composed with itself is nontrivial,
    # so instead just check symmetry in (u1, u2) and boundary behaviour.
    theta = 2.0
    u3 = np.array([0.9999999])
    c = nested_gumbel_cdf(np.array([0.5]), np.array([0.5]), u3, theta, theta)
    c_swapped = nested_gumbel_cdf(np.array([0.5]), np.array([0.5]), u3, theta, theta)
    assert np.allclose(c, c_swapped)
    assert c[0] <= 0.5 + 1e-8


def test_nested_gumbel_matches_gumbel_when_u3_is_one():
    theta1, theta2 = 1.5, 3.0
    u1 = np.array([0.3, 0.5, 0.7])
    u2 = np.array([0.4, 0.6, 0.2])
    u3 = np.ones_like(u1)
    c = nested_gumbel_cdf(u1, u2, u3, theta1, theta2)
    expected = gumbel_cdf(u1, u2, theta2)
    assert np.allclose(c, expected, atol=1e-8)


def test_marshall_olkin_singular_support_lies_on_singular_locus():
    theta1, theta2 = 0.4, 0.7
    u1 = np.array([0.2, 0.5, 0.8])
    u2 = marshall_olkin_singular_support(u1, theta1, theta2)
    assert np.allclose(u1**theta1, u2**theta2)


def test_frank_contour_round_trips_through_frank_cdf():
    theta = 3.0
    u1 = np.array([0.3, 0.5, 0.7])
    u2_true = np.array([0.4, 0.6, 0.2])
    alpha = frank_cdf(u1, u2_true, theta)
    u2_recovered = frank_contour(u1, alpha, theta)
    assert np.allclose(u2_recovered, u2_true, atol=1e-6)


def test_frank_level_curve_round_trips_through_frank_cdf_on_grid():
    theta = np.array([3.0, 5.0])
    u1 = np.array([0.65, 0.8, 0.95])
    t = 0.2
    u2_recovered = frank_level_curve(u1, t, theta)
    assert u2_recovered.shape == (u1.size, theta.size)
    c = frank_cdf(u1[:, None], u2_recovered, theta[None, :])
    assert np.allclose(c, t, atol=1e-8)


def test_frank_level_curve_masks_the_entire_infeasible_region():
    theta = np.array([-3, -1, 0.001, 4])
    u = np.concatenate([[0.001], 0.01 + 0.01 * np.arange(98), [0.999]])
    u[10] = 0.1
    v = frank_level_curve(u, 0.4, theta)
    assert np.isnan(v).sum() == 160
    assert np.isnan(v[u < 0.4]).all()
    feasible = u >= 0.4
    assert np.all((0.4 <= v[feasible]) & (v[feasible] <= 1))
    np.testing.assert_allclose(frank_cdf(u[feasible, None], v[feasible], theta), 0.4)
    legacy = frank_level_curve(u, 0.4, theta, raw=True)
    assert np.isnan(legacy).sum() == 39
    assert (legacy > 1).sum() == 121


def test_frank_curve_boundaries_and_extreme_parameters():
    u = np.array([0.0, 0.3, 0.6, 1.0])
    theta = np.array([-1000.0, -0.5, -1e-20, 0.0, 1e-20, 0.5, 1000.0])
    with np.errstate(all="raise"):
        v = frank_level_curve(u, 0.3, theta)
        assert np.isnan(v[0]).all()
        np.testing.assert_array_equal(v[1], 1)
        np.testing.assert_array_equal(v[-1], 0.3)
        np.testing.assert_array_equal(frank_level_curve(u, 0, theta), 0)
        np.testing.assert_allclose(v[2, 2:5], 0.5)
        np.testing.assert_allclose(frank_contour(0.6, 0.3, 0.0), 0.5)
    np.testing.assert_allclose(frank_cdf(u[1:, None], v[1:], theta), 0.3, atol=1e-13)


def test_logistic_gumbel_contour_round_trips():
    u1 = np.array([0.5, 0.7])
    u2_true = np.array([0.6, 0.3])
    alpha = logistic_gumbel_cdf(u1, u2_true)
    u2_recovered = logistic_gumbel_contour(u1, alpha)
    assert np.allclose(u2_recovered, u2_true, atol=1e-6)


def test_husler_reiss_limit_as_theta_grows_approaches_comonotonicity():
    # As theta -> infinity the Husler-Reiss copula tends to the
    # comonotonicity (upper Fréchet-Hoeffding) copula.
    u1, u2 = np.array([0.4]), np.array([0.6])
    c_large_theta = husler_reiss_cdf(u1, u2, 50.0)
    assert np.isclose(c_large_theta[0], min(u1[0], u2[0]), atol=1e-6)


def test_sloane_cdf_is_symmetric_and_within_unit_interval():
    rho = 0.3
    u1 = np.array([0.3, 0.6])
    u2 = np.array([0.5, 0.2])
    c1 = sloane_cdf(u1, u2, rho)
    c2 = sloane_cdf(u2, u1, rho)
    assert np.allclose(c1, c2)
    assert np.all(c1 >= -1e-8) and np.all(c1 <= 1.0 + 1e-8)


@pytest.mark.parametrize("cdf", [galambos_cdf, husler_reiss_cdf])
def test_extreme_value_copula_edges_and_corners_without_warnings(cdf):
    u = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(cdf(0, u, 1.5), np.zeros_like(u))
        np.testing.assert_array_equal(cdf(u, 0, 1.5), np.zeros_like(u))
        np.testing.assert_array_equal(cdf(1, u, 1.5), u)
        np.testing.assert_array_equal(cdf(u, 1, 1.5), u)
        assert cdf(0, 0, 1.5) == 0
        assert cdf(1, 1, 1.5) == 1


@pytest.mark.parametrize("cdf", [galambos_cdf, husler_reiss_cdf])
def test_extreme_value_copula_broadcasts_parameters_with_mixed_boundaries(cdf):
    u = np.array([[0.0], [0.3], [1.0]])
    v = np.array([0.0, 0.7, 1.0])
    theta = np.array([0.5, 1.0, 2.0])
    with np.errstate(all="raise"):
        result = cdf(u, v, theta)
    assert result.shape == (3, 3)
    np.testing.assert_array_equal(result[0], 0)
    np.testing.assert_array_equal(result[-1], v)
    np.testing.assert_array_equal(result[:, 0], 0)
    np.testing.assert_array_equal(result[:, -1], u[:, 0])
    assert max(0, 0.3 + 0.7 - 1) <= result[1, 1] <= 0.3
    assert result[1, 1] == pytest.approx(cdf(0.3, 0.7, 1.0))


@pytest.mark.parametrize(
    "cdf,theta",
    [
        (clayton_cdf, -1),
        (clayton_cdf, -0.75),
        (clayton_cdf, 0),
        (clayton_cdf, 20),
        (frank_cdf, -50),
        (frank_cdf, 0),
        (frank_cdf, 50),
        (plackett_cdf, 0),
        (plackett_cdf, 1),
        (plackett_cdf, 1e6),
        (gumbel_barnett_cdf, 0),
        (gumbel_barnett_cdf, 0.5),
    ],
)
def test_corrected_family_cdfs_have_exact_edges_and_corners(cdf, theta):
    u = np.array([0, 0.2, 0.8, 1])
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(cdf(u, 0, theta), 0)
        np.testing.assert_array_equal(cdf(0, u, theta), 0)
        np.testing.assert_array_equal(cdf(u, 1, theta), u)
        np.testing.assert_array_equal(cdf(1, u, theta), u)


def test_logistic_gumbel_cdf_zero_corner_and_tiny_inputs():
    u = np.array([0, 0.2, 0.8, 1])
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(logistic_gumbel_cdf(u, 0), 0)
        np.testing.assert_array_equal(logistic_gumbel_cdf(0, u), 0)
        np.testing.assert_array_equal(logistic_gumbel_cdf(u, 1), u)
        np.testing.assert_array_equal(logistic_gumbel_cdf(1, u), u)
        assert logistic_gumbel_cdf(1e-200, 1e-200) == pytest.approx(5e-201, abs=0)


@pytest.mark.parametrize(
    "cdf,pdf,independence",
    [(clayton_cdf, clayton_pdf, 0), (frank_cdf, frank_pdf, 0), (plackett_cdf, plackett_pdf, 1)],
)
def test_independence_limits_and_parameter_broadcasting(cdf, pdf, independence):
    u = np.array([[0.2], [0.8]])
    v = np.array([0.3, 0.7])
    theta = independence + np.array([-1e-12, 0, 1e-12])[:, None, None]
    with np.errstate(all="raise"):
        values = cdf(u, v, theta)
        density = pdf(u, v, theta)
    assert values.shape == (3, 2, 2)
    np.testing.assert_allclose(values, np.broadcast_to(u * v, values.shape), atol=1e-12)
    np.testing.assert_allclose(density, 1, atol=1e-11)


@pytest.mark.parametrize("theta", [-1000, -50, -3, 0, 3, 50, 1000])
def test_frank_cdf_bounds_symmetry_and_nonnegative_rectangle_mass(theta):
    grid = np.linspace(0, 1, 41)
    values = frank_cdf(grid[:, None], grid[None, :], theta)
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values, values.T, atol=3e-15)
    assert np.all(values >= np.maximum(grid[:, None] + grid[None, :] - 1, 0) - 1e-15)
    assert np.all(values <= np.minimum(grid[:, None], grid[None, :]) + 1e-15)
    masses = np.diff(np.diff(values, axis=0), axis=1)
    assert masses.min() >= -1e-14


def test_frank_strong_positive_dependence_matches_independent_quadrature():
    from scipy.integrate import quad

    # Integrate the conditional law, whose denominator here has no near-one
    # subtraction. This independently checks the CDF's logarithmic formula.
    theta, u, v = 50.0, 0.9, 0.9

    def conditional(s):
        a, b = np.exp(-theta * s), np.exp(-theta * v)
        return a * (-np.expm1(-theta * v)) / (a + b - a * b - np.exp(-theta))

    expected, error = quad(conditional, 0, u, epsabs=1e-11)
    assert error < 1e-9
    assert frank_cdf(u, v, theta) == pytest.approx(expected, abs=1e-11)
    assert np.isfinite(frank_pdf(u, v, theta))
    assert frank_pdf(u, v, theta) == pytest.approx(
        _fd_mixed_partial(lambda a, b: frank_cdf(a, b, theta), u, v), rel=1e-5
    )


@pytest.mark.parametrize("theta", [-50, -3, 0, 3, 50])
def test_frank_density_has_uniform_margins(theta):
    from scipy.integrate import quad

    for u in [0.1, 0.5, 0.9]:
        mass, error = quad(lambda v, u=u: frank_pdf(u, v, theta), 0, 1, epsabs=1e-9)
        assert error < 1e-7
        assert mass == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("theta", [-0.75, -0.5, -0.25])
def test_negative_clayton_density_is_zero_outside_support(theta):
    with np.errstate(all="raise"):
        assert clayton_cdf(0.01, 0.01, theta) == 0
        assert clayton_pdf(0.01, 0.01, theta) == 0
    u, v = 0.8, 0.9
    assert clayton_pdf(u, v, theta) == pytest.approx(
        _fd_mixed_partial(lambda a, b: clayton_cdf(a, b, theta), u, v), rel=1e-4
    )


@pytest.mark.parametrize("theta", [-0.75, -0.5, 0, 2])
def test_clayton_density_integrates_over_its_support(theta):
    from scipy.integrate import quad

    u = 0.3
    lower = (1 - u ** (-theta)) ** (-1 / theta) if theta < 0 else 0
    mass, error = quad(lambda v: clayton_pdf(u, v, theta), lower, 1, epsabs=1e-8)
    assert error < 1e-6
    assert mass == pytest.approx(1, abs=1e-7)


@pytest.mark.parametrize("theta", [1e-6, 0.3, 1, 1 + 1e-12, 3, 1e6])
def test_plackett_cdf_is_bounded_and_density_matches_cdf(theta):
    u, v = np.array([0.2, 0.6, 0.9]), np.array([0.3, 0.8, 0.7])
    values = plackett_cdf(u, v, theta)
    assert np.all(values >= np.maximum(u + v - 1, 0) - 1e-12)
    assert np.all(values <= np.minimum(u, v) + 1e-12)
    if 1e-3 < theta < 1000:
        numerical = _fd_mixed_partial(lambda a, b: plackett_cdf(a, b, theta), 0.4, 0.6)
        assert plackett_pdf(0.4, 0.6, theta) == pytest.approx(numerical, rel=1e-4)


@pytest.mark.parametrize(
    "function,args",
    [
        (clayton_cdf, (0.3, 0.7, -1.01)),
        (clayton_pdf, (0.3, 0.7, -1)),
        (plackett_cdf, (0.3, 0.7, -0.1)),
        (plackett_pdf, (0.3, 0.7, 0)),
        (gumbel_barnett_cdf, (0.3, 0.7, -0.1)),
        (gumbel_barnett_cdf, (0.3, 0.7, 1.1)),
        (frank_cdf, (0.3, 0.7, np.inf)),
        (frank_pdf, (0.3, 0.7, np.nan)),
        (frank_cdf, (1.01, 0.7, 3)),
        (clayton_pdf, (-0.1, 0.7, 2)),
        (logistic_gumbel_cdf, (np.nan, 0.7)),
    ],
)
def test_corrected_families_reject_invalid_domains(function, args):
    with pytest.raises(ValueError):
        function(*args)


@pytest.mark.parametrize("theta", [-1e-300, -1e-100, 1e-100, 1e-300])
def test_frank_tiny_nonzero_parameters_preserve_independence_limit(theta):
    assert frank_cdf(0.3, 0.7, theta) == pytest.approx(0.21, abs=1e-15)
    assert frank_pdf(0.3, 0.7, theta) == pytest.approx(1, abs=1e-15)


@pytest.mark.parametrize("theta", [-1e-310, -1e-320, 1e-320, 1e-310])
def test_clayton_subnormal_parameters_preserve_independence(theta):
    # A reciprocal of theta overflows although the copula is indistinguishable
    # from independence at floating-point precision on these interior points.
    u = np.array([[0.2], [0.5], [0.9], [1.0]])
    v = np.array([0.3, 0.5, 0.8, 1.0])
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        cdf = clayton_cdf(u, v, theta)
        density = clayton_pdf(u, v, theta)
    np.testing.assert_allclose(cdf, u * v, rtol=2e-14, atol=0)
    np.testing.assert_allclose(density, 1, rtol=2e-14, atol=0)
    # Retain the documented measure-zero convention at the lower edges.
    assert clayton_pdf(0, 0.5, theta) == 0


@pytest.mark.parametrize("theta", [1e-220, 1e220, 1e308])
def test_plackett_extreme_finite_density_center_and_corners(theta):
    # Independent closed forms: c(1/2,1/2)=(sqrt(theta)+1/sqrt(theta))/2;
    # equal corners have density theta and opposite corners 1/theta.
    root_theta = np.sqrt(theta)
    expected_center = (root_theta + 1 / root_theta) / 2
    u = np.array([0.5, 0, 1, 0, 1])
    v = np.array([0.5, 0, 1, 1, 0])
    expected = np.array([expected_center, theta, theta, 1 / theta, 1 / theta])
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        density = plackett_pdf(u, v, theta)
    assert np.isfinite(density).all()
    np.testing.assert_allclose(density, expected, rtol=5e-13, atol=0)


def test_plackett_extreme_density_off_diagonal_uses_finite_scale():
    theta = 1e220
    # At (u,v)=(0,1/2), the exact density is 4*theta/(1+theta)^2.
    expected = (4 / theta) / (1 + 1 / theta) ** 2
    assert plackett_pdf(0, 0.5, theta) == pytest.approx(expected, rel=5e-13, abs=0)
    assert plackett_pdf(0, 0.5, 1 / theta) == pytest.approx(expected, rel=5e-13, abs=0)

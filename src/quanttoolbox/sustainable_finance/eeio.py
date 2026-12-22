"""Environmentally extended input-output accounting.

Transaction rows supply column sectors; output and final demand use the same
sector order. Emissions rows represent pollutants. Monetary quantities must
share a currency and price basis; emissions and tax units must be compatible.
"""

import numpy as np


def _array(value, name, ndim=None):
    out = np.asarray(value, dtype=float)
    if (ndim is not None and out.ndim != ndim) or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a finite {ndim or ''}-dimensional array")
    return out


def _vector(value, name, n, positive=False):
    out = _array(value, name, 1)
    if out.shape != (n,) or (positive and np.any(out <= 0)):
        raise ValueError(f"{name} must have length {n}" + (" and be positive" if positive else ""))
    return out


def _leontief(matrix):
    matrix = _array(matrix, "coefficient matrix", 2)
    if matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("coefficient matrix must be nonempty and square")
    if np.any(matrix < 0) or np.max(np.abs(np.linalg.eigvals(matrix))) >= 1:
        raise ValueError("coefficients must be nonnegative with spectral radius below one")
    return np.linalg.solve(np.eye(len(matrix)) - matrix, np.eye(len(matrix)))


def eeio_impact(transactions, demand, output, emissions):
    """Return production and consumption footprints for one or many demands.

    ``transactions`` is (n,n), positive ``output`` is (n,), ``emissions``
    is (m,n), and ``demand`` is (n,) or (n,p). A matrix demand separates
    destinations. Zero-output sectors must be removed explicitly first.
    Signed demands/emissions are permitted (e.g. inventory changes/removals).

    The dictionary contains direct/full intensities D_x/D_y (m,n), A and L,
    total induced output x (n,), production/consumption allocations C_x/C_y
    (m,n), their totals varpi_x/varpi_y (m,), and destination allocations
    C (m,n,p), C_r (m,p). Vector demand is one destination.
    """
    z = _array(transactions, "transactions", 2)
    if z.shape[0] != z.shape[1]:
        raise ValueError("transactions must be square")
    x = _vector(output, "output", len(z), positive=True)
    ce = _array(emissions, "emissions", 2)
    y = _array(demand, "demand")
    if ce.shape[1] != len(x) or y.ndim not in (1, 2) or y.shape[0] != len(x):
        raise ValueError("demand and emissions must share the output sector dimension")
    if y.ndim == 1:
        y = y[:, None]
    a = z / x
    inverse = _leontief(a)
    direct = ce / x
    full = direct @ inverse
    induced = inverse @ y.sum(axis=1)
    allocation = full[:, :, None] * y[None, :, :]
    production = direct * induced
    consumption = allocation.sum(axis=2)
    return dict(
        A=a,
        L=inverse,
        D_x=direct,
        D_y=full,
        x=induced,
        C=allocation,
        C_r=allocation.sum(axis=1),
        C_x=production,
        C_y=consumption,
        varpi_x=production.sum(axis=1),
        varpi_y=consumption.sum(axis=1),
    )


def carbon_intensity_tiers(matrix, intensity, emissions=None, tiers=100, *, orientation="input"):
    """Decompose direct and upstream intensity into tiers 1 through ``tiers``.

    ``orientation='input'`` propagates with A.T for column-normalized input
    coefficients; ``'output'`` propagates with the supplied row-normalized
    allocation matrix. CE_* quantities use emissions/intensity as activity,
    or unit activity when emissions is omitted. Zero intensity is allowed
    only when no activity is inferred from emissions.
    """
    if orientation not in ("input", "output"):
        raise ValueError("orientation must be 'input' or 'output'")
    if isinstance(tiers, bool) or not isinstance(tiers, (int, np.integer)) or tiers < 1:
        raise ValueError("tiers must be a positive integer")
    matrix = _array(matrix, "matrix", 2)
    operator = matrix.T if orientation == "input" else matrix
    inverse = _leontief(operator)
    ci = _vector(intensity, "intensity", len(operator))
    activity = np.ones_like(ci)
    if emissions is not None:
        if np.any(ci == 0):
            raise ValueError("cannot infer activity from zero intensity")
        activity = _vector(emissions, "emissions", len(ci)) / ci
    terms = np.empty((len(ci), tiers))
    term = ci.copy()
    for k in range(tiers):
        term = operator @ term
        terms[:, k] = term
    full = inverse @ ci
    return dict(
        L=inverse,
        CI_direct=ci.copy(),
        CI_indirect=full - ci,
        CI_123=full,
        CE_direct=ci * activity,
        CE_indirect=(full - ci) * activity,
        CE_123=full * activity,
        CI_tier=terms,
        CI_tier_cum=np.cumsum(terms, axis=1),
    )


def average_propagation_length(matrix, base, tiers=100):
    """Return finite-series and infinite-series mean tier lengths.

    ``matrix`` is the propagation operator itself, with no implicit transpose.
    Zero total exposure has undefined mean length and returns NaN.
    """
    r = carbon_intensity_tiers(matrix, base, tiers=tiers, orientation="output")
    terms = r["CI_tier"]
    total = np.asarray(base) + terms.sum(axis=1)
    numerator = terms @ np.arange(1, tiers + 1)
    full = r["CI_123"]
    weighted = np.asarray(matrix) @ r["L"] @ full
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            np.divide(numerator, total, out=np.full_like(total, np.nan), where=total != 0),
            np.divide(weighted, full, out=np.full_like(full, np.nan), where=full != 0),
        )


def carbon_tax_incidence(
    matrix, output, value_added, emissions, intensity, tax, weights, pass_through
):
    """Linear carbon-tax price changes and producer/consumer exposure.

    Pass-through is a scalar, a sector vector (n,), or an explicit (n,p)
    scenario matrix, with entries in [0,1]. A scalar sweep must be expanded
    to (n,p), avoiding ambiguity when there are n scenarios. ``tax`` is a
    sector vector. ``weights=None`` uses output shares for the price index.
    Prices p = p0 + Delta_p; baseline p0 solves the value-added price system.
    Consumer exposure is output times price change, not final-demand welfare;
    total exposure includes upstream effects and need not equal direct tax.
    """
    a = _array(matrix, "matrix", 2)
    inverse = _leontief(a.T)
    n = len(a)
    x = _vector(output, "output", n, positive=True)
    v = _vector(value_added, "value_added", n)
    ce = _vector(emissions, "emissions", n)
    ci = _vector(intensity, "intensity", n)
    tau = _vector(tax, "tax", n)
    alpha = x / x.sum() if weights is None else _vector(weights, "weights", n)
    if np.any(alpha < 0) or not np.isclose(alpha.sum(), 1):
        raise ValueError("weights must be nonnegative and sum to one")
    phi = _array(pass_through, "pass_through")
    if phi.ndim == 0:
        phi = np.full((n, 1), phi)
    elif phi.ndim == 1 and phi.shape == (n,):
        phi = phi[:, None]
    if phi.ndim != 2 or phi.shape[0] != n or phi.shape[1] == 0 or np.any((phi < 0) | (phi > 1)):
        raise ValueError("pass_through must be scalar, (n,), or (n,p), in [0,1]")
    direct = np.broadcast_to((tau * ce)[:, None], phi.shape).copy()
    rates = direct / x[:, None]
    delta = np.column_stack(
        [
            np.linalg.solve(np.eye(n) - a.T * phi[:, j], phi[:, j] * rates[:, j])
            for j in range(phi.shape[1])
        ]
    )
    producer = (1 - phi) * direct
    consumer = x[:, None] * delta
    upsilon = v / x
    baseline = inverse @ upsilon
    prices = baseline[:, None] + delta
    full_ci = inverse @ ci
    return dict(
        Delta_p=delta,
        T_direct=direct,
        t_direct=rates,
        T_producer=producer,
        T_consumer=consumer,
        T_total=producer + consumer,
        p=prices,
        p0=baseline,
        cpi=alpha @ prices,
        inflation=alpha @ delta,
        upsilon=upsilon,
        CI_total=full_ci,
        CE_total=x * full_ci,
    )

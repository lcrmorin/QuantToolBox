"""Project appraisal for equally spaced cost and benefit schedules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quanttoolbox.bond.pricing import bond_price


@dataclass
class ProjectAppraisalResult:
    """Discounted project totals and an explicit IRR outcome.

    ``net_profitability_index`` is NPV divided by initial gross cost, following
    the course convention (not 1 + NPV / initial cost). A zero denominator gives
    NaN for that index or the benefit-cost ratio. ``irr`` is populated only for
    a unique finite real rate above -1. ``irr_status`` is unique, multiple, none
    or indeterminate (all net cash flows zero); inspect ``irr_candidates`` when
    multiple. IRR candidates are numerical polynomial roots, not an investment
    ranking or a guarantee of reliable roots for very long schedules.
    """

    discounted_costs: np.ndarray
    discounted_benefits: np.ndarray
    net_cash_flows: np.ndarray
    present_costs: float
    present_benefits: float
    npv: float
    benefit_cost_ratio: float
    net_profitability_index: float
    irr: float
    irr_status: str
    irr_candidates: np.ndarray


def _irr_candidates(cash_flows):
    scale = np.max(np.abs(cash_flows))
    if scale == 0:
        return np.empty(0), "indeterminate"
    # z=1/(1+r); use NumPy's polynomial routine, without choosing one of
    # several admissible roots by proximity or sign of the initial guess.
    roots = np.polynomial.polynomial.polyroots(cash_flows / scale)
    real = roots.real[(np.abs(roots.imag) <= 1e-8 * (1 + np.abs(roots.real))) & (roots.real > 0)]
    candidates = np.sort(1 / real - 1)
    unique = []
    for rate in candidates:
        if (
            np.isfinite(rate)
            and rate > -1
            and (not unique or not np.isclose(rate, unique[-1], atol=1e-8, rtol=1e-8))
        ):
            unique.append(float(rate))
    result = np.asarray(unique)
    return result, "none" if not result.size else "unique" if result.size == 1 else "multiple"


def project_appraisal(costs, benefits, discount_rate: float) -> ProjectAppraisalResult:
    """Appraise nonnegative costs and benefits at periods 0,1,...,n-1.

    Costs and benefits are finite matching vectors; the rate is per period and
    must exceed -1. Present values reuse ``bond_price`` with discrete compounding.
    No timing, rate array, formatting or printing is implicit. IRR ambiguity does
    not prevent reporting NPV and cost-benefit metrics at the supplied rate.
    """
    costs, benefits = np.asarray(costs, dtype=float), np.asarray(benefits, dtype=float)
    if costs.ndim != 1 or not costs.size or benefits.shape != costs.shape:
        raise ValueError("costs and benefits must be matching nonempty vectors")
    if (
        not np.isfinite(costs).all()
        or not np.isfinite(benefits).all()
        or np.any(costs < 0)
        or np.any(benefits < 0)
    ):
        raise ValueError("costs and benefits must be finite and nonnegative")
    if np.ndim(discount_rate) != 0 or not np.isfinite(discount_rate) or discount_rate <= -1:
        raise ValueError("discount_rate must be a finite scalar greater than -1")
    times = np.arange(len(costs))
    pc = float(bond_price(times, costs, discount_rate, method=2))
    pb = float(bond_price(times, benefits, discount_rate, method=2))
    discount = np.exp(-np.log1p(discount_rate) * times)
    net = benefits - costs
    candidates, status = _irr_candidates(net)
    return ProjectAppraisalResult(
        costs * discount,
        benefits * discount,
        net,
        pc,
        pb,
        pb - pc,
        pb / pc if pc else np.nan,
        (pb - pc) / costs[0] if costs[0] else np.nan,
        float(candidates[0]) if status == "unique" else np.nan,
        status,
        candidates,
    )

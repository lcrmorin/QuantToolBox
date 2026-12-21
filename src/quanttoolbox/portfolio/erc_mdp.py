"""Convenience imports for equal-risk-contribution and most-diversified portfolios.

Implementations live in ``risk_budgeting`` and ``mean_variance``.
"""

from __future__ import annotations

from quanttoolbox.portfolio.mean_variance import MDPResult, mdp_portfolio
from quanttoolbox.portfolio.risk_budgeting import RiskBudgetingResult, erc_portfolio

__all__ = ["MDPResult", "RiskBudgetingResult", "erc_portfolio", "mdp_portfolio"]

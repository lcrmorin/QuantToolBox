"""Private shape adapter for repeated portfolio QPs."""

import numpy as np

from quanttoolbox.optim.quadprog import ReusableQP


def portfolio_qp(
    cov_matrix,
    a_eq=None,
    b_eq=None,
    c_ineq=None,
    d_ineq=None,
    lb=None,
    ub=None,
    ridge_penalty=None,
    lasso_penalty=None,
):
    """Preserve one-shot portfolio conventions in a fixed-structure QP."""
    return ReusableQP(
        cov_matrix,
        a_eq=None if a_eq is None else np.atleast_2d(a_eq),
        b_eq=None if a_eq is None else np.asarray(b_eq, dtype=float).flatten(),
        c_ineq=None if c_ineq is None else np.atleast_2d(c_ineq),
        d_ineq=None if c_ineq is None else np.asarray(d_ineq, dtype=float).flatten(),
        lb=lb,
        ub=ub,
        ridge_penalty=_flat_penalty_target(ridge_penalty),
        lasso_penalty=_flat_penalty_target(lasso_penalty),
        default_budget_constraint=a_eq is None,
    )


def _flat_penalty_target(penalty):
    if penalty is None:
        return None
    weight, target = penalty
    return weight, np.asarray(target, dtype=float).flatten()

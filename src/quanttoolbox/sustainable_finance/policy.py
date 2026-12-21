"""Weitzman's (1974) comparison of prices and quantities under uncertainty.

A price instrument fixes marginal abatement cost; a quantity instrument fixes
abatement. The model assumes a linear externality and uncertainty about the
realized marginal-cost shock. Welfare is evaluated in closed form and checked
against numerical integration in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WeitzmanResult:
    """Weitzman (1974) prices-vs-quantities comparison at a given linear
    social-marginal-benefit (SMB) curve ``alpha_b - beta_b*q``, linear
    social-marginal-cost curve ``alpha_c + beta_c*q + epsilon`` under a
    discrete cost shock `epsilon_i` (realized with probability `p_i`),
    and the resulting ex-post-optimal, quantity-instrument, and
    price-instrument outcomes.

    `q_star_i` is the ex-post (realized-shock) optimal quantity in each
    state; `q_ast`/`p_ast` are the ex-ante optimum and its implied price
    under the *expected* cost curve; `q1_ast_i` is the outcome under a
    quantity instrument (a cap fixed at `q_ast` in every state);
    `q2_ast_i` is the outcome under a price instrument (a tax fixed at
    `p_ast` in every state, to which firms respond by equating it to
    their realized marginal cost); `w_q1_ast_i`/`w_q2_ast_i` are the
    realized welfare under each instrument in each state;
    `e_w_q1_ast`/`e_w_q2_ast` are their probability-weighted expectations;
    `delta_w` is the expected welfare gain of the price instrument over
    the quantity instrument, and `delta_w_analytical` is its closed form
    (Weitzman's classic result: the price instrument dominates in
    expectation iff `beta_c > beta_b`).
    """

    epsilon_i: np.ndarray
    p_i: np.ndarray
    mean_epsilon: float
    sigma_epsilon: float
    q_star_i: np.ndarray
    q_ast: float
    p_ast: float
    q1_ast_i: np.ndarray
    q2_ast_i: np.ndarray
    w_q1_ast_i: np.ndarray
    w_q2_ast_i: np.ndarray
    e_w_q1_ast: float
    e_w_q2_ast: float
    delta_w: float
    delta_w_analytical: float


def weitzman_example(
    alpha_b: float,
    beta_b: float,
    alpha_c: float,
    beta_c: float,
    epsilon_i: np.ndarray,
    p_i: np.ndarray,
) -> WeitzmanResult:
    """Weitzman (1974) prices-vs-quantities instrument comparison for a
    linear SMB curve ``alpha_b - beta_b*q``, a linear SMC curve
    ``alpha_c + beta_c*q + epsilon`` shocked by a discrete random variable
    `epsilon_i` with probabilities `p_i`, and welfare
    ``W(q, epsilon) = ((alpha_b - alpha_c - epsilon) - 0.5*q*(beta_b +
    beta_c)) * q``.
    """
    epsilon_i = np.asarray(epsilon_i, dtype=float)
    p_i = np.asarray(p_i, dtype=float)

    mean_epsilon = float(np.sum(p_i * epsilon_i))
    sigma_epsilon = float(np.sqrt(np.sum(p_i * (epsilon_i - mean_epsilon) ** 2)))

    # True (ex-post) optimal quantity under each realized shock.
    q_star_i = (alpha_b - alpha_c - epsilon_i) / (beta_b + beta_c)

    # Ex-ante optimum under the *expected* cost curve.
    q_ast = (alpha_b - alpha_c - mean_epsilon) / (beta_b + beta_c)
    p_ast = alpha_b - beta_b * q_ast

    # Quantity instrument: cap fixed at q_ast for every state.
    q1_ast_i = np.full_like(epsilon_i, q_ast)

    # Price instrument: firms equate SMC(q, epsilon_i) to the fixed price p_ast.
    q2_ast_i = (p_ast - alpha_c - epsilon_i) / beta_c

    def w_analytical(q: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
        return ((alpha_b - alpha_c - epsilon) - 0.5 * q * (beta_b + beta_c)) * q

    w_q1_ast_i = w_analytical(q1_ast_i, epsilon_i)
    w_q2_ast_i = w_analytical(q2_ast_i, epsilon_i)
    e_w_q1_ast = float(np.sum(p_i * w_q1_ast_i))
    e_w_q2_ast = float(np.sum(p_i * w_q2_ast_i))
    delta_w = e_w_q2_ast - e_w_q1_ast
    delta_w_analytical = sigma_epsilon**2 * (1.0 - beta_b / beta_c) / (2.0 * beta_c)

    return WeitzmanResult(
        epsilon_i=epsilon_i,
        p_i=p_i,
        mean_epsilon=mean_epsilon,
        sigma_epsilon=sigma_epsilon,
        q_star_i=q_star_i,
        q_ast=q_ast,
        p_ast=p_ast,
        q1_ast_i=q1_ast_i,
        q2_ast_i=q2_ast_i,
        w_q1_ast_i=w_q1_ast_i,
        w_q2_ast_i=w_q2_ast_i,
        e_w_q1_ast=e_w_q1_ast,
        e_w_q2_ast=e_w_q2_ast,
        delta_w=delta_w,
        delta_w_analytical=delta_w_analytical,
    )

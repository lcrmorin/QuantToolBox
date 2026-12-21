"""Read-only, tiny reproductions for the credit/copula review.

Run with the package src on PYTHONPATH. This script reports independent
expected values/invariants; it does not edit the package or run notebooks.
"""

import warnings

import numpy as np
from scipy.stats import norm

from quanttoolbox.copula.simulate import simulate_amh, simulate_frank
from quanttoolbox.credit.markov_chain import expected_hitting_time
from quanttoolbox.credit.reduced_form import survival_markov_generator
from quanttoolbox.credit.structural import black_scholes, pd_black_cox_model, pd_merton_model
from quanttoolbox.credit.vasicek import thresholds_from_matrix


def merton_scale_failure():
    # Exact observations generated from known assets, debt, and volatility.
    expected_pd = norm.cdf(-(np.log(1.5) + 0.08 - 0.5 * 0.25**2) / 0.25)
    print("\nMERTON: expected asset volatility=.25 and PD=", expected_pd)
    for scale in (1.0, 1_000_000.0):
        asset, debt, sigma, rate, horizon = 150.0 * scale, 100.0 * scale, 0.25, 0.03, 1.0
        equity = black_scholes(asset, debt, sigma, horizon, rate, rate).call
        d1 = (np.log(asset / debt) + rate + 0.5 * sigma**2) / sigma
        equity_sigma = sigma * asset * norm.cdf(d1) / equity
        result = pd_merton_model(equity, equity_sigma, debt, 0.08, rate, horizon, 1.0)
        repriced = black_scholes(result.a0, debt, result.sigma_a, horizon, rate, rate).call
        print({
            "scale": scale,
            "equity": float(equity),
            "equity_sigma": float(equity_sigma),
            "returned_assets": float(result.a0),
            "returned_sigma": float(result.sigma_a),
            "returned_PD": float(result.pd_tau),
            "relative_equity_repricing_error": float(repriced / equity - 1),
        })


def copula_invalid_draws():
    print("\nCOPULAS: expected finite uniforms in [0,1] in every case")
    for simulator, theta in ((simulate_amh, 0.0), (simulate_frank, 0.0), (simulate_frank, 50.0)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, second_uniform = simulator(theta, 8, random_state=0)
        print(simulator.__name__, "theta=", theta, second_uniform.tolist())
        print("warnings:", [str(item.message) for item in caught])


def unreachable_target():
    # The first two states form a closed communicating class; state 2 cannot
    # be reached from either of them. The expectation is therefore infinite.
    transition = np.array([[0.1, 0.9, 0.0], [0.2, 0.8, 0.0], [0.0, 0.0, 1.0]])
    print("\nHITTING TIME: expected [inf, inf, 0]")
    print("observed:", expected_hitting_time(transition, [2]).tolist())


def finite_threshold_order():
    transition = np.array([[0.01, 0.99], [0.0, 1.0]])
    result = thresholds_from_matrix(transition, inf_limit=1.0)
    print("\nTHRESHOLDS: truncation may lose mass, but bucket probabilities cannot be negative")
    print("observed:", (norm.cdf(result.z2) - norm.cdf(result.z1)).tolist())


def already_defaulted_states():
    generator = np.array([[-0.1, 0.1], [0.0, 0.0]])
    print("\nALREADY DEFAULTED: last-state survival should be zero at both horizons")
    print("Markov survival:", survival_markov_generator([0.0, 1e-8], generator).tolist())
    print("Black-Cox with assets 80 < barrier 100: expected PD=1 or explicit domain rejection")
    print("observed:", pd_black_cox_model(80.0, 0.05, 0.2, 100.0, 1.0).pd_tau)


if __name__ == "__main__":
    merton_scale_failure()
    copula_invalid_draws()
    unreachable_target()
    finite_threshold_order()
    already_defaulted_states()

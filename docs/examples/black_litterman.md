# Combining forecasts with market-implied returns

<a id="blacklitterman-and-confidence-in-a-forecast"></a>

The market portfolio implies an expected return of **5.47%** for asset 1.
Your forecast is **4%**. How much should you revise the market estimate?

**Black–Litterman** starts with the returns implied by market weights and
combines them with forecasts. More precise forecasts carry more weight.
Here we also have a forecast for the return difference between assets 2
and 3. The spread is correlated with the return on asset 1. How much does
changing our confidence in the spread forecast affect that first estimate?

## Recover returns from a portfolio

Keep the four assets and covariance from the [mean-variance example](mean_variance.md).
This time we know the market weights, a 3% annual risk-free rate and an
assumed market Sharpe ratio of 0.25. We infer the expected returns that
make those holdings optimal. The data follow T. Roncalli (2013),
*Introduction to Risk Parity and Budgeting*, p. 24.

```python
import numpy as np
from quanttoolbox.linalg.special_matrices import xpnd
from quanttoolbox.stats.moments import corr_to_cov
from quanttoolbox.portfolio.mean_variance import mvo_portfolio
from quanttoolbox.portfolio.black_litterman import (
    implied_risk_premia,
    black_litterman_moments,
)

sigma = np.array([0.15, 0.20, 0.25, 0.30])
rho_vech = np.array([1.00, 0.10, 1.00, 0.40, 0.70, 1.00, 0.50, 0.40, 0.80, 1.00])
rho = xpnd(rho_vech, method=1)
cov_matrix = corr_to_cov(sigma, rho)

x = np.array([0.40, 0.30, 0.20, 0.10])
r = 0.03
irp = implied_risk_premia(x, cov_matrix, sharpe_ratio=0.25)
mu_tilde = r + irp.pi
print("Excess returns (%)", (100 * irp.pi).round(2))
print("Total returns (%)", (100 * mu_tilde).round(2))
recovered = mvo_portfolio(mu_tilde, cov_matrix, gamma=irp.gamma)
np.testing.assert_allclose(recovered.weights, x, atol=1e-6)
```

Asset 1's implied premium is 2.47%, so its total expected return is
**5.47%**. To recover the market portfolio, use
[`irp.gamma`](../api/portfolio.md#implied-returns) as the weight on
return. Dividing the market volatility by the Sharpe ratio gives about 0.614.

<a id="blend-two-views-with-the-prior"></a>

## Add an asset forecast and a spread forecast

Each row of `P` selects a quantity to forecast. The first selects asset
1's total return, with a target of 4%. The second subtracts asset 3's
return from asset 2's, with a target of −1 percentage point. Adding the
same risk-free rate to both assets leaves that spread unchanged.

`Omega` contains the variances of the forecast errors. We assume independent forecast
errors with standard deviations of 10 and 5 percentage points. The matrix
`gamma_matrix` describes uncertainty about the prior mean. Here it equals
the asset covariance, a choice of `tau=1`. Its role differs from the
scalar `gamma` in the portfolio objective.

```python
P = np.array([[1, 0, 0, 0], [0, 1, -1, 0]], dtype=float)
Q = np.array([0.04, -0.01])
Omega = np.diag([0.10**2, 0.05**2])
gamma_matrix = cov_matrix
bl = black_litterman_moments(mu_tilde, gamma_matrix, P, Q, Omega)
print("Posterior returns (%)", (100 * bl.mu_bar).round(2))
print("Prior, target and posterior by view")
print((100 * np.column_stack([P @ mu_tilde, Q, P @ bl.mu_bar])).round(2))
```

| Quantity | Market estimate (prior) | Forecast | Updated estimate (posterior) |
|---|---:|---:|---:|
| Asset 1 return | 5.47% | 4.00% | 4.39% |
| Asset 2 less asset 3, percentage points | −2.02 | −1.00 | −1.04 |

The two forecasts together move the expected return on asset 1 from
**5.47% to 4.39%**. The forecast for the spread has a smaller error
variance, and the updated spread lands close to its target of −1 percentage
point.

## Change confidence in the spread alone

The horizontal axis multiplies the error variance of the spread forecast
alone. Moving right increases uncertainty. Each dot marks the initial estimate
from the table. The left panel magnifies a change of only a few basis points.

```python
factors = np.logspace(-3, 3, 101)
view_returns = []
for factor in factors:
    uncertainty = Omega.copy()
    uncertainty[1, 1] *= factor
    posterior = black_litterman_moments(mu_tilde, gamma_matrix, P, Q, uncertainty)
    view_returns.append(P @ posterior.mu_bar)
view_returns = np.array(view_returns)
```

![As the spread forecast loses precision, the posterior spread falls and asset 1's posterior return rises slightly](../assets/examples/black-litterman-confidence.png)

??? example "Vary the spread forecast variance over six orders of magnitude"

    ```python
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for j, ax in enumerate(axes):
        ax.semilogx(factors, 100*view_returns[:, j], color="#007569", lw=2, label="Posterior")
        ax.axvline(1, color="0.5", ls=":", lw=1)
        ax.scatter(1, 100*(P @ bl.mu_bar)[j], color="#007569", zorder=3)
        ax.set_xlabel("Spread variance multiplier")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(title="Asset 1 forecast held fixed", ylabel="Posterior annual return (%)")
    axes[1].set(title="Less confidence in the spread", ylabel="Spread (percentage points)")
    axes[1].axhline(100*Q[1], color="#be5328", ls="--", label="Forecast")
    axes[1].axhline(100*(P @ mu_tilde)[1], color="#2466a0", ls=":", label="Prior")
    axes[1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.09))
    plt.show()
    ```

Why does the first estimate move? The two forecasts have independent
errors, but the prior links asset 1 to the spread through the covariance
`cov_matrix[0, 1] - cov_matrix[0, 2]`. It is negative. As the spread
estimate falls, the posterior return on asset 1 rises.

Even a very uncertain spread forecast leaves the asset forecast in place.
Increase **both** error variances to recover the market estimates.

```python
weak = black_litterman_moments(mu_tilde, gamma_matrix, P, Q, 1e6 * Omega)
np.testing.assert_allclose(weak.mu_bar, mu_tilde, atol=1e-6)
```

## How do the forecasts change the allocation?

Return to the original forecast errors of 10 and 5 percentage points.
Keep the covariance and the weight on return fixed. Use the updated
returns to find a fully invested portfolio with no short sales.

```python
updated = mvo_portfolio(bl.mu_bar, cov_matrix, gamma=irp.gamma, lb=0.0, ub=1.0)
print("Market weights (%)", (100 * x).round(2))
print("Updated weights (%)", (100 * updated.weights).round(2))
```

The forecast favors asset 2 relative to asset 3. Asset 2 rises from
**30% to 51.56%** of the portfolio, while asset 3 falls from 20% to
5.46%. Asset 1's lower expected return reduces its weight to 33.41%.

For the derivation, see [reverse optimization in Chapter 3](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/03a_esg_risk_and_factors.ipynb).
See [`rpb/test_bl2.py`](rpb/test_bl2.py) for the portfolio weights under
five forecast scenarios.

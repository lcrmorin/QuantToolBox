# Does equal capital mean equal risk?

Suppose three assets have annual volatilities of 30%, 20% and 15%.
If each receives one-third of the money, how much of the portfolio's
volatility comes from the first asset?

## Compare equal weights and equal risk contributions

An asset's contribution to portfolio volatility equals its weight times
the marginal change in volatility per unit of weight. Divide by the total
volatility to get its risk share. Both the individual volatilities and
the correlations matter.

```python
import numpy as np
from quanttoolbox.stats.moments import corr_to_cov
from quanttoolbox.portfolio.risk_budgeting import risk_contribution, erc_portfolio

sigma = np.array([0.30, 0.20, 0.15])
rho = np.array([[1.0, 0.8, 0.5], [0.8, 1.0, 0.3], [0.5, 0.3, 1.0]])
cov_matrix = corr_to_cov(sigma, rho)

equal = np.full(3, 1/3)
risk = risk_contribution(equal, cov_matrix)
erc = erc_portfolio(cov_matrix)
print("Risk shares at equal weights (%)", (100 * risk.pct_risk_contribution).round(2))
print("Weights at equal risk (%)", (100 * erc.weights).round(2))
assert erc.converged
np.testing.assert_allclose(erc.pct_risk_contribution, equal, atol=1e-5)
```

With one-third of capital, asset 1 contributes **51.52% of volatility**.
The equal risk contribution (ERC) solution gives it about 19.69% of capital
to bring its risk share down to one-third.

## Can inverse volatility do the same job?

Hold weights proportional to `1 / sigma`. First set correlations to zero,
then restore the correlations above without changing the weights.
Compare both results with the ERC solution.

```python
inverse_vol = (1 / sigma) / np.sum(1 / sigma)
independent = risk_contribution(inverse_vol, np.diag(sigma**2)).pct_risk_contribution
correlated = risk_contribution(inverse_vol, cov_matrix).pct_risk_contribution
np.testing.assert_allclose(independent, equal)
print("Inverse-volatility weights (%)", (100 * inverse_vol).round(2))
print("Risk shares with zero correlations (%)", (100 * independent).round(2))
print("Risk shares with the original correlations (%)", (100 * correlated).round(2))
```

![Equal capital puts over half the risk in asset 1. Inverse-volatility weights give equal risk only in the zero-correlation case shown.](../assets/examples/risk-budget-comparison.png)

??? example "Compare the three allocation rules"

    ```python
    import matplotlib.pyplot as plt

    asset = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].bar(asset - 0.18, 100*equal, width=0.36, color="#2466a0", label="Capital weight")
    axes[0].bar(asset + 0.18, 100*risk.pct_risk_contribution, width=0.36,
                color="#be5328", label="Risk share")
    axes[0].set_title("Equal stakes, different exposures")
    for offset, shares, label, color in [
        (-0.25, independent, "Inverse volatility, zero correlations", "#2466a0"),
        (0, correlated, "Inverse volatility, given correlations", "#be5328"),
        (0.25, erc.pct_risk_contribution, "ERC, given correlations", "#007569"),
    ]:
        axes[1].bar(asset + offset, 100*shares, width=0.25, label=label, color=color)
    axes[1].set_title("Risk shares under two weighting rules")
    for ax in axes:
        ax.axhline(100/3, color="0.25", ls=":", lw=1.2)
        ax.set(xticks=asset, xticklabels=["Asset 1", "Asset 2", "Asset 3"], ylabel="Share (%)")
        ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    plt.show()
    ```

Inverse-volatility weights equalize contributions when the covariance
is diagonal. Restoring these correlations pushes asset 1's share up to
37.10%. Asset 1 moves more closely with the others than asset 3 does.
The ERC solver uses that information to adjust the weights.

## What changes under a different risk measure?

Take the allocation from Tables 2.2–2.4 in T. Roncalli (2013),
*Introduction to Risk Parity and Budgeting*, pp. 81–82. Asset 1 now gets
half of the capital. Compare volatility, 99% value at risk (VaR) and
99% expected shortfall (ES) under a zero-mean Gaussian return model.

```python
from quanttoolbox.portfolio.risk_budgeting import risk_contribution_var, risk_contribution_es

x = np.array([0.50, 0.20, 0.30])
mu = np.zeros(3)
rc_vol = risk_contribution(x, cov_matrix)
rc_var = risk_contribution_var(x, cov_matrix, mu, 0.99)
rc_es = risk_contribution_es(x, cov_matrix, mu, 0.99)
for name, result in [("Volatility", rc_vol), ("VaR", rc_var), ("ES", rc_es)]:
    print(name, f"{result.risk:.2%}", "shares (%)", (100*result.pct_risk_contribution).round(2))
```

Volatility is **20.87%**, VaR **48.55%** and ES **55.62%**. Asset 1
contributes 70.43% under all three measures. Here VaR and ES multiply
volatility by a constant, so the percentage contributions are unchanged.
Nonzero means or a different tail model can change that conclusion.

For a portfolio application, see [risk and factor models in Chapter 3](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/03a_esg_risk_and_factors.ipynb).

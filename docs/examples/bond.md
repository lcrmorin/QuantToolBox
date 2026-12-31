# Bond pricing, cash flows and approximation error

## Discount one payment

What is a payment of 105 in one year worth today? With annual compounding
at 5%, divide by 1.05. The price is **100**. The first two arguments to
`bond_price` are the payment dates in years and the amounts due on those dates.

```python
from quanttoolbox.bond.pricing import bond_price

print(bond_price([1.0], [105.0], 0.05, compounding="annual"))
```

## From future payments to today's price

Now price a five-year bond with a principal of 100 and an annual coupon of 5.
The quoted yield is **3.7% with continuous compounding**, so each payment at
time `t` has discount factor `exp(-0.037 × t)`. The last payment includes
the principal. How much will the bond lose if the yield rises by one
percentage point?

```python
import numpy as np
from quanttoolbox.bond.pricing import (
    bond_ytm,
    coupon_yield,
    bond_duration,
    bond_convexity,
)

t = np.arange(1.0, 6.0)
coupons = np.full(5, 5.0)
principal = np.array([0.0, 0.0, 0.0, 0.0, 100.0])
cash_flows = coupons + principal
rate = 0.037
pv = cash_flows * np.exp(-rate * t)
price = bond_price(t, cash_flows, rate, compounding="continuous")
ytm = bond_ytm(t, cash_flows, price, compounding="continuous")
current = coupon_yield(t, cash_flows, rate)
np.testing.assert_allclose(price, pv.sum())
np.testing.assert_allclose(ytm, rate, atol=1e-5)
print(f"Price {price:.2f}, yield to maturity {ytm:.2%}, current yield {current:.2%}")
```

The orange bars show how much each payment contributes to the price.

![Coupons and principal versus discounted payments, with each payment’s share of the bond price](../assets/examples/bond-cash-flows.png)

??? example "Plot cash flows and their present values"

    ```python
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].bar(t - 0.18, coupons, width=0.36, label="Coupon", color="#2466a0")
    axes[0].bar(t - 0.18, principal, bottom=coupons, width=0.36, label="Principal", color="#007569")
    axes[0].bar(t + 0.18, pv, width=0.36, label="Present value", color="#be5328")
    for year, payment, value in zip(t, cash_flows, pv, strict=True):
        axes[0].text(year - 0.18, payment + 2, f"{payment:.0f}", ha="center", fontsize=9)
        axes[0].text(year + 0.18, value + 2, f"{value:.1f}", ha="center", fontsize=9)
    axes[0].set(
        xlabel="Payment year", ylabel="Amount per 100 principal",
        title="Cash flows and discounted cash flows", xticks=t, ylim=(0, 140),
    )
    axes[0].legend(loc="upper left", fontsize=9)
    axes[1].bar(t, 100 * pv / price, color="#be5328")
    axes[1].set(
        xlabel="Payment year", ylabel="Share of price (%)",
        xticks=t, title=f"Present values add up to {price:.2f}",
    )
    fig.suptitle("Most of this bond’s value arrives at maturity")
    plt.show()
    ```

The price is **105.51**. About 83% comes from the payment in year five.
The current yield of **4.74%** divides the annual coupon by the price. The
yield to maturity also accounts for the fact that the investor pays 105.51
today and will receive only 100 in principal at maturity.

## Higher yields mean lower prices

Reprice the same five payments across a range of yields. At a yield above
the marked point, every cash flow has a smaller present value.

![Exact bond price decreases nonlinearly as the continuous yield rises](../assets/examples/bond-price-yield.png)

??? example "Reprice the bond over a range of yields"

    ```python
    yields = np.linspace(-0.01, 0.10, 161)
    prices = np.array([bond_price(t, cash_flows, y, compounding="continuous") for y in yields])
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(100 * yields, prices, color="#2466a0", label="Exact discounted cash flows")
    ax.axhline(100, color="gray", linestyle=":", label="Principal value (100)")
    ax.scatter([100 * rate], [price], color="#be5328", zorder=3)
    ax.annotate(
        f"{price:.2f} at {rate:.1%}",
        (100 * rate, price),
        xytext=(5.3, 112),
        arrowprops={"arrowstyle": "->"},
    )
    ax.set(
        xlabel="Continuously compounded yield (%)",
        ylabel="Price per 100 principal",
        title="Price falls as the discount rate rises",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    plt.show()
    ```

## How much does the approximation miss?

Duration is the negative slope of the price curve divided by the initial
price. Convexity captures the curvature.

`Relative price change ≈ −duration × yield change + ½ × convexity × yield change²`

The left panel compares changes in price. The right panel shows the signed error
(approximation minus exact). The horizontal axis measures yield changes in basis
points. On the right vertical axis, one basis point means 0.01% of the initial
price.

![Exact repricing compared with duration and convexity approximations, plus signed approximation errors](../assets/examples/bond-approximation.png)

??? example "Measure the approximation errors"

    ```python
    duration = bond_duration(t, cash_flows, rate, compounding="continuous")
    convexity = bond_convexity(t, cash_flows, rate, compounding="continuous")
    shifts = np.linspace(-0.02, 0.02, 201)
    exact = np.array([
        bond_price(t, cash_flows, rate + dr, compounding="continuous")
        for dr in shifts
    ]) / price - 1
    linear = -duration * shifts
    quadratic = linear + 0.5 * convexity * shifts**2
    i = np.argmin(abs(shifts - 0.01))
    print(f"Price change at +100 bp: {exact[i]:.2%}")
    print(f"Duration error: {10000 * (linear[i] - exact[i]):+.2f} bp of initial price")
    print(f"With convexity: {10000 * (quadratic[i] - exact[i]):+.2f} bp of initial price")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(10000 * shifts, 100 * exact, color="#2466a0", label="Exact")
    for values, label, style, color in [
        (linear, "Duration only", "--", "#be5328"),
        (quadratic, "Duration + convexity", "-.", "#007569"),
    ]:
        axes[0].plot(10000 * shifts, 100 * values, style, color=color, label=label)
        errors = 10000 * (values - exact)
        axes[1].plot(10000 * shifts, errors, style, color=color, label=label)
        axes[1].scatter(10000 * shifts[i], errors[i], color="#b33746", zorder=3)
    axes[0].set(ylabel="Change in bond price (%)", title="Local approximations to repricing")
    axes[1].set(
        ylabel="Approximation error (bp of initial price)",
        title="Red dots mark errors at +100 bp of yield",
    )
    for ax in axes:
        ax.legend(fontsize=9)
        ax.set_xlabel("Yield change (basis points)")
        ax.axhline(0, color="gray", linewidth=0.7)
        ax.axvline(0, color="gray", linewidth=0.7)
        ax.grid(alpha=0.2)
    plt.show()
    ```

Raising the yield from 3.7% to 4.7% reduces the price by **4.45%**.
Duration alone predicts a loss of 4.56%. The tangent lies below the convex
price curve, so duration alone understates the price for moves in either
direction. At +100 bp of yield, adding convexity brings the signed pricing
error from **−10.79 bp to +0.18 bp** of the initial price.

## Compounding and schedule conventions

Can two yields give the same price? A continuous rate of **3.7%** and an
effective annual rate of **3.7693%** produce the same discount factors.
Changing only the compounding convention while keeping the number 3.7%
changes the price.

```python
annual = np.expm1(rate)  # exp(rate) - 1
equivalent = bond_price(t, cash_flows, annual, compounding="annual")
unchanged_rate = bond_price(t, cash_flows, rate, compounding="annual")
np.testing.assert_allclose(equivalent, price)
print(f"Annual yield {annual:.4%} gives {equivalent:.2f}")
print(f"Annual yield {rate:.4%} gives {unchanged_rate:.2f}")
```

The two annual quotes give **105.51** and **105.84**, respectively. Match
the yield convention when calculating price, duration and convexity. Supply
the payment times and amounts explicitly, including any adjustments needed
for settlement. The current-yield calculation assumes the first payment
is a full annual coupon without principal.

The [bond API](../api/bond.md) lists the equivalent numeric conventions.
For the root solver see [Numerical methods](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/00b_numerical_methods.ipynb).
[Chapter 4](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/04c_the_greenium.ipynb)
applies annual yields to a pair of bonds.

## Sector-level modified-duration/DTS risk

??? example "Advanced · Combine exposure penalties for a three-bond portfolio"

    Compare sector exposures with their targets for modified duration (MD) and
    duration times spread (DTS). A linear term rewards carry. The resulting
    score of 7.766875 depends on the units and penalty weights.

    ```python
    import numpy as np
    from quanttoolbox.bond.pricing import bond_portfolio_quadratic_form

    result = bond_portfolio_quadratic_form(
        sector=np.array([1, 1, 2]),
        varphi_md=0.7, md=np.array([2., 4., 6.]), md_star=np.array([3., 6.]),
        varphi_dts=0.3, dts=np.array([1., 1., 2.]), dts_star=np.array([1., 2.]),
        gamma_carry=1.0, carry=np.array([0.01, 0.02, 0.03]),
        w=np.array([0.5, 0.25, 0.25]),
    )
    print(f"Portfolio penalty score {result.qf:.6f}")
    ```

    Inspect `result.md` and `result.dts` for the two components. For a
    benchmark-relative objective, see `bond_portfolio_quadratic_form_vs_benchmark`.

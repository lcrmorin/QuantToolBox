# `quanttoolbox.bond`

## `bond.pricing`

See [Bond pricing and approximation error](../examples/bond.md) for a
five-year schedule and a comparison of equivalent yields.

| Yield quote | Keyword | Numeric equivalent | Discount factor |
|---|---|---|---|
| Continuous (default) | `compounding="continuous"` | `method=1` | `exp(-rate * t)` |
| Effective annual | `compounding="annual"` | `method=2` | `(1 + rate)**(-t)` |

Use the named keyword with `bond_price`, `bond_ytm`, `bond_duration`,
`bond_convexity` and `coupon_yield`. The first four also accept their
original numeric codes. Conflicting arguments raise `ValueError`.
Rates are decimal fractions and times are in years. For annual compounding
the rate must exceed −1.

Supply the times and amounts of the remaining payments. Apply any calendar,
day-count and settlement conventions when constructing that schedule.
`coupon_yield` divides the first payment by the price. This measures current
yield only when the first payment is a full annual coupon without principal.

<a id="sector-risk"></a>

### Sector exposures and carry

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

::: quanttoolbox.bond.pricing

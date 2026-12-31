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

!!! info "Python alternatives"
    Use [`QuantLib-Python`](https://github.com/lballabio/QuantLib-SWIG) for detailed bond conventions, including day counts, calendars, and callable or amortizing structures. This module prices explicit cash-flow schedules at a flat yield and provides sector-level modified-duration and DTS risk calculations. See [Library alternatives](../library_alternatives.md) for the comparison.

::: quanttoolbox.bond.pricing

# `quanttoolbox.sustainable_finance`

## `sustainable_finance.risk`

!!! info "Python alternatives"
    The quadratic-form helpers describe sector-level risk targets, while `bond_portfolio_metrics` aggregates modified duration and DTS. The library comparison found no direct general-purpose replacement for this combination; see [Library alternatives](../library_alternatives.md).

::: quanttoolbox.sustainable_finance.risk

## `sustainable_finance.carbon`

!!! info "Python alternatives"
    These functions integrate emissions along linear, compound-decline, piecewise-linear, and GDP-adjusted paths. Their closed forms are checked against `scipy.integrate.quad` in the tests.

[Annual sums and integrals](../examples/accumulation.md) use the same path.

::: quanttoolbox.sustainable_finance.carbon

## `sustainable_finance.esg`

!!! info "Python alternatives"
    The portfolio functions implement Roncalli's implied-ESG-beta minimum-variance tilt and the ESG-efficient frontier of Pedersen, Fitzgibbons and Pomorski (2021). CDP data loading and dataset-specific filtering are outside this module's scope.

::: quanttoolbox.sustainable_finance.esg

## `sustainable_finance.climate`

!!! info "Python alternatives"
    These historical climate functions retain their fixed conventions for compatibility. Use the explicit course calibration in `sustainable_finance.dice` for the DICE-2013R lesson; the two interfaces have different output columns and time-step conventions.

::: quanttoolbox.sustainable_finance.climate

## `sustainable_finance.ecology`

!!! info "Python alternatives"
    The ecology functions cover species-area relationships, abundance histograms, Preston octave classes, and Hurlbert rarefaction. These are specialized biodiversity measures.

### Sampling units

Three sites contain four candidate species in 1, 1, 2 and 0 sites respectively.
The bias-corrected Chao2 estimate uses incidence counts. Counting individuals
would change the statistic.

```python
from quanttoolbox.sustainable_finance.ecology import chao2_bias_corrected

estimate = chao2_bias_corrected([1, 1, 2, 0], 3)
print(estimate)  # 3 observed species plus a correction of 1/3
```

::: quanttoolbox.sustainable_finance.ecology

## `sustainable_finance.entropy`

!!! info "Python alternatives"
    The module provides Shannon entropy and mutual-information decomposition, plus the Israel-Rosenthal-Wei (2001) generator-repair method used for rating migration.

::: quanttoolbox.sustainable_finance.entropy

## `sustainable_finance.impact`

Allocate losses and cash flows across blended-finance tranches.

::: quanttoolbox.sustainable_finance.impact

## `sustainable_finance.physical_risk`

Ice-albedo, grid-resolution and map-projection helpers used in the lessons.

::: quanttoolbox.sustainable_finance.physical_risk

## `sustainable_finance.policy`

Compare price and quantity instruments in a Weitzman policy example.

::: quanttoolbox.sustainable_finance.policy

## `sustainable_finance.welfare`

Demand, compensating variation and equivalent variation for Cobb–Douglas preferences.

::: quanttoolbox.sustainable_finance.welfare

## `sustainable_finance.eeio`

Trace final demand through an input-output network, separate direct and indirect
intensity, and compare carbon-tax pass-through scenarios. Sector orientation and
units are explicit; zero-output sectors require an explicit preprocessing choice.

See [a one-sector balance](../examples/climate_accounting.md).

::: quanttoolbox.sustainable_finance.eeio

## `sustainable_finance.dice`

Use a named, configurable DICE-2013R course calibration. Economic output and
abatement are supplied paths, not optimized controls. Annual and five-year Euler
steps share the same physical coefficients and elapsed-year conventions.

::: quanttoolbox.sustainable_finance.dice

Compare [one-year and five-year steps](../examples/time_steps.md).

## `sustainable_finance.appraisal`

Appraise equally spaced cost and benefit schedules with explicit IRR outcomes.

See [multiple internal rates of return](../examples/appraisal.md).

::: quanttoolbox.sustainable_finance.appraisal

## `sustainable_finance.atmosphere`

Specify atmospheric pool fractions, lifetimes and efficiencies; evaluate pulse
responses, decay rates and analytic forcing integrals.

::: quanttoolbox.sustainable_finance.atmosphere

See [pulse response and integrated forcing](../examples/impulse_response.md).

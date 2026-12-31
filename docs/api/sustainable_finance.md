# `quanttoolbox.sustainable_finance`

## `sustainable_finance.risk`

Use quadratic forms to penalize deviations from sector targets.
`bond_portfolio_metrics` aggregates modified duration and duration times
spread. See the [three-bond calculation](bond.md#sector-risk).

::: quanttoolbox.sustainable_finance.risk

## `sustainable_finance.carbon`

Integrate emissions over `[t0, t]` for linear, compound-decline,
piecewise-linear or GDP-adjusted paths. An annual series covering the same
interval can include both endpoints. See [annual sums and integrals](../examples/accumulation.md).

::: quanttoolbox.sustainable_finance.carbon

## `sustainable_finance.esg`

The portfolio functions implement Roncalli's implied-ESG-beta
minimum-variance tilt and the ESG-efficient frontier of Pedersen,
Fitzgibbons and Pomorski (2021). Express the target portfolio score
and asset scores on the same scale. See [score transformations](stats.md#statsscoring).

::: quanttoolbox.sustainable_finance.esg

## `sustainable_finance.climate`

These carbon-cycle and temperature functions use fixed physical constants
and initial conditions for 2015. The [DICE-2013R calibration](#sustainable_financedice)
has its own time-step conventions and output columns.

::: quanttoolbox.sustainable_finance.climate

## `sustainable_finance.ecology`

Compare species-area relationships, abundance histograms, Preston octave
classes and Hurlbert rarefaction.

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

Compute Shannon entropy and mutual information, or repair a rating migration
generator using the Israel–Rosenthal–Wei (2001) method.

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

Rows of the transactions table supply the sectors in its columns.
Give emissions by pollutant and sector, and final demand by sector and
destination. Monetary quantities need a common currency and price basis.
Output must be positive in each sector. Resolve zero-output sectors before
computing intensities. See [a one-sector balance](../examples/climate_accounting.md).

::: quanttoolbox.sustainable_finance.eeio

## `sustainable_finance.dice`

Supply economic output and abatement paths for the configurable DICE-2013R
course calibration. These paths remain fixed during simulation. Annual
and five-year Euler steps share the same physical coefficients and measure
elapsed time in years. Compare [one-year and five-year steps](../examples/time_steps.md).

::: quanttoolbox.sustainable_finance.dice

## `sustainable_finance.appraisal`

Use equally spaced costs and benefits. `benefit_cost_ratio` divides the
present value of benefits by the present value of costs.
`net_profitability_index` divides net present value by the initial gross
cost. A zero denominator gives NaN for that measure.

`irr` is populated only for a unique finite real rate above −1. Inspect
`irr_status` and `irr_candidates` when rates are multiple, absent or
indeterminate. See [multiple internal rates of return](../examples/appraisal.md).

::: quanttoolbox.sustainable_finance.appraisal

## `sustainable_finance.atmosphere`

Specify pool fractions, lifetimes and efficiencies to evaluate pulse
responses, decay rates and analytic forcing integrals. See
[pulse response and integrated forcing](../examples/impulse_response.md).

::: quanttoolbox.sustainable_finance.atmosphere

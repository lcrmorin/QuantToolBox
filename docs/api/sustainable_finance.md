# `quanttoolbox.sustainable_finance`

## `sustainable_finance.risk`

!!! info "Python alternatives"
    The quadratic-form helpers describe sector-level risk targets, while `bond_portfolio_metrics` aggregates modified duration and DTS. The library comparison found no direct general-purpose replacement for this combination; see [Library alternatives](../library_alternatives.md).

::: quanttoolbox.sustainable_finance.risk

## `sustainable_finance.carbon`

!!! info "Python alternatives"
    These functions integrate emissions along linear, compound-decline, piecewise-linear, and GDP-adjusted paths. Their closed forms are checked against `scipy.integrate.quad` in the tests.

::: quanttoolbox.sustainable_finance.carbon

## `sustainable_finance.esg`

!!! info "Python alternatives"
    The portfolio functions implement Roncalli's implied-ESG-beta minimum-variance tilt and the ESG-efficient frontier of Pedersen, Fitzgibbons and Pomorski (2021). CDP data loading and dataset-specific filtering are outside this module's scope.

::: quanttoolbox.sustainable_finance.esg

## `sustainable_finance.climate`

!!! info "Python alternatives"
    The climate functions provide DICE carbon-cycle and temperature matrices and forward simulation. They use Nordhaus's fixed DICE-2016 calibration.

::: quanttoolbox.sustainable_finance.climate

## `sustainable_finance.ecology`

!!! info "Python alternatives"
    The ecology functions cover species-area relationships, abundance histograms, Preston octave classes, and Hurlbert rarefaction. These are specialized biodiversity measures.

::: quanttoolbox.sustainable_finance.ecology

## `sustainable_finance.entropy`

!!! info "Python alternatives"
    The module provides Shannon entropy and mutual-information decomposition, plus the Israel-Rosenthal-Wei (2001) generator-repair method used for rating migration.

::: quanttoolbox.sustainable_finance.entropy

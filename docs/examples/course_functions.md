# From a teaching calculation to a reusable function

Develop the equations in a lesson, compare a small worked example, then use
QuantToolBox for repeated applications. The companion course keeps its explicit
implementations beside these comparisons.

## A feasible carbon-reduction target

A portfolio target must respect its other constraints. Here the cleanest asset
cannot exceed 40%, and the third asset must retain a 20% weight. The resulting
ceiling is a property of that complete constraint set.

```python
import numpy as np
import matplotlib.pyplot as plt
from quanttoolbox.portfolio.carbon import maximum_ci_reduction

benchmark = np.array([0.3, 0.4, 0.3])
intensity = np.array([1., 5., 10.])
result = maximum_ci_reduction(
    benchmark, intensity,
    a_eq=[[1, 1, 1], [0, 0, 1]], b_eq=[1, 0.2],
    c_ineq=[[1, 0, 0]], d_ineq=[0.4],
)
print(f"Maximum reduction: {result.reduction:.1%}")
print("Maximum constraint violation:", result.diagnostics.max_constraint_violation)
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(3)
ax.bar(x - 0.18, benchmark, width=0.36, label="Benchmark")
ax.bar(x + 0.18, result.weights, width=0.36, label="Minimum carbon intensity")
ax.set(xticks=x, xticklabels=["Clean", "Medium", "High"], ylabel="Weight")
ax.legend()
fig.tight_layout()
plt.show()
```

![Benchmark and carbon-minimizing weights](../assets/examples/course-carbon-ceiling.png)

Inspect `portfolio_constraint_diagnostics` for any candidate. Its residuals use
the original constraint units; solver convergence and feasibility are separate.
An infeasible ceiling raises an error rather than dropping an overlay.

## Budget first, annual reduction second

```python
from quanttoolbox.sustainable_finance.carbon import (
    carbon_budget_compound_reduction, reduction_rate_for_budget,
)

rate = reduction_rate_for_budget(2020, 2030, 750, 100, discrete=True)
years = np.arange(2020, 2031)
emissions = 100 * (1 - rate) ** (years - 2020)
assert np.isclose(emissions.sum(), 750)
print(f"Annual reduction: {rate:.2%}")
print("Continuous budget at the same rate:",
      carbon_budget_compound_reduction(2020, 2030, rate, 0, 100))
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(years, emissions)
ax.set(xlabel="Year", ylabel="Annual emissions", title="Eleven annual amounts sum to 750")
fig.tight_layout()
plt.show()
```

![Annual emissions meeting the discrete budget](../assets/examples/course-budget.png)

The discrete convention includes both endpoint years. Continuous integration is
a different model, not an approximation error. Targets outside the supplied
rate bracket are rejected.

## One project, several appraisal measures

```python
from quanttoolbox.sustainable_finance.appraisal import project_appraisal

project = project_appraisal([100, 20, 0], [0, 0, 150], discount_rate=0.03)
print("NPV:", project.npv, "Benefit/cost:", project.benefit_cost_ratio)
print("IRR status:", project.irr_status, "Candidates:", project.irr_candidates)
# Nonconventional cash flows can have several IRRs; NPV remains available.
ambiguous = project_appraisal([100, 0, 132], [0, 230, 0], 0.03)
assert ambiguous.irr_status == "multiple"
print("Multiple IRRs:", ambiguous.irr_candidates)
```

`net_profitability_index` uses the course convention NPV / initial gross cost.
A zero denominator produces NaN. No root is selected arbitrarily when several
IRRs exist.

## Finite default counts and rating migrations

```python
from quanttoolbox.credit.vasicek import (
    finite_default_pmf, conditional_transition_probabilities,
)
from quanttoolbox.credit.markov_chain import group_migration

counts = np.arange(31)
independent = finite_default_pmf(30, 0.1, 0)
correlated = finite_default_pmf(30, 0.1, 0.4)
np.testing.assert_allclose([independent.sum(), correlated.sum()], 1)
np.testing.assert_allclose([counts @ independent, counts @ correlated], 3)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(counts, independent, "o-", label="Independent")
ax.plot(counts, correlated, "o-", label="Correlation 0.4")
ax.set(xlabel="Number of defaults", ylabel="Probability")
ax.legend()
fig.tight_layout()
plt.show()

q = np.array([[-0.2, 0.2], [0., 0.]])
print("One-year migration to default:", group_migration(q, [1.], [0], 1))
p = np.array([[0.9, 0.1], [0., 1.]])
conditional = conditional_transition_probabilities(p, [-1., 0., 1.], 0.3)
np.testing.assert_allclose(conditional.sum(axis=-1), 1)
```

![Default-count probabilities with and without dependence](../assets/examples/course-default-counts.png)

The count mixture integrates over the whole normal-factor support. Conditional
rating probabilities use the supplied destination order: a larger factor moves
mass toward higher-index buckets. A finite threshold cap is optional and omits
tail mass explicitly.

## Ecological and atmospheric calculations

```python
from quanttoolbox.sustainable_finance.ecology import chao2_bias_corrected
from quanttoolbox.sustainable_finance.atmosphere import (
    atmospheric_impulse_response, integrated_radiative_forcing,
)

# Three sampling units: species are present in one, one and two units.
assert np.isclose(chao2_bias_corrected([1, 1, 2, 0], 3), 10 / 3)
# A synthetic two-pool response: 20% permanent, 80% with a 10-year lifetime.
fractions, lifetimes = [0.2, 0.8], [np.inf, 10.]
assert atmospheric_impulse_response(0, fractions, lifetimes) == 1
print("100-year integrated forcing at efficiency 2:",
      integrated_radiative_forcing(100, 2, fractions, lifetimes))
```

Chao2 requires occupied-unit counts, not individual abundance. Atmospheric
functions require explicit fractions, lifetimes and radiative efficiency; there
is no implicit universal calibration. Use common mass and time units before
comparing gases.

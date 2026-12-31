# `quanttoolbox.credit`

## `credit.structural`

`black_scholes` takes the cost of carry `b` explicitly.
`pd_merton_model` fits asset value and volatility in log coordinates,
which keeps both positive. It solves relative pricing equations and raises
`RuntimeError` if the optimizer fails or the fitted values fail to reprice
the inputs within tolerance.

::: quanttoolbox.credit.structural

## `credit.reduced_form`

Supply a transition generator or a hazard schedule to compute survival and
default-time densities. The piecewise-exponential model also gives quantiles
and simulated default times. These calculations take the hazard as given.

::: quanttoolbox.credit.reduced_form

## `credit.markov_chain`

The expected time to reach a target set of ratings is infinite if arrival
has probability below one. Generator-based transition curves and migration
probabilities to selected destinations support time derivatives.

::: quanttoolbox.credit.markov_chain

## `credit.vasicek`

Use thresholds and conditional transition probabilities for migrations.
[Default counts and tail risk](../examples/credit_counts.md) compares
independent and correlated defaults for 30 borrowers. For the limiting
distribution of default rates, use `vasicek_density` and `invcdf_default_rate`.

<a id="factor-sign"></a>

### Which direction is adverse?

For the default-count model, a positive factor improves borrower health.
For transitions ordered from performing to default, a larger factor moves
probability toward the last bucket. Negate the factor to describe the same
state of the economy in both calculations.

```python
import numpy as np
from scipy.stats import norm
from quanttoolbox.credit.vasicek import conditional_transition_probabilities

p = 0.1
health = np.array([-1., 0., 1.])
rho = .4
pd_health = norm.cdf((norm.ppf(p) - np.sqrt(rho) * health) / np.sqrt(1 - rho))
transition = conditional_transition_probabilities([[.9, .1], [0., 1.]], -health, rho)
np.testing.assert_allclose(transition[:, 0, 1], pd_health)
print(pd_health.round(4))
```

::: quanttoolbox.credit.vasicek

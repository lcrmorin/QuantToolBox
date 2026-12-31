# Can two models agree on rank correlation and disagree on extremes?

## Joint extremes at a 5% threshold

Suppose the first of two measurements falls in its bottom 5%. How likely
is the second to fall in its own bottom 5%? What if we ask the same
question about the top 5%?

Use percentile ranks `U` and `V` between zero and one. A copula
`C(u, v)` gives the probability that `U ≤ u` and `V ≤ v` together.
The Clayton and Gumbel copulas both have **Kendall’s tau of 0.5** when
their respective parameters equal 2.

## Condition on one extreme observation

For the bottom fraction `q`, divide the joint probability `C(q, q)` by
`q`. For the top fraction, inclusion and exclusion give the joint probability
`1 − 2(1 − q) + C(1 − q, 1 − q)`. The conditioning probability is again `q`.

```python
import numpy as np
from quanttoolbox.copula.dependence import clayton_tau, gumbel_tau
from quanttoolbox.copula.families import clayton_cdf, gumbel_cdf

np.testing.assert_allclose([clayton_tau(2), gumbel_tau(2)], [0.5, 0.5])
q = 0.05
probabilities = {}
for name, cdf in [("Clayton", clayton_cdf), ("Gumbel", gumbel_cdf)]:
    lower = cdf(q, q, 2) / q
    upper = (2*q - 1 + cdf(1-q, 1-q, 2)) / q
    probabilities[name] = (lower, upper)
    print(name, f"Bottom {lower:.1%}, top {upper:.1%}")
```

![Given one extreme observation, Clayton gives the larger probability of a second low observation and Gumbel gives the larger probability of a second high observation.](../assets/examples/copula-tails.png)

??? example "Plot the conditional probabilities"

    ```python
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.9), layout="constrained")
    for name, offset, color in [("Clayton", -.18, "#2466a0"), ("Gumbel", .18, "#be5328")]:
        lower, upper = probabilities[name]
        bars = ax.bar(np.arange(2) + offset, [lower, upper], width=.34,
                      color=color, label=name)
        ax.bar_label(bars, labels=[f"{p:.1%}" for p in (lower, upper)], padding=3)

    ax.axhline(q, ls="--", color="#455868", label="Independence")
    ax.set(xticks=[0, 1], xticklabels=["First in bottom 5%", "First in top 5%"],
           ylabel="Chance the second is in the same tail", ylim=(0, 1))
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", ncols=3)
    plt.show()
    ```

Given a low first reading, the conditional probability is **70.8%**
under Clayton and **28.9%** under Gumbel. For a high first reading the
ordering reverses to **13.6%** and **60.1%**. Under independence the first
reading tells us nothing about the second, so the probability stays at 5%.

The chance of *both* readings landing in the bottom 5% under Clayton is
`0.05 × 0.708 ≈ 3.54%`. These results describe the chosen threshold.
A tail dependence coefficient asks what happens as `q` approaches zero.

The [portfolio default example](credit_counts.md)
asks a related question for counts of events across many borrowers.

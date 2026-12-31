# How clearly can a mixture separate two groups?

Generate 120 observations from a normal distribution with mean −2 and
100 from a second normal distribution. Move the second mean from 1.5 to
−0.5 while keeping the noise in both groups fixed. How many observations
could plausibly belong to either group?

Install the `sklearn` extra for `gaussian_mixture_fit`. Each fit estimates
two means, two variances and the proportion assigned to each component.
Count an observation as uncertain if its probability of belonging to the
first component (`fit.pi1_t`) lies strictly between 10% and 90%.

```python
import numpy as np
from quanttoolbox.mixtures.gaussian_mixture import gaussian_mixture_fit

rng = np.random.default_rng(42)
first = rng.normal(-2, .5, 120)
noise = rng.normal(0, .8, 100)

fits = {}
for mean in (1.5, -0.5):
    data = np.r_[first, mean + noise]
    fit = gaussian_mixture_fit(data, random_state=0)
    uncertain = (fit.pi1_t > 0.1) & (fit.pi1_t < 0.9)
    fits[mean] = (data, fit, uncertain.sum())
    print(f"Second mean {mean:g}, uncertain observations {uncertain.sum()}")
```

![The weighted densities overlap more as the two means approach each other, making membership less certain](../assets/examples/library-mixture.png)

??? example "Plot the fitted densities and their overlap"

    ```python
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    grid = np.linspace(-4, 4, 400)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained",
                             sharex=True, sharey=True)
    for ax, (mean, (data, fit, count)) in zip(axes, fits.items(), strict=True):
        assert fit.converged
        np.testing.assert_allclose(fit.pi1_t + fit.pi2_t, 1)
        p = fit.params
        left = p.pi1 * norm.pdf(grid, p.mu1[0], np.sqrt(p.sigma1[0, 0]))
        right = p.pi2 * norm.pdf(grid, p.mu2[0], np.sqrt(p.sigma2[0, 0]))

        ax.hist(data, bins=25, range=(-4, 4), density=True, color="0.9")
        ax.plot(grid, left, "--", color="#2466a0", label="Component 1")
        ax.plot(grid, right, "--", color="#be5328", label="Component 2")
        ax.plot(grid, left + right, color="#007569", label="Mixture")
        ax.set(xlabel="Observation", title=f"Second mean {mean:g}  ·  {count} uncertain")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8)
    plt.show()
    ```

The dashed curves include the fitted component weights, so their sum
gives the density in green. The left component comes first because the
toolbox orders components by their first-coordinate means.

**A large group can still be hard to identify.** `fit.params.pi1` is the
estimated proportion of the first component across the sample.
`fit.pi1_t` gives a separate membership probability for each observation.
With the chosen cutoffs, **one** of 220 observations is uncertain on
the left and **72** on the right.

Use `estimate_em_mixture(..., estimate_mixing_weights=False)` when the
component proportions are known in advance. The
[Advanced mixture lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/probability_models.ipynb#gaussian-mixtures)
derives the probability updates and compares fitting algorithms.

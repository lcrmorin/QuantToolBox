# Same mean, different tail

Thirty borrowers each have a 10% chance of default over one year. How often do
at least ten default together? Keep every individual probability fixed and
change only the correlation between the latent asset returns.

```python
import numpy as np
from scipy.stats import binom
from quanttoolbox.credit.vasicek import finite_default_pmf

n, p = 30, 0.1
counts = np.arange(n + 1)
independent = finite_default_pmf(n, p, 0)
correlated = finite_default_pmf(n, p, 0.4)
np.testing.assert_allclose(independent, binom.pmf(counts, n, p))
for probabilities in (independent, correlated):
    print(f"Mean = {counts @ probabilities:.0f}, chance of at least ten = {probabilities[10:].sum():.3%}")
```

![Most counts cluster around three under independence. The shaded probability of ten or more is much larger with a common factor.](../assets/examples/course-default-counts.png)

??? example "Compare the default counts and their upper tails"

    ```python
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 3.8), layout="constrained")
    for ax, probs, label in zip(axes, [independent, correlated], ["Independent", "Asset correlation 0.4"]):
        np.testing.assert_allclose([probs.sum(), counts @ probs], [1, 3])
        ax.bar(counts, 100 * probs, color=np.where(counts >= 10, "#be5328", "#2466a0"))
        ax.axvspan(9.5, 30.5, color="#be5328", alpha=.09)
        ax.axvline(3, color="#193242", linestyle=":", label="Mean = 3")
        ax.text(11, 16, f"10 or more\n{probs[10:].sum():.3%}", color="#953c20")
        ax.set(title=label, xlabel="Number of defaults", xlim=(-1, 31))
        ax.legend(frameon=False)
    axes[0].set_ylabel("Probability (%)")
    plt.show()
    ```

The expected count stays at **three**. The orange region grows from **0.045%**
to **8.237%**. The common factor makes both unusually quiet and unusually bad
years more likely. The correlation of 0.4 describes latent asset returns.
The binary default indicators have their own correlation.

<a id="which-direction-is-adverse"></a>

If you combine these counts with rating transitions, check the
[factor sign convention](../api/credit.md#factor-sign). A positive shock
improves borrower health here. In the transition model with default last,
it shifts probability toward default.

[Probability and simulation](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/15a_copula_functions_and_diagrams.ipynb) covers independent event counts.
[Chapter 13](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/13gj_conditional_default_and_portfolio_distributions.ipynb) derives the mixture and explores larger portfolios.

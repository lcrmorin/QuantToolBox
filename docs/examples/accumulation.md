# Eleven amounts or ten years of flow?

The dates 2020 through 2030 mark **eleven payments** but span **ten years**.
If the first payment is 100, what annual reduction makes the payments sum to 750?
Now interpret the same values as **rates in units per year**. The total is
the area under the curve from the start of 2020 to the start of 2030.

![Eleven bars sum to 750 while the area under the corresponding flow over ten years is 677.92](../assets/examples/course-budget.png)

```python
import numpy as np
from quanttoolbox.sustainable_finance.carbon import (
    carbon_budget_compound_reduction, reduction_rate_for_budget,
)

rate = reduction_rate_for_budget(2020, 2030, 750, 100, discrete=True)
years = np.arange(2020, 2031)
amounts = 100 * (1 - rate) ** (years - 2020)
integral = carbon_budget_compound_reduction(2020, 2030, rate, 0, 100)
np.testing.assert_allclose(amounts.sum(), 750)
np.testing.assert_allclose(integral, 100 * np.expm1(10 * np.log1p(-rate)) / np.log1p(-rate))
print(f"Annual reduction {rate:.5%}")
print(f"Continuous total {integral:.2f}")
```

??? example "Plot the payments and the continuous flow"

    ```python
    import matplotlib.pyplot as plt

    time = np.linspace(2020, 2030, 301)
    flow = 100 * (1 - rate) ** (time - 2020)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    a.bar(years, amounts, color="#2466a0")
    a.set(title=f"11 payments total {amounts.sum():.0f}", ylabel="Units per payment")
    b.fill_between(time, flow, color="#007569", alpha=.22)
    b.plot(time, flow, color="#007569")
    b.set(title=f"10 years of flow total {integral:.2f}", ylabel="Units per year")
    for ax in (a, b):
        ax.set(xlabel="Year", xticks=years[::2], ylim=(0, 110))
    plt.show()
    ```

At **8.01331%** per year, the total changes from 750 to **677.92**.
At zero reduction the two totals would be 1,100 and 1,000. The difference
comes from what one observation represents. A finer integration grid cannot
turn ten years of flow into eleven payments.

See [Chapter 9](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/09ae_emissions_forecasts_and_carbon_budgets.ipynb) for flows and
[Chapter 11](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/11fghil_net_zero_pathways_portfolios_and_risk.ipynb) for dated budgets.

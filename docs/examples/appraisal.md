# When one cash-flow schedule has two rates of return

Pay 100 today, receive 230 next year and pay 132 the following year. Can a
single discount rate summarize the investment? Start by pricing the net cash
flows at several rates.

![Net present value crosses zero twice and is positive only between ten and twenty percent on the plotted interval](../assets/examples/appraisal-roots.png)

```python
import numpy as np
import matplotlib.pyplot as plt
from quanttoolbox.sustainable_finance.appraisal import project_appraisal

result = project_appraisal([100, 0, 132], [0, 230, 0], discount_rate=.03)
assert result.irr_status == "multiple"
np.testing.assert_allclose(result.irr_candidates, [.10, .20])
rates = np.linspace(0, .30, 301)
npv = (1 + rates[:, None]) ** (-np.arange(3)) @ result.net_cash_flows
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
ax.axhline(0, color="0.35", lw=1)
ax.plot(100 * rates, npv, color="#2466a0")
ax.fill_between(100 * rates, 0, npv, where=npv > 0, color="#007569", alpha=.25)
ax.scatter(100 * result.irr_candidates, [0, 0], color="#007569", label="Internal rates of return")
ax.scatter(3, result.npv, color="#be5328", label=f"NPV at 3% = {result.npv:.2f}")
ax.set(xlabel="Annual discount rate (%)", ylabel="Net present value")
ax.legend(frameon=False)
plt.show()
```

Multiplying NPV by `(1 + r)²` gives `−100(r − 0.10)(r − 0.20)`.
Both 10% and 20% make NPV zero. The result reports both candidates. At the
supplied rate of 3%, NPV remains well defined and negative.

For comparison, pay 100 and 20, then receive 150. The cash flows change
sign only once. The result has a unique internal rate of return.

```python
project = project_appraisal([100, 20, 0], [0, 0, 150], discount_rate=.03)
assert project.irr_status == "unique"
print(project.npv, project.irr, project.benefit_cost_ratio)
```

The net profitability index divides NPV by initial gross cost. A zero
denominator gives NaN. [Chapter 10](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/10ab_project_appraisal_and_transition_investment.ipynb)
applies these measures to investment decisions.

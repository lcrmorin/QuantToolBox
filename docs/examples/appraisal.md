# When one cash-flow schedule has two rates of return

The **net present value (NPV)** of a project is the present value of its
benefits minus the present value of its costs. An **internal rate of
return (IRR)** is a discount rate at which NPV equals zero. Is there
always just one such rate?

## One change of sign

Pay 100 today and another 20 in one year. Receive 150 at the end of year
two. Each entry in the two arrays represents a date, starting today.

```python
from quanttoolbox.sustainable_finance.appraisal import project_appraisal

project = project_appraisal([100, 20, 0], [0, 0, 150], discount_rate=0.03)
print(f"NPV = {project.npv:.2f}")
print(f"IRR = {project.irr:.2%} ({project.irr_status})")
print(f"Benefit–cost ratio = {project.benefit_cost_ratio:.3f}")
```

At 3%, discounted benefits exceed discounted costs by **21.97**. Each
unit of discounted cost buys **1.184** units of discounted benefit.
Raising the rate to **12.88%** makes the two present values equal.
This schedule has just one IRR.

## Two changes of sign

Now pay 100 today, receive 230 next year and pay 132 the following year.
The final payment changes the sign of the cash flows a second time.

```python
result = project_appraisal([100, 0, 132], [0, 230, 0], discount_rate=0.03)
print(result.irr_status, result.irr_candidates)
print(f"NPV at 3% = {result.npv:.2f}")
```

![Net present value crosses zero twice and is positive only between ten and twenty percent on the plotted interval](../assets/examples/appraisal-roots.png)

??? example "Plot NPV across discount rates"

    ```python
    import matplotlib.pyplot as plt
    import numpy as np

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
Both **10%** and **20%** make NPV zero. The curve is positive between
them and negative on either side. The two roots appear in `irr_candidates`.
At the supplied rate of 3%, NPV still has one value, **−1.12**.

[Chapter 10](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/10ab_project_appraisal_and_transition_investment.ipynb)
applies these measures to investment decisions.

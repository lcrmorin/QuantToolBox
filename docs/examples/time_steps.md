# What changes with the time step?

A five-year series can record every fifth value of an annual simulation,
or it can come from a model that updates once every five years. Will the
two series agree on the dates they share?

Compare the atmospheric temperature anomaly in the DICE-2013R model
from 2010 to 2100, in degrees Celsius. Hold output at 100 and the
abatement fraction at 0.5. Run the model with time steps of one and
five years, then compare the temperatures at each shared date.

```python
import pandas as pd
from quanttoolbox.sustainable_finance.dice import DICE2013_COLUMNS, simulate_dice2013

def path(step):
    values = simulate_dice2013(2010, 2100, step, output=lambda year: 100.,
                               abatement=lambda year: .5)
    frame = pd.DataFrame(values, columns=DICE2013_COLUMNS).set_index("year")
    return frame["atmosphere_temperature"]

annual, coarse = path(1), path(5)
difference = coarse - annual.loc[coarse.index]
assert difference.iloc[0] == 0
print(f"Five-year minus annual in 2100 = {difference.loc[2100]:+.3f} °C")
```

![Annual and five-year simulations start together. A second panel isolates the difference on matching dates.](../assets/examples/dice-abatement.png)

??? example "Compare temperatures and differences on shared dates"

    ```python
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    a.plot(annual, color="#2466a0", label="One year")
    a.plot(coarse, "--o", color="#be5328", ms=3, label="Five years")
    a.set(ylabel="Temperature anomaly (°C)", xlabel="Year")
    a.legend(frameon=False)
    b.axhline(0, color="0.5", lw=1)
    b.plot(difference, color="#007569")
    b.set(xlabel="Year", ylabel="Five-year minus annual (°C)")
    plt.show()
    ```

In **2100** the five-year simulation gives **2.259 °C** and the annual
simulation gives **2.228 °C**. The right panel shows the gap of
**+0.031 °C** at that date.

Both simulations start from identical stocks and use the same calibration.
One five-year update holds the initial rates for that step. Five annual
updates incorporate changes in the intermediate states. The difference
measures sensitivity to discretization. Neither grid provides an exact
solution. The model records the current state before advancing it.

[Chapter 8](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/08hij_dice_calibration_dynamics_and_scenarios.ipynb) develops the DICE calibration, units and scenarios.

# Balancing an input-output table

Can five units of final demand require ten units of production? A sector
consumes half of its own output. Two buyers request three and two units.
The equation for gross output is `x = 0.5x + 5`.

![The buyers receive three fifths and two fifths of both the final goods and the production emissions](../assets/examples/eeio-footprints.png)

```python
import matplotlib.pyplot as plt
import numpy as np
from quanttoolbox.sustainable_finance.eeio import eeio_impact

demand = np.array([[3., 2.]])
output = np.array([10.])
direct = np.array([[4.]])
result = eeio_impact([[5]], demand, output, direct)
allocated = result["C_r"][0]
np.testing.assert_allclose(allocated, [2.4, 1.6])
np.testing.assert_allclose(allocated.sum(), direct.sum())

fig, axes = plt.subplots(1, 2, figsize=(7, 3.2), layout="constrained")
for ax, values, units in zip(axes, [demand[0], allocated], ["Final goods", "Emissions"]):
    bars = ax.bar(["Buyer A", "Buyer B"], values, color=["#2466a0", "#007569"])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set(title=units, ylim=(0, 3.7))
plt.show()
```

The direct intensity is 4/10 per unit of gross output. Each final unit
requires two units of gross output, so its footprint is 0.8. The two
destinations receive 2.4 and 1.6. Read emissions by pollutant and sector,
and final demand by sector and destination.

[Chapter 8](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/08pqru_input_output_carbon_accounting.ipynb) extends the balance to several sectors and regions.

<a id="compare-mitigation-paths-in-dice"></a>

For forward simulation, see [time steps and state updates](time_steps.md).

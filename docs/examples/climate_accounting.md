# Balancing an input-output table

Two buyers order three units and two units. The producer uses half a unit of
its own output to make each unit. How much must it produce to deliver all five?

For gross output `x`, the producer needs `0.5x` units internally, so
`x = 0.5x + 5`. With several sectors, the input coefficients form a matrix
`A` and final demand is a vector `d`. Solve `(I − A)x = d`. Here we only
need one row.

```python
import numpy as np

demand = np.array([[3., 2.]])
A = np.array([[0.5]])
output = np.linalg.solve(np.eye(len(A)) - A, demand.sum(axis=1))
intermediate = A * output
np.testing.assert_allclose(output, intermediate.sum(axis=1) + demand.sum(axis=1))
print(f"Gross output {output[0]:.0f}, internal use {intermediate[0, 0]:.0f}")
```

Of **10 units produced**, five go back into production and five reach the
buyers. Each unit delivered requires two units of gross output.

## Allocate the production emissions

Suppose production emits four tonnes in total. The intensity is 4/10 tonnes
per unit produced. Each unit delivered therefore accounts for 2 × 0.4 = 0.8
tonnes. Buyer A accounts for **2.4 tonnes** and buyer B for **1.6 tonnes**.
We can check that the two footprints add back to the original four tonnes.

```python
from quanttoolbox.sustainable_finance.eeio import eeio_impact

direct = np.array([[4.]])
result = eeio_impact(intermediate, demand, output, direct)
allocated = result["C_r"][0]
np.testing.assert_allclose(allocated, [2.4, 1.6])
np.testing.assert_allclose(allocated.sum(), direct.sum())
```

![Of ten units produced, five are reused, three go to A and two go to B. The four tonnes of emissions split 2.4 to A and 1.6 to B.](../assets/examples/eeio-footprints.png)

??? example "Plot gross output and the buyers’ footprints"

    ```python
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(7.5, 3.4), layout="constrained")
    colors = {"Internal use": "#526478", "Buyer A": "#2466a0", "Buyer B": "#007569"}
    production = [intermediate[0, 0], *demand[0]]
    buyers = ["Buyer A", "Buyer B"]
    for ax, title, labels, values in [
        (axes[0], "Gross output (10 units)", ["Internal use", *buyers], production),
        (axes[1], "Emissions by final buyer (4 tonnes)", buyers, allocated),
    ]:
        left = 0
        for label, value in zip(labels, values):
            ax.barh(0, value, left=left, color=colors[label], edgecolor="white")
            ax.text(left + value / 2, 0, f"{label}\n{value:g}", ha="center",
                    va="center", color="white", weight="bold")
            left += value
        ax.set_title(title, loc="left")
        ax.set_xlim(0, left)
        ax.set_axis_off()
    plt.show()
    ```

See the [EEIO reference](../api/sustainable_finance.md#sustainable_financeeeio)
for array dimensions. [Chapter 8](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/08pqru_input_output_carbon_accounting.ipynb) extends the balance to several sectors and regions.

<a id="compare-mitigation-paths-in-dice"></a>

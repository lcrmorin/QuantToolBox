# Input-output and climate scenarios

## Follow demand through a supply chain

One sector uses half of its own output as an intermediate input. Two destinations
buy three and two units. Satisfying those purchases requires ten units of gross
output. With four units of direct emissions, the destinations receive footprints
of 2.4 and 1.6 units.

```python
import matplotlib.pyplot as plt
from quanttoolbox.sustainable_finance.eeio import eeio_impact

result = eeio_impact([[5]], [[3, 2]], [10], [[4]])
plt.bar(["Destination A", "Destination B"], result["C_r"][0])
plt.ylabel("Embodied emissions")
plt.title("Consumption footprints sum to production emissions")
plt.tight_layout()
plt.show()
```

![Consumption footprints by destination](../assets/examples/eeio-footprints.png)

The first axis of the emissions input represents pollutants, the second sectors.
The columns of final demand represent destinations. The larger course examples
retain this orientation across every matrix. A supplied country-results workbook
is not an independently regenerated multi-region model.

## Compare mitigation paths in DICE

Hold economic output constant to isolate the effect of abatement. The trajectories
below use the explicit course calibration. This is a physical forward simulation;
it does not choose an economically optimal mitigation policy.

```python
import matplotlib.pyplot as plt
from quanttoolbox.sustainable_finance.dice import simulate_dice2013

for fraction in [0.0, 0.5, 1.0]:
    result = simulate_dice2013(
        2010, 2100, 5,
        output=lambda year: 100.0,
        abatement=lambda year, fraction=fraction: fraction,
    )
    plt.plot(result[:, 0], result[:, 8], label=f"{fraction:.0%} abatement")
plt.xlabel("Year")
plt.ylabel("Atmospheric temperature anomaly (°C)")
plt.legend()
plt.tight_layout()
plt.show()
```

![Temperature paths under three abatement rates](../assets/examples/dice-abatement.png)

The initial stocks and temperature belong to the calibration. Changing the first
year does not automatically change these initial conditions. Industrial emissions
use GtCO₂/year, carbon reservoirs use GtC, and the conversion is part of the input
matrix. Complete industrial abatement still leaves land emissions in this example.

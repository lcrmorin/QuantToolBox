# A fading pulse with a permanent component

What happens to the accumulated effect if one fifth of a unit pulse never
decays? Compare two synthetic responses with the same initial value and
a ten-year lifetime for the decaying portion.

![Both responses start at one. Only the response with a permanent component keeps adding to the integral at a constant long-run rate.](../assets/examples/pulse-area.png)

```python
import numpy as np
import matplotlib.pyplot as plt
from quanttoolbox.sustainable_finance.atmosphere import (
    atmospheric_impulse_response, integrated_radiative_forcing,
)

t = np.linspace(0, 100, 401)
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for share, color in [(0, "#2466a0"), (.2, "#007569")]:
    fractions, lifetimes = [share, 1 - share], [np.inf, 10.]
    remaining = atmospheric_impulse_response(t, fractions, lifetimes)
    area = integrated_radiative_forcing(t, 2, fractions, lifetimes)
    np.testing.assert_allclose(area, 2 * (share*t + (1-share)*10*(1-np.exp(-t/10))))
    a.plot(t, remaining, color=color, label=f"{share:.0%} permanent")
    b.plot(t, area, color=color)
a.legend(frameon=False)
a.set(xlabel="Years after pulse", ylabel="Fraction remaining")
b.set(xlabel="Years after pulse", ylabel="Integrated effect (unit-years)")
plt.show()
```

The efficiency is two effect units per unit of mass. With full decay the
integral approaches 20 unit-years. With a permanent share of 20%, it grows
by about 0.4 unit-years per additional year in the long run. All times use
the same unit. [Chapter 9](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/09d_gwp_radiative_forcing.ipynb) supplies the physical interpretation.

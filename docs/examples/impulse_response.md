# A fading pulse with a permanent component

An impulse response traces the effect of a one-time shock at each horizon.
With a fitted [vector autoregression](time_series.md) we could estimate
how a shock propagates from past observations. Here we specify two
responses directly. Both start at one. In the first, the whole shock
decays exponentially with a ten-year lifetime. In the second, one fifth
persists indefinitely. How much remains after ten years?

For a pulse of one unit of mass, each unit still present produces two
units of effect. Integrating that effect over time gives the accumulated
impact in unit-years.

```python
import numpy as np
from quanttoolbox.sustainable_finance.atmosphere import (
    atmospheric_impulse_response, integrated_radiative_forcing,
)

t = np.linspace(0, 100, 401)
efficiency = 2.0
responses = {}
for share in (0, 0.2):
    fractions, lifetimes = [share, 1 - share], [np.inf, 10.]
    remaining = atmospheric_impulse_response(t, fractions, lifetimes)
    area = integrated_radiative_forcing(t, efficiency, fractions, lifetimes)
    responses[share] = remaining, area
    print(f"{share:.0%} permanent, fraction left at 10 years = {remaining[t == 10].item():.3f}")
```

![Both responses start at one. Only the response with a permanent component keeps adding to the integral at a constant long-run rate.](../assets/examples/pulse-area.png)

??? example "Plot the remaining fraction and the accumulated effect"

    ```python
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for share, color in [(0, "#2466a0"), (.2, "#007569")]:
        remaining, area = responses[share]
        a.plot(t, remaining, color=color, label=f"{share:.0%} permanent")
        b.plot(t, area, color=color)
    a.legend(frameon=False)
    a.set(xlabel="Years after pulse", ylabel="Fraction remaining")
    b.set(xlabel="Years after pulse", ylabel="Integrated effect (unit-years)")
    plt.show()
    ```

At year ten, **0.368** of the first pulse and **0.494** of the second
remain. The second curve levels off at 0.2. The right panel shows how
this difference accumulates.

With full decay the integral approaches **20 unit-years**. The permanent
share keeps adding **0.4 unit-years per year** in the long run (`0.2 × 2`).
[Chapter 9](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/09d_gwp_radiative_forcing.ipynb) supplies the physical interpretation.

Here the formula gives the response at any horizon. In [time stepping](time_steps.md),
each simulated value depends on the state at the previous date.

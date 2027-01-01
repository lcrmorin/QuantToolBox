# QuantToolBox

Python tools for econometrics, portfolio optimization, and risk analytics.

Browse [worked examples](examples/index.md) in
[statistical learning](examples/index.md#statistical-learning),
[portfolio optimization](examples/index.md#portfolio-optimization),
[time series](examples/index.md#time-series),
[financial tools](examples/index.md#financial-tools) and
[numerical methods](examples/index.md#numerical-methods).
The [HSF course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/INDEX.md)
applies these methods to sustainable finance.

## Installation

To run the examples in version 0.4.0, install the package with its optional
dependencies. For the core package alone, use `python -m pip install quanttoolbox`.

```bash
python -m pip install "quanttoolbox[sklearn,viz,calendars]==0.4.0"
```

The `sklearn` extra supplies library-backed estimators, `viz` supplies plotting
and `calendars` adds exchange holidays. These pages follow `main`. For features
added after the release, use the [editable setup](examples/index.md#set-up-and-run).

## Quick example

Invest half in each of two uncorrelated assets. Their annual volatilities
are 10% and 20%. What is the volatility of the portfolio?

```python
import numpy as np
from quanttoolbox.stats.moments import corr_to_cov

mu = np.array([0.04, 0.08])
vol = np.array([0.10, 0.20])
cov = corr_to_cov(vol, np.eye(2))
w = np.array([0.50, 0.50])

print(f"Expected return = {w @ mu:.2%}")
print(f"Volatility = {np.sqrt(w @ cov @ w):.2%}")
```

The expected annual return is **6%** and the volatility is **11.18%**.
See [how the weights change both figures](examples/basics_portfolio.md)
or [how much risk each asset contributes](examples/risk_budgeting.md).

## What's here

- [Worked examples](examples/index.md) explain the calculations and plots.
  The [script catalogue](examples/scripts.md) lists standalone programs.
- The [API reference](api/index.md) gives input conventions and return values.
- [Interoperability recipes](library_interoperability.md) show how to match results
  across libraries. [Library alternatives](library_alternatives.md) explains
  which functions use each library.
- The [technical pre-course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/PRECOURSE.md)
  develops the algorithms behind the examples.
- [Development and release](release_preparation.md) covers testing and publication.

The package builds on Thierry Roncalli's QuantToolBox, *Handbook of Sustainable
Finance* and *Introduction to Risk Parity and Budgeting*. The [source catalogue](migration_map.md)
maps the original files to Python. [MATLAB source corrections](matlab_bugs_found.md)
explains where results differ and why.

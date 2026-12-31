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

These pages follow the unreleased `main` branch. Install that source version to
run the current Lasso, ElasticNet and SVM examples and reusable QP solver:

```bash
python -m pip install "quanttoolbox[sklearn,viz] @ git+https://github.com/lcrmorin/QuantToolBox.git@main"
```

The `sklearn` extra supplies the general-use estimators and `viz` supplies
plotting. For an editable checkout, follow the
[example setup](examples/index.md#set-up-and-run).

PyPI releases are published separately. This installs the published release,
which does not include the new development APIs:

```bash
pip install quanttoolbox
```

## What's here

- **[Examples](examples/index.md)** — worked examples with plots and numerical results.
- **[API reference](api/index.md)** — functions, parameters, and return values.
- **[Source catalogue](migration_map.md)** — source files, Python implementations,
  and coverage notes.
- **[MATLAB source corrections](matlab_bugs_found.md)** — original formulas, counterexamples and the corresponding Python behavior.
- **[Library alternatives](library_alternatives.md)** — when to use the toolbox
  and when an established Python library is a better fit.
- **[Library interoperability](library_interoperability.md)** — runnable recipes
  with explicit penalty, alignment and covariance conventions.
- **[Technical pre-course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/PRECOURSE.md)** —
  Main and Advanced lessons combining methods and worked examples, covering the
  linear models, classifiers and numerical methods used in the HSF course.
- **[Development and release](release_preparation.md)** — local setup, checks and publication instructions.

The package builds on Thierry Roncalli's QuantToolBox and *Handbook of
Sustainable Finance* materials. Several portfolio lessons use examples from his
*Introduction to Risk Parity and Budgeting*. The catalogue records their sources.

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

# QuantToolBox

Python tools for econometrics, portfolio optimization, and risk analytics.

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
  coverage notes, and maintenance plans.
- **[Library alternatives](library_alternatives.md)** — when to use the toolbox
  and when an established Python library is a better fit.
- **[Library interoperability](library_interoperability.md)** — runnable recipes
  with explicit penalty, alignment and covariance conventions.
- **[Technical pre-course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/PRECOURSE.md)** —
  seven topics with separate implementation and use-case notebooks, preparing the
  linear models, classifiers and numerical methods used in the HSF course.
- **[Release preparation](release_preparation.md)** — compatibility notes and
  candidate validation before publication.

The package builds on Thierry Roncalli's QuantToolBox and *Handbook of
Sustainable Finance* materials. Several portfolio lessons use examples from his
*Introduction to Risk Parity and Budgeting*. The catalogue records their sources.

## Quick example

```python
import numpy as np
from quanttoolbox.portfolio.risk_budgeting import erc_portfolio

cov_matrix = np.array([
    [0.09, 0.024, 0.018],
    [0.024, 0.04, 0.012],
    [0.018, 0.012, 0.0225],
])

result = erc_portfolio(cov_matrix)
print(result.weights)               # equal-risk-contribution weights
print(result.pct_risk_contribution)  # ~equal, by construction
```

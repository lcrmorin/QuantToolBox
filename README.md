# QuantToolBox

A Python port of Thierry Roncalli's MATLAB QuantToolBox and the
Handbook of Sustainable Finance toolbox: econometrics, portfolio
optimization, and risk analytics.

## Installation

This README and the published documentation follow development on `main`.
The new Lasso/SVM APIs and reusable QP solver are available from that source;
these changes have not been released on PyPI. To run the current examples:

```bash
python -m pip install "quanttoolbox[sklearn,viz] @ git+https://github.com/lcrmorin/QuantToolBox.git@main"
```

For the separately published release:

```bash
pip install quanttoolbox
```

The `sklearn` extra supplies library-backed Lasso and linear soft-hinge SVM
fits; `viz` supplies plotting. Explicit CCD, ADMM and primal/dual teaching functions
remain available with the core package. The `benchmarks` extra supplies comparison
tools such as `qpsolvers`; it is not needed to solve toolbox QPs.

The development branch dependency floors are NumPy 1.26, SciPy 1.15, pandas 2.2.2,
statsmodels 0.14.5 and CVXPY 1.6. The optional sklearn backend requires
scikit-learn 1.4.2. These avoid known missing APIs and binary-compatibility issues;
[the replacement tracker](docs/library_alternatives.md) distinguishes development
changes from released capabilities.


## Example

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

## Docs

- [Examples](https://lcrmorin.github.io/QuantToolBox/examples/) —
  worked examples with real numeric output, ordered from simplest to
  most involved.
- [API reference](https://lcrmorin.github.io/QuantToolBox/api/) —
  generated from the docstrings.
- [Notes for translators](https://lcrmorin.github.io/QuantToolBox/migration_map/)
  — file-by-file mapping back to the original MATLAB source, and what's
  left to port.

## License

MIT.

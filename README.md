# QuantToolBox

Python tools for econometrics, portfolio optimization, and risk analytics.

Start with a [five-year bond](docs/examples/bond.md), a
[four-asset portfolio](docs/examples/mean_variance.md) or
[thirty borrowers](docs/examples/credit_counts.md).
The [numerical examples](docs/examples/index.md) use small inputs so you can
trace each result. The [HSF course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/INDEX.md)
applies the methods to sustainable finance.

## Installation

This README and the published documentation follow development on `main`.
The new Lasso, ElasticNet and SVM APIs and reusable QP solver are available from that source;
these changes have not been released on PyPI. To run the current examples:

```bash
python -m pip install "quanttoolbox[sklearn,viz] @ git+https://github.com/lcrmorin/QuantToolBox.git@main"
```

For the separately published release:

```bash
pip install quanttoolbox
```

The `sklearn` extra supplies library-backed Lasso, ElasticNet and linear soft-hinge SVM
fits; `viz` supplies plotting. Explicit CCD, ADMM and primal/dual teaching functions
remain available with the core package. The `benchmarks` extra supplies comparison
tools such as `qpsolvers`; it is not needed to solve toolbox QPs.

The development branch dependency floors are NumPy 1.26, SciPy 1.15, pandas 2.2.2,
statsmodels 0.14.5 and CVXPY 1.6. The optional sklearn backend requires
scikit-learn 1.4.2. These avoid known missing APIs and binary-compatibility issues;
[library alternatives](docs/library_alternatives.md) distinguishes development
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
  worked examples with plots and numerical results.
- [API reference](https://lcrmorin.github.io/QuantToolBox/api/) —
  generated from the docstrings.
- [Library interoperability](https://lcrmorin.github.io/QuantToolBox/library_interoperability/) —
  runnable sklearn, VAR, rolling-statistics and EWMA recipes.
- [Development and release](https://lcrmorin.github.io/QuantToolBox/release_preparation/) —
  local setup, checks and publication instructions.
- [Source catalogue](https://lcrmorin.github.io/QuantToolBox/migration_map/)
  — source files, Python implementations, and coverage notes.

## Source reference

The original MATLAB files are in [reference/hsf_toolbox_matlab](reference/hsf_toolbox_matlab).
The [source catalogue](docs/migration_map.md) maps them to Python implementations.
Generated logs, benchmark receipts and build products stay outside version control.

## Acknowledgements

The package builds on Thierry Roncalli's QuantToolBox and *Handbook of
Sustainable Finance* materials. The source catalogue records the file mappings.

## License

MIT.

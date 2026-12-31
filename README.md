# QuantToolBox

Python tools for econometrics, portfolio optimization, and risk analytics.

Browse [worked examples](docs/examples/index.md) in
[statistical learning](docs/examples/index.md#statistical-learning),
[portfolio optimization](docs/examples/index.md#portfolio-optimization),
[time series](docs/examples/index.md#time-series),
[financial tools](docs/examples/index.md#financial-tools) and
[numerical methods](docs/examples/index.md#numerical-methods).
The [HSF course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/INDEX.md)
applies these methods to sustainable finance.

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
See [how the weights change both figures](docs/examples/basics_portfolio.md)
or [how much risk each asset contributes](docs/examples/risk_budgeting.md).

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

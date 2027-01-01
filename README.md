# QuantToolBox

Python tools for econometrics, portfolio optimization, and risk analytics.

Browse [worked examples](https://lcrmorin.github.io/QuantToolBox/examples/) in
[statistical learning](https://lcrmorin.github.io/QuantToolBox/examples/#statistical-learning),
[portfolio optimization](https://lcrmorin.github.io/QuantToolBox/examples/#portfolio-optimization),
[time series](https://lcrmorin.github.io/QuantToolBox/examples/#time-series),
[financial tools](https://lcrmorin.github.io/QuantToolBox/examples/#financial-tools) and
[numerical methods](https://lcrmorin.github.io/QuantToolBox/examples/#numerical-methods).
The [HSF course](https://github.com/lcrmorin/HSF-Notebooks/blob/main/INDEX.md)
applies these methods to sustainable finance.

## Installation

For the examples in version 0.4.0, install the package with its optional
dependencies.

```bash
python -m pip install "quanttoolbox[sklearn,viz,calendars]==0.4.0"
```

For the core package, use `python -m pip install quanttoolbox`.
The online documentation follows `main`. To try features under development,
install the source version in a separate environment.

```bash
python -m pip install "quanttoolbox[sklearn,viz,calendars] @ git+https://github.com/lcrmorin/QuantToolBox.git@main"
```

The `sklearn` extra supplies library-backed regression and SVM fits, `viz`
supplies plotting and `calendars` adds exchange holidays. The core package
includes the CCD, ADMM and primal and dual teaching algorithms. The
`benchmarks` extra supplies comparison tools such as `qpsolvers`.

The minimum versions for 0.4.0 are NumPy 1.26, SciPy 1.15, pandas 2.2.2,
statsmodels 0.14.5 and CVXPY 1.6. The optional sklearn backend requires
scikit-learn 1.4.2 or newer.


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
See [how the weights change both figures](https://lcrmorin.github.io/QuantToolBox/examples/basics_portfolio/)
or [how much risk each asset contributes](https://lcrmorin.github.io/QuantToolBox/examples/risk_budgeting/).

## Docs

- [Examples](https://lcrmorin.github.io/QuantToolBox/examples/) —
  worked calculations, plots and [standalone scripts](https://lcrmorin.github.io/QuantToolBox/examples/scripts/).
- [API reference](https://lcrmorin.github.io/QuantToolBox/api/) —
  input conventions, recipes and function signatures.
- [Library interoperability](https://lcrmorin.github.io/QuantToolBox/library_interoperability/) —
  runnable scikit-learn, statsmodels, pandas and SciPy recipes.
- [Library alternatives](https://lcrmorin.github.io/QuantToolBox/library_alternatives/) —
  which library to use for each calculation and where results can differ.
- [Development and release](https://lcrmorin.github.io/QuantToolBox/release_preparation/) —
  local setup, checks and publication instructions.
- [Source catalogue](https://lcrmorin.github.io/QuantToolBox/migration_map/)
  — source files, Python implementations, and coverage notes.

## Source reference

The original MATLAB files are in [reference/hsf_toolbox_matlab](https://github.com/lcrmorin/QuantToolBox/tree/main/reference/hsf_toolbox_matlab).
The [source catalogue](https://lcrmorin.github.io/QuantToolBox/migration_map/) maps them to Python implementations.
Generated logs, benchmark receipts and build products stay outside version control.

## Acknowledgements

The package builds on Thierry Roncalli's QuantToolBox and *Handbook of
Sustainable Finance* materials. The source catalogue records the file mappings.

## License

MIT.

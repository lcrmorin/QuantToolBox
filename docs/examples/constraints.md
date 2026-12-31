# How far can a portfolio move under a cap?

Three assets have scores of 1, 5 and 10. A benchmark holds 30%, 40% and
30%, so its weighted score is **5.30**. Can we lower that score by 15%?
What about 20%? How much tracking error would we have to accept?

## Minimize total risk or active risk?

Portfolio volatility measures fluctuations in the portfolio return.
Tracking error measures fluctuations in the difference between that
return and the benchmark return. This difference is the **active return**.

Suppose annual volatilities are 30%, 15% and 20%, with zero correlations.
First allow any fully invested portfolio, including the benchmark.

```python
import numpy as np
from quanttoolbox.portfolio.mean_variance import minvar_portfolio
from quanttoolbox.portfolio.tracking_error import minimum_te_portfolio

benchmark = np.array([0.3, 0.4, 0.3])
cov = np.diag(np.array([0.30, 0.15, 0.20])**2)
minvar = minvar_portfolio(cov)
te = minimum_te_portfolio(benchmark, cov)
print(f"Minimum volatility {minvar.volatility:.2%}")
print(f"Benchmark volatility {np.sqrt(benchmark @ cov @ benchmark):.2%}")
print(f"Minimum tracking error {te.tracking_error:.2%}")
np.testing.assert_allclose(te.weights, benchmark, atol=1e-6)
```

Holding the benchmark gives **zero tracking error** even though its
volatility is 12.37%. The minimum-variance portfolio reduces volatility
to 11.14% by moving away from the benchmark.

## Find the boundary before fitting a portfolio

Keep all weights nonnegative, invest the entire budget, cap asset 1 at 40%
and hold asset 3 at exactly 20%. The benchmark is now infeasible.
The remaining 80% goes to assets 1 and 2.
Each percentage point moved from asset 2 to asset 1 lowers the score by
0.04. At the limit the weights are 40%, 40% and 20%.

`maximum_ci_reduction` solves this linear program for a nonnegative intensity
score. Supplying equalities replaces the default budget constraint, so the
first row below explicitly sums the weights to one.

```python
from quanttoolbox.portfolio.carbon import maximum_ci_reduction

score = np.array([1., 5., 10.])
rules = dict(
    a_eq=np.array([[1., 1., 1.], [0., 0., 1.]]),
    b_eq=np.array([1., 0.2]),
    lb=0., ub=np.array([0.4, 1., 1.]),
)
limit = maximum_ci_reduction(benchmark, score, **rules)
base = benchmark @ score
print(f"Minimum score {limit.carbon_intensity:.2f}, maximum cut {limit.reduction:.2%}")
np.testing.assert_allclose(limit.weights, [0.4, 0.4, 0.2], atol=1e-7)
```

![The lowest attainable score of 4.40 moves ten percentage points from asset 3 to asset 1](../assets/examples/course-carbon-ceiling.png)

??? example "Compare the benchmark and boundary weights"

    ```python
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    x = np.arange(3)
    for dx, w, label, color in [
        (-0.18, benchmark, "Benchmark", "#2466a0"),
        (0.18, limit.weights, "Minimum score", "#007569"),
    ]:
        ax.bar(x + dx, 100*w, width=0.36, color=color, label=f"{label} ({w @ score:.2f})")
    ax.set(xticks=x, xticklabels=["Asset 1", "Asset 2", "Asset 3"],
           ylabel="Weight (%)", ylim=(0, 52))
    ax.legend(ncols=2, loc="upper center", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()
    ```

The minimum of **4.40** gives a maximum reduction of **16.98%**.
A 15% cut permits scores up to 4.505. A 20% cut would require 4.24,
below the attainable minimum. Changing the objective cannot make 4.24 feasible.

## Tighten one bound and measure tracking error

For weights `w` and benchmark `b`, minimize half the active variance,
`0.5 * (w - b) @ cov @ (w - b)`. Expanding and dropping the constant
`0.5 * b @ cov @ b` leaves `0.5 * w @ cov @ w - (cov @ b) @ w`.
`ReusableQP` **subtracts** the linear term, so pass `cov @ b` to `solve`
without negating it.

Keep the covariance and constraint rows fixed. Each solve changes only
the upper limit on the weighted score.

```python
from quanttoolbox.optim.quadprog import ReusableQP

problem = ReusableQP(cov, c_ineq=score[None, :], d_ineq=np.array([base]), **rules)
cuts = np.linspace(0, limit.reduction, 81)
caps = base * (1 - cuts)
weights = np.array([problem.solve(cov @ benchmark, d_ineq=[cap]) for cap in caps])
active = weights - benchmark
tracking_error = np.sqrt(((active @ cov) * active).sum(axis=1))
achieved = 1 - weights @ score / base
assert np.all(achieved >= cuts - 1e-7)
np.testing.assert_allclose(weights[-1], limit.weights, atol=1e-6)
```

![The tracking error is flat through a 10.94 percent cut, rises to 3.61 percent and ends at the 16.98 percent feasibility limit](../assets/examples/constraints-tracking-error.png)

??? example "Show where the score constraint starts to bind"

    ```python
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    ax.plot(100*cuts, 100*tracking_error, color="#007569", lw=2.5)
    ax.axvline(100*achieved[0], color="#2466a0", ls=":", lw=1.5)
    ax.axvspan(100*limit.reduction, 22, color="#b33746", alpha=0.12)
    ax.text(19.5, 2.95, "Infeasible", ha="center", color="#972b39")
    ax.annotate(f"Cap starts to bind\nat {achieved[0]:.2%}",
                xy=(100*achieved[0], 100*tracking_error[0]),
                xytext=(3.5, 3.05), arrowprops={"arrowstyle": "->", "color": "#2466a0"})
    ax.scatter(100*cuts[-1], 100*tracking_error[-1], color="#007569")
    ax.annotate(f"Limit {limit.reduction:.2%}", (100*cuts[-1], 100*tracking_error[-1]),
                xytext=(-8, -2), textcoords="offset points", ha="right", va="center")
    ax.set(xlabel="Required reduction (%)", ylabel="Annual tracking error (%)",
           xlim=(0, 22), ylim=(2.25, 3.85), xticks=[0, 5, 10, 15, 20])
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()
    ```

Why does the curve start above zero? The benchmark holds 30% in asset 3
and the portfolio must hold 20%. Even at a zero requested cut, the closest
allocation is **32%, 48%, 20%**, with tracking error of 2.41%. It already
reduces the score by 10.94%. Beyond that point, every tighter cap forces
more weight into the most volatile asset. Tracking error reaches 3.61%
at the boundary.

For a penalty on deviations from a target, see [sector exposures and carry](../api/bond.md#sector-risk).
For the optimization method, see [repeated solves](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/portfolio_optimization.ipynb#solver-reuse).
[Chapter 11](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/11abc_tracking_error_objectives_and_optimization.ipynb)
applies tracking error to a larger portfolio.

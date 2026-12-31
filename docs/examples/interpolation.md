# How accurately can we locate a crossing between samples?

Suppose a sensor reports 0, 1, 4, 9 and 16 at settings 0 through 4.
Which setting gives a reading of 2? The answer lies between 1 and 2.
A straight line between those observations crosses 2 at **1.3333**.

The readings come from `y = x²`, so we can compare the estimate with
the exact answer, **√2 ≈ 1.4142**. What happens if we fit a curve instead?

![The fitted curves pass through the same observations but cross the target at different settings. The error falls as the grid becomes finer.](../assets/examples/interpolation-crossing.png)

## Fit the curve, then locate its root

Set `p=1` to fit a natural cubic spline that passes through every sample.
For each curve, subtract 2 and use bisection on the same interval. The
function changes sign across that interval. Each step retains the half
that brackets a root.

```python
import numpy as np
from quanttoolbox.config import BisectionConfig
from quanttoolbox.optim.bisection import bisection
from quanttoolbox.spline.spline import evaluate_spline, fit_smoothing_spline

def crossings(n):
    x = np.linspace(0, 4, n)
    y = x**2
    spline = fit_smoothing_spline(x, y, p=1)
    cfg = BisectionConfig(tol=1e-12)
    linear = bisection(lambda z: np.interp(z, x, y) - 2, 1, 2, config=cfg)
    cubic = bisection(lambda z: evaluate_spline(spline, z).item() - 2, 1, 2, config=cfg)
    return linear, cubic

sizes = [5, 9, 17, 33]
estimates = np.array([crossings(n) for n in sizes])
errors = np.abs(estimates - np.sqrt(2))
print(estimates.round(6))
np.testing.assert_allclose(estimates[0, 0], 4/3, atol=1e-10, rtol=0)
```

??? example "Plot the crossing and the error at each grid size"

    ```python
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    knots = np.arange(5.)
    curve = fit_smoothing_spline(knots, knots**2, p=1)
    z = np.linspace(1, 2, 301)
    a.plot(z, z**2, "--", color="#556474", label="Exact curve")
    a.axhline(2, color="#89939e", lw=1)
    for i, (name, values, color) in enumerate([
        ("Linear", np.interp(z, knots, knots**2), "#be5328"),
        ("Cubic", evaluate_spline(curve, z), "#007569"),
    ]):
        a.plot(z, values, color=color, label=name)
        a.scatter(estimates[0, i], 2, color=color, zorder=4)
        b.semilogy(range(len(sizes)), errors[:, i], "o-", color=color, label=name)
    a.scatter([1, 2], [1, 4], color="#243847", zorder=5)
    a.set(title="Where does the reading reach 2?", xlabel="Setting", ylabel="Reading")
    b.set(title="Error in the estimated setting", xlabel="Number of samples",
          ylabel="Absolute error", xticks=range(len(sizes)), xticklabels=sizes)
    for ax in (a, b):
        ax.legend(frameon=False)
        ax.grid(alpha=.15)
        ax.spines[["top", "right"]].set_visible(False)
    plt.show()
    ```

With five samples, the cubic estimate is **1.4213**. Its error is about
0.0071 even though the bisection tolerance is only `1e-12`. Bisection has
located the crossing of the fitted curve very precisely. The remaining
error comes from the fit.

The natural spline forces zero curvature at the two endpoints, whereas
the quadratic has curvature 2 everywhere. Adding samples reduces the effect
of those boundary conditions here. For another example of a bracketed
root, see [internal rates of return](appraisal.md).

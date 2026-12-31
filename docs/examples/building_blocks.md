# How small should a difference step be?

## Estimate a slope

The slope of `f(x) = x²` at `x = 2` is **4**. To estimate it, move a
distance `h` to the right and divide the change in the function by `h`.

```python
from quanttoolbox.maths.numerical_diff import numerical_gradient

def square(x):
    return x[0] ** 2

for h in (1, 0.1, 0.01):
    slope = numerical_gradient(square, [2.0], dh=h / 2)
    print(f"Step {h:g} gives a slope of {slope[0]:.2f}")
```

The estimates are **5**, **4.1** and **4.01**. Here `dh` is a relative
step, so at `x = 2` we pass `h / 2` to move by `h`. Does a smaller step
always improve the answer?

## Numerical gradient and Hessian

With several inputs, the gradient gives one slope per input. The Hessian
records how those slopes change. Sum `3x² + 6x + 7 + log(x)` over ten inputs.
Each slope is `6x + 6 + 1/x` and each diagonal entry of the Hessian is
`6 − 1/x²`. The cross derivatives vanish because each term depends on
only one input.

```python
import numpy as np
from quanttoolbox.maths.numerical_diff import numerical_hessian


def fun_sum(x):
    return np.sum(3 * x**2 + 6 * x + 7 + np.log(x))


def grad_analytical(x):
    return 6 * x + 6 + 1 / x


x0 = np.arange(1, 11, dtype=float)
g_numerical = numerical_gradient(fun_sum, x0, method="forward")
g_true = grad_analytical(x0)
print("max abs error:", np.max(np.abs(g_true - g_numerical)))
```

The default forward step gives a maximum absolute gradient error around
`1e-5` here. Compute the error in the curvature separately.

```python
h_numerical = numerical_hessian(fun_sum, x0)
h_true = np.diag(6 - 1 / x0**2)
print("Hessian max absolute error:", np.max(np.abs(h_true - h_numerical)))
assert np.allclose(g_numerical, g_true, rtol=1e-5, atol=1e-5)
assert np.allclose(h_numerical, h_true, rtol=1e-3, atol=1e-3)
```

## Smaller steps eventually make derivatives worse

Sweep the relative step `dh` rather than selecting one value. Each curve is
the largest absolute discrepancy from the analytical derivative above.
The gradient and Hessian have different units, so compare methods within
each panel rather than their heights across panels.

![Gradient and Hessian errors over a range of finite-difference steps](../assets/examples/finite-difference-error.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
    import matplotlib.pyplot as plt

    steps = np.logspace(-10, -1, 70)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method, color in [("forward", "#2466a0"), ("central", "#007569")]:
        errors = [
            np.max(np.abs(numerical_gradient(fun_sum, x0, dh=h, method=method) - g_true)) for h in steps
        ]
        axes[0].loglog(steps, errors, color=color, label=method.capitalize())
    h_errors = [np.max(np.abs(numerical_hessian(fun_sum, x0, dh=h) - h_true)) for h in steps]
    axes[1].loglog(steps, h_errors, color="#be5328", label="Numerical Hessian")
    axes[0].set(title="Gradient: central differences reduce truncation error")
    axes[1].set(title="Hessian: cancellation is more severe")
    for ax in axes:
        ax.set(xlabel="Relative finite-difference step dh", ylabel="Maximum absolute error")
        ax.grid(which="both", alpha=0.15)
        ax.legend(fontsize=9)
    plt.show()
    ```

At large steps (right), truncation error dominates. At tiny steps (left),
subtracting nearly equal floating-point values amplifies rounding error.
The lowest part of each curve is the useful region for this function and
scale. The best step depends on both. All perturbed logarithm arguments remain positive.

For the derivation and a comparison with SciPy, see
[numerical differentiation](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/numerical_methods.ipynb#numerical-differentiation).

<a id="other-numerical-identities"></a>
<a id="bisection-root-finding"></a>
<a id="explicit-implicit-linear-constraint-conversion"></a>
<a id="convert-between-explicit-and-implicit-linear-constraints"></a>
<a id="vecvechxpnd"></a>

For another source of approximation error, see
[interpolation and bisection](interpolation.md). The examples on
[linear constraints](projections.md#linear-equality-constraints) and
[matrix storage](matrix/reshape1.py) illustrate how to represent the variables.

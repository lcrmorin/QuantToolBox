# `quanttoolbox.maths`

## `maths.numerical_diff`

!!! info "Python alternatives"
    [`numdifftools`](https://github.com/pbrod/numdifftools) offers adaptive steps and Richardson extrapolation. This module uses magnitude-scaled finite differences and supplies the derivatives used by the package's estimators. Compare accuracy for the function and scale at hand before changing methods.

::: quanttoolbox.maths.numerical_diff

### Examples

??? example "Numerical gradient and Hessian vs. analytical, near a small coordinate — maths/hess2.py"
    ```python
    --8<-- "examples/maths/hess2.py"
    ```

??? example "Numerical gradient of a two-variable scalar function — maths/grad2.py"
    ```python
    --8<-- "examples/maths/grad2.py"
    ```

??? example "Numerical gradient of an elementwise function via a sum trick — maths/grad3.py"
    ```python
    --8<-- "examples/maths/grad3.py"
    ```

??? example "Numerical gradient, same elementwise-sum trick as grad3 — maths/grad4.py"
    ```python
    --8<-- "examples/maths/grad4.py"
    ```

??? example "Numerical gradient, scalar vs. explicit-sum function forms — maths/grad5.py"
    ```python
    --8<-- "examples/maths/grad5.py"
    ```

## `maths.simulation`

!!! info "Python alternatives"
    `pandas.DataFrame.ewm()` provides a broader EWMA interface, but its `alpha`, `span`, and `halflife` parameters differ from `compute_ewma`'s rate `lambda_` and time step `dt`. Matching the conventions requires an explicit conversion. The Riccati and Lyapunov functions already call SciPy; GBM simulation remains a small NumPy implementation.

::: quanttoolbox.maths.simulation

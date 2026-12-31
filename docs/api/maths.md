# `quanttoolbox.maths`

## `maths.numerical_diff`

Use a gradient for a scalar output and a Jacobian for a vector output.
The perturbation in coordinate `i` has magnitude
`dh * max(abs(x0[i]), 0.01)` and follows the sign of that coordinate,
with a positive step at zero. Compare [derivative errors at different
step sizes](../examples/building_blocks.md#smaller-steps-eventually-make-derivatives-worse).

::: quanttoolbox.maths.numerical_diff

<a id="examples"></a>

### Finite differences

??? example "Finite differences for a coupled function — maths/grad2.py"
    ```python
    --8<-- "examples/maths/grad2.py"
    ```

??? example "Differentiating a separable exponential — maths/grad3.py"
    ```python
    --8<-- "examples/maths/grad3.py"
    ```

??? example "Checking a product-rule derivative — maths/grad4.py"
    ```python
    --8<-- "examples/maths/grad4.py"
    ```

??? example "Equivalent formulas, equivalent gradients — maths/grad5.py"
    ```python
    --8<-- "examples/maths/grad5.py"
    ```

??? example "Curvature and mixed derivatives — maths/hess2.py"
    ```python
    --8<-- "examples/maths/hess2.py"
    ```

## `maths.simulation`

`compute_ewma` takes prices, rates `lambda_mu` and `lambda_sigma` and
a time step `dt` in years. The previous mean or variance receives weight
`1 - rate * dt`. By default volatility starts at its full-sample estimate.
For a live signal, supply an annualized `initial_volatility` known at the
start. See [matching the EWMA recursion](../library_interoperability.md#ewma-distinguish-historical-initialization-from-a-causal-estimate).

::: quanttoolbox.maths.simulation

# `quanttoolbox.svm`

## `svm.svm`

Use the [`sklearn` extra](../index.md#installation) for the two linear fits.
Both expect finite observations in rows and features in columns. Scale
the columns before fitting if needed. Reaching the iteration limit without
convergence raises `RuntimeError`.

- [Classification](../examples/svm.md#classification) uses `svm_classification`
  with both labels −1 and +1. It fits a soft-margin hinge-loss classifier
  with `SVC` and returns the intercept, slopes, hinge slacks and dual
  coefficients. The support indices include coefficients at the box bound.
- [Regression](../examples/svm.md#regression) uses `svm_regression` with
  a numeric response. It fits a linear `SVR` and returns the intercept,
  slopes, per-row slacks and signed dual coefficients. `epsilon` sets the
  half-width of the tolerance band in response units.

<a id="margin-width"></a>

### Reading the classification margin

For nonzero slopes, `SVMClassificationResult.margin` is the **squared**
geometric half-margin, `1 / (beta @ beta)`. The distance from the decision
boundary to either supporting plane is `sqrt(result.margin)`. The full
distance between those planes is twice that value.

The explicit primal and dual functions expose quadratic programs for hard
margins, squared hinge loss and alternative regression losses. The dual
classification function reports the free support observations used to
estimate the intercept.

::: quanttoolbox.svm.svm

<a id="examples"></a>

### Classification objectives

??? example "The dual hard-margin classifier — svm/svm2.py"
    ```python
    --8<-- "examples/svm/svm2.py"
    ```

??? example "Soft margins and hinge penalties — svm/svm3.py"
    ```python
    --8<-- "examples/svm/svm3.py"
    ```

??? example "The dual soft-margin classifier — svm/svm4.py"
    ```python
    --8<-- "examples/svm/svm4.py"
    ```

??? example "Hard and soft margin examples — svm/svm5.py"
    ```python
    --8<-- "examples/svm/svm5.py"
    ```

### Regression objectives

??? example "Loss functions in SVM regression — svm/svm6.py"
    ```python
    --8<-- "examples/svm/svm6.py"
    ```

??? example "Dual formulations of regression losses — svm/svm7.py"
    ```python
    --8<-- "examples/svm/svm7.py"
    ```

??? example "A larger simulated regression comparison — svm/svm8.py"
    ```python
    --8<-- "examples/svm/svm8.py"
    ```

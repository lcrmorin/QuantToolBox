# `quanttoolbox.svm`

`svm_regression` fits a linear epsilon-insensitive model with sklearn's SVR.
It returns coefficients, per-row slacks and signed dual coefficients, with no
automatic feature scaling. Least-squares SVM remains a separate teaching objective.
Compare the [classification margin](../examples/svm.md#classification) with the
[regression tolerance band](../examples/svm.md#regression).

!!! info "General classification and teaching formulations"
    Use `svm_classification` for ordinary linear soft-margin hinge-loss
    classification. Follow the [development installation](../index.md#installation)
    with the `sklearn` extra; this API is not in the older PyPI release. It delegates to
    scikit-learn's `SVC`, accepts labels -1/+1, and returns coefficients,
    hinge slacks and dual information in toolbox units. Its support-vector
    indices include coefficients at the box bound. Iteration exhaustion
    raises an error. The named primal/dual APIs retain their QP formulations
    for teaching, hard margins, squared hinge loss and regression. Those
    cases have not been migrated, and the existing functions do not expose
    arbitrary additional constraints as public arguments.

## `svm.svm`

::: quanttoolbox.svm.svm

### Examples

??? example "Hard- and soft-margin SVM classification, dual formulation — svm/svm5.py"
    ```python
    --8<-- "examples/svm/svm5.py"
    ```

??? example "Hard-margin SVM classification, dual formulation — svm/svm2.py"
    ```python
    --8<-- "examples/svm/svm2.py"
    ```

??? example "OLS, LAD, quantile, and SVM regression compared — svm/svm6.py"
    ```python
    --8<-- "examples/svm/svm6.py"
    ```

??? example "OLS/SVM-LS and quantile/SVM-epsilon regression on synthetic data — svm/svm8.py"
    ```python
    --8<-- "examples/svm/svm8.py"
    ```

??? example "Soft-margin SVM classification, dual formulation — svm/svm4.py"
    ```python
    --8<-- "examples/svm/svm4.py"
    ```

??? example "Soft-margin SVM classification, primal formulation — svm/svm3.py"
    ```python
    --8<-- "examples/svm/svm3.py"
    ```

??? example "SVM regression, dual formulation, vs. the primal result — svm/svm7.py"
    ```python
    --8<-- "examples/svm/svm7.py"
    ```

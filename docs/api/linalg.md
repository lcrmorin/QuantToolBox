# `quanttoolbox.linalg`

## `linalg.special_matrices`

`vec` stacks columns and `vecr` stacks rows. The commutation matrix maps
`vec(A)` to `vec(A.T)`. For a symmetric matrix, elimination extracts a
triangle and duplication restores the full vector.

The statsmodels elimination and duplication matrices use column order.
Pair them with `vech(A, method=2)` and `xpnd(v, method=2)`. Both helpers
default to row order, so use the same setting when packing and unpacking.

::: quanttoolbox.linalg.special_matrices

<a id="examples"></a>

### Matrix identities and storage order

??? example "Vectorization matrix identities — matrix/matrix2.py"
    ```python
    --8<-- "examples/matrix/matrix2.py"
    ```

??? example "Reshaping and symmetric reconstruction — matrix/reshape1.py"
    ```python
    --8<-- "examples/matrix/reshape1.py"
    ```

For applications, see [principal components](stats.md#principal-components),
[equality constraints](optim.md#linear-equality-constraints) and
[portfolio weights after a forecast](portfolio.md#forecast-weights).

## `linalg.rank_reduction`

Reduce redundant equality rows while checking their consistency.

::: quanttoolbox.linalg.rank_reduction

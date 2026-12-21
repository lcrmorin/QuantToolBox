"""Matrix packing, reshaping, and commutation, duplication, and elimination.

``vec`` flattens by columns (Fortran order); ``vecr`` flattens by rows
(C order). Vectors are one-dimensional NumPy arrays.

Commutation, duplication, and elimination matrices use the statsmodels
constructors and column-wise half-vectorization, ``vech(..., method=2)``.
The default ``vech`` and ``xpnd`` convention is row-wise.
"""

from __future__ import annotations

from operator import index

import numpy as np
from statsmodels.tsa.tsatools import commutation_matrix as _commutation_matrix
from statsmodels.tsa.tsatools import duplication_matrix as _duplication_matrix
from statsmodels.tsa.tsatools import elimination_matrix as _elimination_matrix


def vec(x: np.ndarray) -> np.ndarray:
    """Column-major ("Fortran order") flatten of a matrix."""
    return np.asarray(x).flatten(order="F")


def vecr(x: np.ndarray) -> np.ndarray:
    """Row-major ("C order") flatten of a matrix."""
    return np.asarray(x).flatten(order="C")


def vech(a: np.ndarray, method: int | str = 1) -> np.ndarray:
    """Half-vectorization: stack the lower triangle of a square matrix.

    method=1 (default) or 'r': row-wise ordering.
    method=2 or 'c': column-wise ordering.
    """
    if isinstance(method, str):
        method = 1 if method == "r" else 2

    a = np.asarray(a)
    r, c = a.shape
    if r != c:
        raise ValueError("vech: matrix not square")

    if method == 1:
        at = a.T
        mask = np.triu(np.ones((r, r), dtype=bool))
        return at.flatten(order="F")[mask.flatten(order="F")]
    else:
        return np.concatenate([a[i:r, i] for i in range(r)])


def xpnd(v: np.ndarray, method: int | str = 1) -> np.ndarray:
    """Inverse of vech: expand a half-vectorized vector back to a symmetric matrix.

    method=1 (default) or 'r': row-wise ordering.
    method=2 or 'c': column-wise ordering.
    """
    if isinstance(method, str):
        method = 1 if method == "r" else 2

    v = np.asarray(v).flatten()
    p = v.shape[0]
    n_float = (-1 + np.sqrt(1 + 8 * p)) / 2
    n = round(n_float)
    if abs(n_float - n) > 1e-4:
        raise ValueError("xpnd: the vector does not have the right dimension")

    a = np.zeros((n, n))

    if method == 1:
        for i in range(1, n + 1):
            start = i * (i - 1) // 2
            end = i * (i + 1) // 2
            x = v[start:end]
            a[i - 1, 0:i] = x
            a[0:i, i - 1] = x
    else:
        j = 0
        for i in range(n):
            length = n - i
            x = v[j : j + length]
            a[i:n, i] = x
            a[i, i:n] = x
            j += length

    return a


def _matrix_dimension(value: int) -> int:
    """Accept integer sizes, including zero, without truncating floats."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("matrix dimensions must be non-negative integers")
    try:
        size = index(value)
    except TypeError as exc:
        raise ValueError("matrix dimensions must be non-negative integers") from exc
    if size < 0:
        raise ValueError("matrix dimensions must be non-negative integers")
    return size


def commutation_matrix(m: int, n: int) -> np.ndarray:
    """Commutation matrix K_(m,n) such that K @ vec(A) == vec(A.T) for an m x n A."""
    return _commutation_matrix(_matrix_dimension(m), _matrix_dimension(n))


def duplication_matrix(m: int) -> np.ndarray:
    """D_m satisfying ``D @ vech(A, method=2) == vec(A)`` for symmetric A."""
    m = _matrix_dimension(m)
    return _duplication_matrix(m) if m else np.zeros((0, 0))


def elimination_matrix(m: int) -> np.ndarray:
    """L_m satisfying ``L @ vec(A) == vech(A, method=2)`` for square A."""
    return _elimination_matrix(_matrix_dimension(m))


def reshapec(v: np.ndarray, n: int, m: int) -> np.ndarray:
    """Reshape (and recycle/truncate as needed) a vector into an n x m matrix,
    column-major.
    """
    v = vec(np.asarray(v))
    r = v.shape[0]
    nm = n * m
    if r > nm:
        v = v[:nm]
    elif r < nm:
        nc = int(np.ceil(nm / r))
        v = np.tile(v, nc)[:nm]
    return v.reshape((n, m), order="F")


def reshaper(v: np.ndarray, n: int, m: int) -> np.ndarray:
    """Reshape (and recycle/truncate as needed) a vector into an n x m matrix,
    row-major.
    """
    v = vecr(np.asarray(v))
    r = v.shape[0]
    nm = n * m
    if r > nm:
        v = v[:nm]
    elif r < nm:
        nc = int(np.ceil(nm / r))
        v = np.tile(v, nc)[:nm]
    return v.reshape((n, m), order="C")


def diagrv(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return a copy of x with its diagonal replaced by v."""
    y = np.array(x, copy=True, dtype=float)
    np.fill_diagonal(y, v)
    return y


def lowmat(x: np.ndarray, v: float = 0.0) -> np.ndarray:
    """Return the lower-triangular part of x (including diagonal), with the
    strictly-upper part filled with v.
    """
    x = np.asarray(x)
    r, c = x.shape
    return np.tril(x) + np.triu(np.full((r, c), v), 1)


def upmat(x: np.ndarray, v: float = 0.0) -> np.ndarray:
    """Return the upper-triangular part of x (including diagonal), with the
    strictly-lower part filled with v.
    """
    x = np.asarray(x)
    r, c = x.shape
    return np.triu(x) + np.tril(np.full((r, c), v), -1)


def design(v: np.ndarray) -> np.ndarray:
    """Build a 0/1 design (indicator) matrix from a vector of category indices.

    v[i] (1-indexed category, values <= 0 produce an all-zero row) selects
    the column that gets a 1 in row i.
    """
    v = np.asarray(v).flatten()
    n = v.shape[0]
    v_rounded = np.round(v).astype(int)
    m = int(v_rounded.max())
    x = np.zeros((n, m))
    for i in range(n):
        if v_rounded[i] > 0:
            x[i, v_rounded[i] - 1] = 1.0
    return x

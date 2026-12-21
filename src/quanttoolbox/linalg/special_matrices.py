"""Special matrix operations: vec/vech/xpnd, commutation/duplication/elimination.

Ported from QuantToolBox/matrix/{vec,vech,vecr,xpnd,commutation_matrix,
duplication_matrix,elimination_matrix,reshapec,reshaper,diagrv,lowmat,
upmat,design}.m

Key translation notes (apply throughout this module and beyond):

- MATLAB is column-major; NumPy defaults to row-major (C order). The
  original ``vec(X)`` (column-major flatten) is ``X.flatten(order="F")``.
  The original ``vecr(X)`` (row-major flatten, called "vec by rows" in the
  MATLAB code) is simply ``X.flatten(order="C")`` -- no special casing
  needed, it's NumPy's default.
- MATLAB is 1-indexed with inclusive slice ends; all loop bounds below are
  converted to 0-indexed, exclusive-end Python/NumPy equivalents.
- MATLAB "column vectors" (shape (n,1)) are represented here as flat 1-D
  NumPy arrays (shape (n,)), which is the idiomatic NumPy convention.
  Downstream ports should not assume a trailing singleton dimension.
- Commutation, duplication and elimination matrices delegate to statsmodels.
  These use column-wise half-vectorization, i.e. ``vech(..., method=2)``;
  the toolbox's default row-wise ``vech``/``xpnd`` convention is unchanged.
"""

from __future__ import annotations

from operator import index

import numpy as np
from statsmodels.tsa.tsatools import commutation_matrix as _commutation_matrix
from statsmodels.tsa.tsatools import duplication_matrix as _duplication_matrix
from statsmodels.tsa.tsatools import elimination_matrix as _elimination_matrix


def vec(x: np.ndarray) -> np.ndarray:
    """Column-major ("Fortran order") flatten of a matrix.

    Original: matrix/vec.m
    """
    return np.asarray(x).flatten(order="F")


def vecr(x: np.ndarray) -> np.ndarray:
    """Row-major ("C order") flatten of a matrix.

    Original: matrix/vecr.m -- MATLAB computed this as ``vec(x')``, which
    is algebraically identical to a native row-major flatten of ``x``.
    """
    return np.asarray(x).flatten(order="C")


def vech(a: np.ndarray, method: int | str = 1) -> np.ndarray:
    """Half-vectorization: stack the lower triangle of a square matrix.

    method=1 (default) or 'r': row-wise ordering (matches MATLAB default).
    method=2 or 'c': column-wise ordering (the more common convention
    elsewhere -- e.g. this is what most other vech implementations do).

    Original: matrix/vech.m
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

    method=1 (default) or 'r': row-wise ordering (matches MATLAB default).
    method=2 or 'c': column-wise ordering.

    Original: matrix/xpnd.m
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
    """Commutation matrix K_(m,n) such that K @ vec(A) == vec(A.T) for an m x n A.

    Original: matrix/commutation_matrix.m
    """
    return _commutation_matrix(_matrix_dimension(m), _matrix_dimension(n))


def duplication_matrix(m: int) -> np.ndarray:
    """D_m satisfying ``D @ vech(A, method=2) == vec(A)`` for symmetric A.

    Original: matrix/duplication_matrix.m
    """
    m = _matrix_dimension(m)
    return _duplication_matrix(m) if m else np.zeros((0, 0))


def elimination_matrix(m: int) -> np.ndarray:
    """L_m satisfying ``L @ vec(A) == vech(A, method=2)`` for square A.

    Original: matrix/elimination_matrix.m
    """
    return _elimination_matrix(_matrix_dimension(m))


def reshapec(v: np.ndarray, n: int, m: int) -> np.ndarray:
    """Reshape (and recycle/truncate as needed) a vector into an n x m matrix,
    column-major.

    Original: matrix/reshapec.m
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

    Original: matrix/reshaper.m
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
    """Return a copy of x with its diagonal replaced by v.

    Original: matrix/diagrv.m
    """
    y = np.array(x, copy=True, dtype=float)
    np.fill_diagonal(y, v)
    return y


def lowmat(x: np.ndarray, v: float = 0.0) -> np.ndarray:
    """Return the lower-triangular part of x (including diagonal), with the
    strictly-upper part filled with v.

    Original: matrix/lowmat.m
    """
    x = np.asarray(x)
    r, c = x.shape
    return np.tril(x) + np.triu(np.full((r, c), v), 1)


def upmat(x: np.ndarray, v: float = 0.0) -> np.ndarray:
    """Return the upper-triangular part of x (including diagonal), with the
    strictly-lower part filled with v.

    Original: matrix/upmat.m
    """
    x = np.asarray(x)
    r, c = x.shape
    return np.triu(x) + np.tril(np.full((r, c), v), -1)


def design(v: np.ndarray) -> np.ndarray:
    """Build a 0/1 design (indicator) matrix from a vector of category indices.

    v[i] (1-indexed category, values <= 0 produce an all-zero row) selects
    the column that gets a 1 in row i.

    Original: matrix/design.m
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

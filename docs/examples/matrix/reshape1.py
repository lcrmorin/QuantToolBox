"""Reshaping and symmetric reconstruction.

Learning goal
-------------
Compare row-major and column-major ordering. Half-vectorization discards one triangle,
so expanding a nonsymmetric input cannot recover that input.

The fixed 4-by-4 matrix illustrates both row-wise and column-wise packing
with `vech` and `xpnd`, followed by `reshaper` and `reshapec`.

Try it
------
Compare the two packed orders for a symmetric input with distinct off-diagonal entries.
"""

import numpy as np

from quanttoolbox.linalg.special_matrices import reshapec, reshaper, vec, vech, xpnd

n = 4
col = np.arange(1, n + 1, dtype=float).reshape(-1, 1)
row = (1 + 0.25 * np.arange(n)).reshape(1, -1)
y = col**row
# Full vectorization preserves every entry, including for nonsymmetric input.
np.testing.assert_allclose(reshapec(vec(y), n, n), y)
symmetric = (y + y.T) / 2
np.testing.assert_allclose(xpnd(vech(symmetric)), symmetric)

print("y:")
print(y)

v = vech(y)
print("\nvech(y), row-wise (default):", v)
z = xpnd(v)
print("xpnd(v):")
print(z)

v = vech(y, method="c")
print("\nvech(y), column-wise:", v)
z = xpnd(v, method="c")
print("xpnd(v):")
print(z)

print("\nreshaper(y, 3, 2):")
print(reshaper(y, 3, 2))
print("reshaper(y, 5, 1):")
print(reshaper(y, 5, 1))
print("reshaper(y, 1, 5):")
print(reshaper(y, 1, 5))

print("\nreshapec(y, 3, 2):")
print(reshapec(y, 3, 2))
print("reshapec(y, 5, 1):")
print(reshapec(y, 5, 1))
print("reshapec(y, 1, 5):")
print(reshapec(y, 1, 5))

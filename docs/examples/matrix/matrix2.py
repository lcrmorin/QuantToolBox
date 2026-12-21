"""Vectorization matrix identities.

Learning goal
-------------
Check elimination, duplication, and commutation identities for increasing matrix sizes.
Dimensions connect M-by-M matrices with full and half vectorizations.

Check seven identities involving elimination, duplication, and commutation
matrices for dimensions one through ten. Selection matrices have exact zero
and one entries, but inverse-based expressions can incur rounding error.
Use `np.isclose` and `np.allclose` for the comparisons.

Try it
------
Work through the M=2 case by hand, then inspect the corresponding matrices.
"""

import numpy as np

from quanttoolbox.linalg.special_matrices import (
    commutation_matrix,
    duplication_matrix,
    elimination_matrix,
)

for M in range(1, 11):
    p = M * (M + 1) // 2

    L = elimination_matrix(M)
    D = duplication_matrix(M)
    K = commutation_matrix(M, M)
    K1 = commutation_matrix(M, 1)
    K2 = commutation_matrix(1, M)

    checks = [
        np.allclose(L @ D, np.eye(p)),
        np.allclose(K @ D, D),
        np.array_equal(K1, K2) and np.array_equal(K1, np.eye(M)),
        np.isclose(np.sum(np.diag(K)), M),
        np.isclose(np.sum(np.diag(D.T @ D)), M**2),
        np.allclose(L @ L.T, np.eye(p)),
        np.isclose(np.sum(np.diag(np.linalg.inv(D.T @ D))), M * (M + 3) / 4),
    ]

    verdict = (
        "The propositions are verified" if all(checks) else "The propositions are NOT verified"
    )
    print(f"M={M}: {verdict}")

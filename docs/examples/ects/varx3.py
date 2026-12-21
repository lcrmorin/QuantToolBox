"""OLS as a zero-lag VAR.

Learning goal
-------------
Use a tiny design to check that a VAR with no autoregressive lags reduces to regression.
This is a useful starting point before the larger VARX examples.

Five observations make the coefficient comparison easy to inspect. With
`p=0`, VARX adds no autoregressive lags, so its coefficient estimates should
match OLS on the same regressor matrix.

Try it
------
Compare fitted values and coefficient orientation with OLS.
"""

import numpy as np

from quanttoolbox.econometrics.estimation import ols_estimation
from quanttoolbox.econometrics.var import varx_estimate

y = np.array([2, 3, 1, 7, 5], dtype=float)

x = np.array(
    [
        [1, 3, 2],
        [2, 3, 1],
        [7, 1, 7],
        [5, 3, 1],
        [3, 5, 5],
    ],
    dtype=float,
)

ols_result = ols_estimation(y, np.column_stack([np.ones(5), x]))
print("OLS beta:", np.round(ols_result.beta, 4))

varx_result = varx_estimate(y[:, None], np.column_stack([np.ones(5), x]), p=0, method="ls")
print("\nVARX(p=0) theta:", np.round(varx_result.theta, 4))
print("VARX(p=0) beta:", np.round(varx_result.beta, 4))

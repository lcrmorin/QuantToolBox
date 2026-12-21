"""A spectral fit of a local-level model.

Learning goal
-------------
Estimate observation and state noise from a short historical series. Whittle likelihood
is a frequency-domain approximation; estimated scales are not exact truths.

The 71-observation Purse series follows Harvey (1990), *Forecasting,
Structural Time Series and the Kalman Filter*, pages 89–90.
`whittle_local_level` uses BFGS to estimate the local-level model's noise
parameters from its spectral density.

Try it
------
Compare with the time-domain estimates in kalman1c.py.
"""

import numpy as np

from quanttoolbox.econometrics.whittle import whittle_local_level

y = np.array(
    [
        10,
        15,
        10,
        10,
        12,
        10,
        7,
        17,
        10,
        14,
        8,
        17,
        14,
        18,
        3,
        9,
        11,
        10,
        6,
        12,
        14,
        10,
        25,
        29,
        33,
        33,
        12,
        19,
        16,
        19,
        19,
        12,
        34,
        15,
        36,
        29,
        26,
        21,
        17,
        19,
        13,
        20,
        24,
        12,
        6,
        14,
        6,
        12,
        9,
        11,
        17,
        12,
        8,
        14,
        14,
        12,
        5,
        8,
        10,
        3,
        16,
        8,
        8,
        7,
        12,
        6,
        10,
        8,
        10,
        5,
        7,
    ],
    dtype=float,
)

sv = np.array([3.0, 1.0])

result = whittle_local_level(y, sv)

print("theta (sigma_epsilon, sigma_eta):", np.round(result.theta, 4))
print("stderr:", np.round(result.stderr, 4))
print("sum log-likelihood:", round(result.sum_log_l, 4))

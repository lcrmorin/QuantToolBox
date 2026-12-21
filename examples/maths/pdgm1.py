"""FFT coefficients and spectral scaling.

Learning goal
-------------
Trace a four-observation series into its periodogram. The scaled and unscaled versions
differ by a constant normalization, not by frequency content.

For a four-observation series, `scaling=False` returns the raw periodogram;
`scaling=True` divides it by `2*pi`.

Try it
------
Multiply the observations by two and check that spectral power grows fourfold.
"""

import numpy as np

from quanttoolbox.econometrics.whittle import periodogram

y = np.array([0.1, 0.3, 0.4, 0.5])

lam, f, i1 = periodogram(y, scaling=False)
_, _, i2 = periodogram(y, scaling=True)

print("FFT coefficients:")
print(f)

print("\nlambda, unscaled periodogram, scaled periodogram:")
print(np.round(np.column_stack([lam, i1, i2]), 10))

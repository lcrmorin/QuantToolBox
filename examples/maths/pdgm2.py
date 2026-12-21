"""Periodogram frequency resolution.

Learning goal
-------------
Repeat the FFT calculation on eight observations. Read frequencies in radians per
observation and distinguish the FFT coefficients from their squared magnitudes.

Repeat the periodogram scaling comparison from `pdgm1.py` with eight
observations.

Try it
------
Compare the frequency spacing with pdgm1.py before changing the observations.
"""

import numpy as np

from quanttoolbox.econometrics.whittle import periodogram

y = np.array([0.01, -0.3, 1.4, 1.5, -0.7, 0.3, 0.1, 0.0])

lam, f, i1 = periodogram(y, scaling=False)
_, _, i2 = periodogram(y, scaling=True)

print("FFT coefficients:")
print(f)

print("\nlambda, unscaled periodogram, scaled periodogram:")
print(np.round(np.column_stack([lam, i1, i2]), 10))

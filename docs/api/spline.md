# `quanttoolbox.spline`

## `spline.spline`

Supply strictly increasing knots and positive weights. The fit normalizes
weights to mean one. At `p=0` the fit is a least-squares line. At `p=1`
the natural cubic spline interpolates the data. For intermediate settings
the smoothing penalty is `lambda = (1-p)/p`. A residual budget `s` in
another spline interface has a different meaning.

Two knots give a line. Three or four knots use a small explicit system
for smoothing. Outside the knot range, extrapolation is linear. Use the
same fitted coefficients for derivatives, integration and inversion.
Compare [linear interpolation and a cubic spline](../examples/interpolation.md)
at the same target value.

## Cumulative and interval integrals

`evaluate_spline(fit, x, order=-1)` measures signed area from the first
knot to each point in `x`. To integrate over a specific interval, pass
the upper limits in the first row and the lower limits in the second.
The toolbox integrates each interval directly with SciPy's `PPoly` and
adds the area under the linear extensions beyond the knots.

```python
import numpy as np
from quanttoolbox.spline.spline import evaluate_spline, fit_smoothing_spline, integrate_spline

fit = fit_smoothing_spline(np.arange(3.0), np.ones(3), p=1)
evaluate_spline(fit, np.array([0.0, 1.5, 2.0]), order=-1)  # [0, 1.5, 2]
limits = np.array([[2.0, 0.0], [0.0, 2.0]])
integrate_spline(fit, limits)  # [2, -2]
```

::: quanttoolbox.spline.spline

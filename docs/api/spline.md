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

::: quanttoolbox.spline.spline

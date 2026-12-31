# `quanttoolbox.spline`

!!! info "Python alternatives"
    The fitting routine uses SciPy's natural `CubicSpline` and `make_smoothing_spline`,
    with mean-one weights and `lambda=(1-p)/p`. The linear endpoint and small
    two-to-four-knot cases remain explicit. The coefficient object, linear
    extrapolation, derivatives, integration and inversion keep their toolbox
    conventions. The residual-budget parameter `s` of other spline APIs is not `p`.

Compare [linear interpolation and a cubic spline](../examples/interpolation.md)
at the same target value.

## `spline.spline`

::: quanttoolbox.spline.spline

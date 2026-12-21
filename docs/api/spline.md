# `quanttoolbox.spline`

!!! info "Python alternatives"
    SciPy provides `CubicSpline` for interpolation and `UnivariateSpline` or `make_smoothing_spline` for smoothing. The toolbox's `p` in `[0, 1]` is a different convention from SciPy's residual-budget `s` or regularization penalty; values cannot be copied between these interfaces. Keep the toolbox API when its `p` convention is needed.

## `spline.spline`

::: quanttoolbox.spline.spline

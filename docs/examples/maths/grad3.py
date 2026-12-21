"""Differentiating a separable exponential.

Learning goal
-------------
Each output depends on one coordinate, so differentiating their sum gives the coordinate
derivatives. This shortcut does not construct a general vector-valued Jacobian.

For `f(x_i) = x_i**2 * exp(x_i**2 / 3)`, sum the independent terms before
calling `numerical_gradient`, which requires a scalar objective. Each
component of the sum's gradient equals the derivative of its corresponding
term. Use `numerical_jacobian` for a general vector-valued function.

Try it
------
Increase the coordinates and observe how curvature affects finite-difference error.
"""

import numpy as np

from quanttoolbox.maths.numerical_diff import numerical_gradient


def fun_elementwise(x):
    return x**2 * np.exp(x**2 / 3)


def fun_sum(x):
    return np.sum(fun_elementwise(x))


def grad_analytical(x):
    return 2 * x * np.exp(x**2 / 3) + x**2 * (2 * x / 3) * np.exp(x**2 / 3)


x0 = np.array([2.5, 3.0, 3.5])
g = grad_analytical(x0)

g1 = numerical_gradient(fun_sum, x0)
print("Forward difference (numerical, analytical, |diff|):")
print(np.column_stack([g1, g, np.abs(g - g1)]))
print("d =", np.max(np.abs(g - g1)))

g1 = numerical_gradient(fun_sum, x0, method="central")
print("Central difference (numerical, analytical, |diff|):")
print(np.column_stack([g1, g, np.abs(g - g1)]))
print("d =", np.max(np.abs(g - g1)))

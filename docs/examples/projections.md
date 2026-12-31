# How does a penalty differ from a hard limit?

Start at `v = (1.4, 0.8)`. A **projection** finds the closest point
whose norm is at most 1. A **penalty** trades distance from the starting
point against the size of the norm. What happens when we set the penalty
coefficient to 1 as well?

![For each norm the blue projection sits on the boundary of the shaded region. The orange point minimizes the penalized objective.](../assets/examples/norm-projections.png)

## Compare three constraints

The L1 limit caps the sum of absolute coordinates, the L2 limit caps
distance from the origin, and the maximum norm caps each coordinate
separately. For each norm the penalized objective is
`0.5 * sum((x - v)**2) + penalty * norm(x)`.

```python
import numpy as np
from quanttoolbox.optim.projection import projection_l1, projection_l2, projection_linfinity
from quanttoolbox.optim.proximal import soft_thresholding, proximal_l2, proximal_linfinity

v = np.array([1.4, 0.8])
radius, penalty = 1., 1.
methods = [
    ("L1", 1, projection_l1, soft_thresholding),
    ("L2", 2, projection_l2, proximal_l2),
    ("Maximum", np.inf, projection_linfinity, proximal_linfinity),
]

for name, order, project, prox in methods:
    constrained = project(v, radius)
    penalized = prox(v, penalty)
    print(name, constrained.round(3), penalized.round(3))
    assert np.linalg.norm(constrained, ord=order) <= radius + 1e-12
```

??? example "Plot the feasible regions and both solutions"

    ```python
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.7), layout="constrained")
    angles = np.linspace(0, 2*np.pi, 401)
    rays = np.array([np.cos(angles), np.sin(angles)])
    for ax, (name, order, project, prox) in zip(axes, methods, strict=True):
        boundary = radius * rays / np.linalg.norm(rays, ord=order, axis=0)
        ax.fill(*boundary, facecolor="#e2f1ed", edgecolor="#007569")
        ax.axhline(0, lw=.7, color="#93a2ac")
        ax.axvline(0, lw=.7, color="#93a2ac")
        point = project(v, radius)
        ax.plot(*np.column_stack([v, point]), "--", color="#647485", lw=1.2)
        ax.scatter(*v, marker="x", color="#243847", label="Start")
        ax.scatter(*point, color="#2466a0", label="Projection", zorder=3)
        ax.scatter(*prox(v, penalty), marker="D", color="#be5328", label="Penalty", zorder=3)
        ax.set(title=f"{name} norm", aspect="equal", xlim=(-1.2, 1.7), ylim=(-1.2, 1.2),
               xlabel="First coordinate", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Second coordinate")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.27), ncols=3, frameon=False)
    plt.show()
    ```

For L1, the projection subtracts 0.6 from both coordinates, leaving
**(0.8, 0.2)**. Soft thresholding subtracts 1 from each positive
coordinate and stops at zero, leaving **(0.4, 0)**. The points depend on
different inputs. A portfolio manager with a [fixed trading budget](mean_variance.md#turnover)
can impose that limit directly.

## Linear equality constraints

An equality can also reduce the number of variables. Fix the first
coordinate of an eight-dimensional vector at 1. The constraint `C @ x = c`
leaves seven free coordinates in `x = R @ u + offset`.

```python
from quanttoolbox.optim.bisection import explicit_to_implicit, implicit_to_explicit

C = np.eye(1, 8)
c = np.array([1.])
R, offset = explicit_to_implicit(C, c)
x = R @ np.arange(7.) + offset
C2, c2 = implicit_to_explicit(R, offset)
np.testing.assert_allclose(C @ x, c)
np.testing.assert_allclose(C2 @ x, c2)
```

Different bases can describe the same set of points. Compare the residuals
in the two equations to check that the reconstructed vector satisfies both.

# How does a penalty differ from a hard limit?

Start at `v = (1.4, 0.8)`. A **projection** finds the closest point in
Euclidean distance among all points that satisfy a hard limit. A **penalty**
charges for size and lets the solution trade that cost against distance
from `v`. What happens when we use 1 for both the limit and the penalty
coefficient?

## Compare three constraints

- **L1** limits the sum of absolute coordinates to 1.
- **L2** limits the Euclidean distance from the origin to 1.
- **Maximum norm** limits the absolute value of each coordinate to 1.

For each norm, compare the projection with the point that minimizes
`0.5 * sum((x - v)**2) + penalty * norm(x)`.

![For each norm the blue projection sits on the boundary of the shaded region. The orange point minimizes the penalized objective.](../assets/examples/norm-projections.png)

In the L1 panel, the projection subtracts 0.6 from both coordinates.
The result **(0.8, 0.2)** uses the full budget of 1. The penalty shrinks
each positive coordinate by 1, stopping at zero. That gives **(0.4, 0)**
and uses only 0.4. Setting the penalty to 1 does not enforce a budget of 1.
For a [fixed trading budget](mean_variance.md#turnover), impose the limit directly.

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

<a id="linear-equality-constraints"></a>

For a constraint that fixes one coordinate, see [linear equality constraints](../api/optim.md#linear-equality-constraints).

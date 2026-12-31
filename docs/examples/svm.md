# Which points determine the SVM boundary?

Fit a straight boundary to 15 points in two classes, labeled −1 and +1.
Only three observations touch the margin. What changes if we move a
single point across the boundary?

## Start with perfectly separable classes

Use `svm_classification_primal` with `c=None` to request a hard margin.
The two raw features have comparable scales here. Changing the scale of
a feature changes the geometry.

```python
import numpy as np
from quanttoolbox.svm.svm import svm_classification_primal

data = np.array(
    [
        [0.5, 2.5, 1],
        [2.7, 4.2, 1],
        [2.7, 2.0, 1],
        [1.7, 4.2, 1],
        [1.5, 0.7, 1],
        [2.3, 5.3, 1],
        [4.0, 6.9, 1],
        [6.4, 4.5, -1],
        [7.7, 2.2, -1],
        [8.8, 6.0, -1],
        [7.4, 6.5, -1],
        [6.5, 1.7, -1],
        [8.3, 1.3, -1],
        [6.0, 1.3, -1],
        [5.0, 0.5, -1],
    ]
)
y, x = data[:, 2], data[:, 0:2]

result = svm_classification_primal(y, x, c=None)  # c=None -> hard margin
print("beta0:", round(result.beta0, 6))
print("beta:", np.round(result.beta, 6))
print("geometric half-margin:", round(1 / np.linalg.norm(result.beta), 6))

# A signed score of one lies on a margin boundary; above one is beyond it.
scores = result.beta0 + x @ result.beta
signed_scores = y * scores
support_vectors = np.flatnonzero(np.isclose(signed_scores, 1.0, atol=1e-5))
assert np.all(signed_scores >= 1.0 - 1e-5)
assert np.array_equal(np.sign(scores), y)
print("support vector indices:", support_vectors)
```

```text
beta0: 2.415929
beta: [-0.707965  0.247788]
geometric half-margin: 1.3332
support vector indices: [ 2  7 14]
```

Three points lie on the margin boundaries. The others lie beyond the margin
band and have signed scores greater than one. The distance from the decision
line to either margin line is `1 / ||beta||`. The full width is about **2.6664**.
The legacy `result.margin` field returns `1 / (beta @ beta)`, the **square** of
the geometric half-margin, so we calculate the distance explicitly above.

![Decision boundary, margin lines, and three circled support vectors](../assets/examples/svm-geometry.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, color in [(1, "#2466a0"), (-1, "#be5328")]:
        mask = y == label
        ax.scatter(x[mask, 0], x[mask, 1], color=color, label=f"class {label:+d}")
    ax.scatter(
        x[support_vectors, 0],
        x[support_vectors, 1],
        s=150,
        facecolors="none",
        edgecolors="black",
        label="support vectors",
    )
    x1 = np.linspace(0, 10, 200)
    for score, style in [(0, "-"), (-1, "--"), (1, "--")]:
        x2 = (score - result.beta0 - result.beta[0] * x1) / result.beta[1]
        ax.plot(x1, x2, style, color="#007569", label="decision boundary" if score == 0 else None)
    ax.set(
        xlabel="Feature 1",
        ylabel="Feature 2",
        xlim=(0, 10),
        ylim=(0, 8),
        title="Decision boundary and margin lines",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    plt.show()
    ```

## Does a larger penalty correct the moved point?

Move one positive point into the other class's region, then keep that dataset
fixed. Each panel changes only `c`. Circles mark observations inside the
margin or on the wrong side of the boundary. Misclassified points count
toward both totals.

For this ordinary soft-margin problem, use the library-backed
`svm_classification` API and install `quanttoolbox[sklearn]`. Its objective is
`0.5 * (beta @ beta) + c * sum(hinge_slacks)`. Increasing `c` places more
weight on the sum of margin violations.
It uses a free intercept and leaves feature scaling to the caller.

![Soft-margin boundaries on a fixed contaminated dataset for three penalty strengths](../assets/examples/svm-soft-margins.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
    from quanttoolbox.svm.svm import svm_classification

    x_soft = x.copy()
    x_soft[0] = [7.0, 4.0]
    xx, yy = np.meshgrid(np.linspace(0, 10, 180), np.linspace(0, 8, 150))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharex=True, sharey=True)
    for ax, penalty in zip(axes, [0.01, 0.1, 10.0], strict=True):
        soft = svm_classification(y, x_soft, c=penalty)
        signed = y * (soft.beta0 + x_soft @ soft.beta)
        violations = signed < 1 - 1e-5
        errors = signed < 0
        grid_scores = soft.beta0 + soft.beta[0] * xx + soft.beta[1] * yy
        ax.contour(xx, yy, grid_scores, levels=[-1, 0, 1], colors=["0.6", "#007569", "0.6"], linestyles=["--", "-", "--"])
        for label, color in [(1, "#2466a0"), (-1, "#be5328")]:
            mask = y == label
            ax.scatter(x_soft[mask, 0], x_soft[mask, 1], color=color, label=f"class {label:+d}")
        ax.scatter(
            x_soft[violations, 0], x_soft[violations, 1], s=110, facecolors="none", edgecolors="#b33746"
        )
        ax.annotate(
            "moved point", (7, 4), xytext=(5.2, 0.9), fontsize=8, arrowprops={"arrowstyle": "->"}
        )
        ax.set(
            xlabel="Feature 1",
            xlim=(0, 10),
            ylim=(0, 8),
            title=f"C = {penalty:g}  ·  errors {errors.sum()}\nMargin violations {violations.sum()}",
        )
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Feature 2")
    axes[0].legend(fontsize=8, loc="upper left")
    plt.show()
    ```

Increasing `c` from 0.01 to 10 cuts the number of margin violations from
**14 to 1**. The moved point remains misclassified in all three panels.
Correctly classified points can still lie inside the margin when their
signed scores fall between zero and one.

## Change a decision without refitting

Take the left panel's fit and change only the threshold for assigning +1.
The threshold acts on a decision score, whose units depend on the fit.

```python
fixed = svm_classification(y, x_soft, c=.01)
scores = fixed.beta0 + x_soft @ fixed.beta
for threshold in (0, .5):
    predicted = np.where(scores >= threshold, 1, -1)
    print(threshold, np.count_nonzero(predicted == 1))
```

Raising the threshold from 0 to 0.5 reduces the number of positive
predictions from six to four. The coefficients stay fixed. Each panel above
solved a different optimization problem.

The [classification lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/15d_svm_margins_and_duality.ipynb#svm-geometry)
connects these margins to the dual problem. For a continuous response, see
[support-vector regression](svr.md).

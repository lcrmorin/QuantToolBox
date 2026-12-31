# Support vector machines

Which observations determine a fitted line? A **support vector machine (SVM)**
uses a subset of the training observations, called **support vectors**, to
locate the line. The role of the line depends on what you want to predict.

- In [classification](#classification), the line separates two classes. The
  model seeks a wide margin between them.
- In [regression](#regression), the line predicts a number. The model
  tolerates small errors inside a band around the line.

Both examples use the `sklearn` extra and can be run separately.

<a id="which-points-determine-the-svm-boundary"></a>

## Classification

A courier delivers four parcels over distances of 1, 2, 4 and 5 km. The
first two arrive on time (−1) and the other two arrive late (+1). Any cutoff
between 2 and 4 km separates these observations. Which one does the SVM choose?

```python
import numpy as np
from quanttoolbox.svm.svm import svm_classification

km = np.array([1., 2., 4., 5.])
labels = np.array([-1, -1, 1, 1])
model = svm_classification(labels, km[:, None], c=1.0)
print("Support distances (km)", km[model.support_vectors])
print("Cutoff (km)", -model.beta0 / model.beta[0])
```

The decision score is `distance − 3`. It changes sign at **3 km**, halfway
between the support vectors at **2 and 4 km**. Moving the 5 km delivery
farther away leaves the cutoff unchanged. The closest delivery on each
side still limits how wide the margin can be.

### Start with perfectly separable classes

With two features, the cutoff becomes a line. Each row below contains two
measurements and a class label. The features have comparable scales, which
matters because rescaling a feature changes distances.

For these 15 points we can require every observation to lie on or beyond
its margin line. Use `svm_classification_primal` with `c=None` for this
**hard margin**.

```python
from quanttoolbox.svm.svm import svm_classification_primal

data = np.array([
    [0.5, 2.5, 1], [2.7, 4.2, 1], [2.7, 2.0, 1], [1.7, 4.2, 1],
    [1.5, 0.7, 1], [2.3, 5.3, 1], [4.0, 6.9, 1],
    [6.4, 4.5, -1], [7.7, 2.2, -1], [8.8, 6.0, -1], [7.4, 6.5, -1],
    [6.5, 1.7, -1], [8.3, 1.3, -1], [6.0, 1.3, -1], [5.0, 0.5, -1],
])
x, y = data[:, :2], data[:, 2]
result = svm_classification_primal(y, x, c=None)
scores = result.beta0 + x @ result.beta
signed_scores = y * scores
support_vectors = np.flatnonzero(np.isclose(signed_scores, 1.0, atol=1e-5))
assert np.all(signed_scores >= 1.0 - 1e-5)
print("Support vector indices", support_vectors)
print("Margin width", 2 / np.linalg.norm(result.beta))
```

The solid line marks a score of zero. The dashed lines mark scores of
−1 and +1. The three circled observations (rows **2, 7 and 14**, counting
from zero) touch those lines and determine the boundary.

![Decision boundary, margin lines, and three circled support vectors](../assets/examples/svm-geometry.png)

??? example "Plot the boundary and the support vectors"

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

The full width is **2.6664**. Each margin line lies `1 / ||beta||` from
the decision boundary. The field `result.margin` stores the square of
that distance, so the code uses the coefficients to calculate the width.

### Does a larger penalty correct the moved point?

Move a positive point into the region occupied by the negative class.
A **soft margin** allows points inside the margin at a cost. Increasing
`c` gives more weight to these violations. Fit the same data three times
and count both margin violations and misclassifications.

```python
x_soft = x.copy()
x_soft[0] = [7.0, 4.0]
classifiers = {}
for penalty in (0.01, 0.1, 10.0):
    soft = svm_classification(y, x_soft, c=penalty)
    classifiers[penalty] = soft
    signed = y * (soft.beta0 + x_soft @ soft.beta)
    print(penalty, "violations", (signed < 1 - 1e-5).sum(), "errors", (signed < 0).sum())
```

A signed score is the decision score multiplied by the true label.
A negative value means a wrong prediction. A value between zero and one
means a correct prediction inside the margin. The circles mark both cases.

![Soft-margin boundaries on a fixed contaminated dataset for three penalty strengths](../assets/examples/svm-soft-margins.png)

??? example "Plot the boundaries for three penalty strengths"

    ```python
    import matplotlib.pyplot as plt

    xx, yy = np.meshgrid(np.linspace(0, 10, 180), np.linspace(0, 8, 150))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharex=True, sharey=True)
    for ax, (penalty, soft) in zip(axes, classifiers.items(), strict=True):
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
The penalty applies to the total shortfall from the margins, so it can
change the boundary even when the number of errors stays the same.

### Change a decision without refitting

Take the left panel's fit. The decision score measures which side of the
boundary a point falls on. To make a positive prediction harder to obtain,
raise the threshold on that score.

```python
fixed = classifiers[0.01]
scores = fixed.beta0 + x_soft @ fixed.beta
for threshold in (0, 0.5):
    predicted = np.where(scores >= threshold, 1, -1)
    print(threshold, np.count_nonzero(predicted == 1))
```

Raising the threshold from 0 to 0.5 reduces the number of positive
predictions from **six to four**. The coefficients stay fixed. A score of
0.5 has no direct interpretation as a probability.

## Regression

What if the courier wants a delivery time in minutes? In **support vector
regression (SVR)** the line gives the prediction itself. A band
extends `epsilon` units above and below it. Only the part of an error
outside this band contributes to the loss.

A prediction misses its target by 0.30. With a tolerance of 0.05, the
loss counts 0.25. With a tolerance of 0.25, it counts only 0.05. How
much does the fitted line move when every observation gets this extra room?

To isolate the effect of the tolerance, use a separate sample of 45 simulated
points and add one unit to four of the responses. Fit the sample twice with
`svm_regression`, keeping `c=0.8` fixed. Each value in `fit.xi` measures how
far an observation falls outside the tolerance band.

```python
import numpy as np
from quanttoolbox.svm.svm import svm_regression

rng = np.random.default_rng(16)
feature = np.linspace(-2, 2, 45)
target = .3 + 1.2 * feature + rng.normal(0, .1, len(feature))
target[::13] += 1

fits = {}
for eps in (0.05, 0.25):
    fit = svm_regression(target, feature[:, None], c=0.8, epsilon=eps)
    fits[eps] = fit
    print(f"Tolerance {eps:g}, slope {fit.beta[0]:.3f}, total excess {fit.xi.sum():.2f}")
```

![Two fitted regression lines with narrow and wide tolerance bands. Red segments show the residual amounts outside each band](../assets/examples/library-svr.png)

??? example "Plot the two tolerance bands"

    ```python
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained",
                             sharex=True, sharey=True)
    for ax, (eps, fit) in zip(axes, fits.items(), strict=True):
        prediction = fit.beta0 + feature * fit.beta[0]
        lower, upper = prediction - eps, prediction + eps
        edge = np.clip(target, lower, upper)
        np.testing.assert_allclose(fit.xi, abs(target - edge), atol=1e-10)
        ax.fill_between(feature, lower, upper, color="#007569", alpha=.2)
        ax.plot(feature, prediction, color="#007569", label="Prediction")
        ax.scatter(feature, target, s=12, color="#2466a0", label="Observation")
        ax.vlines(feature, edge, target, color="#b33746", lw=1.6, label="Excess error")
        ax.set(xlabel="Feature", title=f"ε = {eps:g}  ·  total excess {fit.xi.sum():.2f}")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Response")
    axes[0].legend(fontsize=8)
    plt.show()
    ```

The red segments shrink in total from **5.31 to 2.89** response units.
The slope shifts from **1.208 to 1.140**. The wider band changes which
observations influence the line. A smaller total excess alone gives no
evidence of better predictions, since the tolerance changed too.

## What the two models share

Both the soft-margin classifier and the regression model minimize
`0.5 * (beta @ beta) + c * sum(violations)`. The intercept is free.
The definition of a violation depends on the prediction task.

| Task | What incurs a penalty? | Size of the violation |
|---|---|---|
| Classification | Falling short of the class margin | `max(0, 1 - label * score)` |
| Regression | Missing the target by more than the tolerance | `max(0, abs(target - prediction) - epsilon)` |

When `epsilon=0`, every nonzero regression error contributes to the loss.

The pre-course explains [how the support vectors determine the classifier](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/15d_svm_margins_and_duality.ipynb#svm-geometry)
and [how to solve the regression problem with a second optimizer](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/svm_regression.ipynb#svm-regression).

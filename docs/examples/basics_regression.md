# How long will a delivery take?

A courier wants to quote a delivery time and decide when to warn a customer
about a possible delay. A linear regression estimates the **mean time**.
A logistic regression estimates the **probability of exceeding 30 minutes**.

## Estimate the mean time

Here are four deliveries at each distance from 1 to 5 km. The first column
of `X` is a column of ones so the fitted line can have an intercept.

```python
import numpy as np
from quanttoolbox.stats.regression.ols import ols

km = np.repeat([1, 2, 3, 4, 5], 4)
minutes = np.array([18, 19, 21, 22, 20, 22, 26, 32, 26, 28,
                    32, 34, 28, 34, 38, 40, 38, 39, 41, 42])
X = np.column_stack([np.ones(len(km)), km])
line = ols(minutes, X)
print(line.beta)
print(f"Mean at 4 km = {[1, 4] @ line.beta:.1f} minutes")
```

The fitted line is `15 + 5 × km`. Each extra kilometre adds five minutes
to the estimated mean. At 4 km the estimate is **35 minutes**, yet one
of the four deliveries took only 28 minutes.

## Estimate the chance of a delay

Keep the same distances and turn each delivery time into a yes or no
outcome. Use the same design matrix with `Logit` from statsmodels.

```python
from statsmodels.discrete.discrete_model import Logit

late = (minutes > 30).astype(int)
logit = Logit(late, X).fit(disp=False)
probability = logit.predict([[1, 4]])[0]
print(f"Chance of exceeding 30 minutes at 4 km = {probability:.1%}")
```

![Mean delivery time rises five minutes per kilometre. At 4 km the logistic curve estimates an 83% chance of delay, above the observed 75%.](../assets/examples/basics-regression.png)

??? example "Plot the fitted means and probabilities"

    ```python
    import matplotlib.pyplot as plt

    grid = np.linspace(1, 5, 101)
    X_grid = np.column_stack([np.ones(len(grid)), grid])
    distances = np.unique(km)
    fractions = [late[km == d].mean() for d in distances]

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    left.scatter(km, minutes, color="#2466a0", label="Deliveries")
    left.plot(grid, X_grid @ line.beta, color="#007569", lw=2, label="Fitted mean")
    left.axhline(30, color="#be5328", ls="--", label="30-minute limit")
    left.set(title="Linear regression", ylabel="Delivery time (minutes)", ylim=(15, 51))
    right.scatter(distances, 100 * np.array(fractions), color="#2466a0",
                  label="Observed fractions", zorder=3)
    right.plot(grid, 100 * logit.predict(X_grid), color="#007569", lw=2,
               label="Fitted probability")
    right.set(title="Logistic regression", ylabel="Deliveries over 30 minutes (%)",
              yticks=[0, 25, 50, 75, 100], ylim=(-6, 106))
    for ax in (left, right):
        ax.set(xlabel="Distance (km)", xticks=distances)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(axis="y", alpha=.2)
    plt.show()
    ```

At 4 km, **75%** of the deliveries were late. The logistic curve uses all
20 deliveries and gives **83%** at that distance. A warning threshold of
80% would trigger an alert, while 90% would not. These are fitted values
for a small invented sample. To assess the warning rule, test it on new trips.

Next, explore [coefficient shrinkage](regression.md),
[the effect of an outlier](robust_regression.md) or
[how an SVM separates two classes](svm.md). The pre-course develops
[least squares](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/00a_linear_models.ipynb#least-squares)
and [classification](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/15d_svm_margins_and_duality.ipynb#application)
in more detail.

# Which months survive a missing observation?

A two-lag vector autoregression (VAR) uses the last two observations of
each series. If February is missing, should March depend on January and
December? The answer changes both the rows used to fit the model and its
forecast.

## One gap, two calendars

Simulate three years of monthly data for two series. Remove the first
series' February reading in year three. Both fits use the same zero-intercept
model. Only the meaning of a lag changes.

![March and April still contribute equations after dropping the missing row, but a monthly calendar requires both to be skipped](../assets/examples/var-missing-month.png)

??? example "Fit the two models and locate their residuals"

    ```python
    import numpy as np
    import matplotlib.pyplot as plt
    from quanttoolbox.econometrics.var import varx_estimate

    rng = np.random.default_rng(19)
    y = rng.normal(size=(36, 2))
    for t in range(2, len(y)):
        y[t] += np.array([[.4, .15], [-.1, .3]]) @ y[t - 1] + .2 * y[t - 2]
    y[25, 0] = np.nan

    fits = {
        mode: varx_estimate(y, p=2, missing=mode, compute_cov=False)
        for mode in ("drop", "preserve")
    }
    fig, axes = plt.subplots(2, 1, figsize=(8, 3.8), layout="constrained")
    months = ["Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    for ax, (mode, fit) in zip(axes, fits.items(), strict=True):
        used = np.isfinite(fit.residuals[23:30, 0])
        color = "#2466a0" if mode == "drop" else "#007569"
        for i, keep in enumerate(used):
            ax.bar(i, 1, width=.94, color=color if keep else "#f7e5df")
            label = "Used" if keep else ("Gap" if i == 2 else "Lag gap")
            ax.text(i, .5, label, ha="center", va="center",
                    color="white" if keep else "#b33746")
        ax.set(xticks=range(7), xticklabels=months, yticks=[], ylim=(0, 1),
               title=f'{mode}  ·  {fit.n_obs_usable} usable months out of 36')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    plt.show()
    ```

Both fits lose the first two months at the beginning of the sample.
The default `"drop"` removes February before building the lags, leaving
**33 usable months**. March now depends on January and December.
With `"preserve"`, February remains in the calendar. March and April
both require its missing value, leaving **31 usable months**.
May is the first month with two complete lags again.

## What changes in the forecast?

Use the **same November and December values** in both forecasts. The
first two columns of `phi` multiply December's two readings and the next
two multiply November's.

```python
history = np.r_[y[-1], y[-2]]
for mode, fit in fits.items():
    print(mode, np.round(fit.phi @ history, 3))
```

| Lag convention | January forecast, series 1 | January forecast, series 2 |
|---|---:|---:|
| Previous available rows | −0.565 | −0.088 |
| Previous calendar months | −0.715 | −0.057 |

The forecast changes because different rows entered the fit. For a monthly
model, insert an explicit NaN row for every missing month before using
`missing="preserve"`. The function receives an array and cannot infer dates
omitted from it.

For a comparison with statsmodels on complete data, see the
[VAR recipe](../library_interoperability.md#ordinary-var-use-statsmodels-directly).
The [Advanced time-series lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/time_series_models.ipynb#var)
builds the lag matrix and evaluates forecasts against a baseline.

# How long does one loss affect rolling volatility?

An investment returns 1% in every month except April, when it loses 5%.
By May the monthly return is back to 1%. When does a three-month
volatility measure return to zero?

```python
import numpy as np
from quanttoolbox.stats.moments import rolling_volatility

returns = np.array([0.01, 0.01, 0.01, -0.05, 0.01, 0.01, 0.01, 0.01])
volatility = rolling_volatility(returns, n_lags=2)[:, 0]
print(np.round(100 * volatility, 2))
```

`n_lags=2` includes the current month and the two preceding months.
The function returns one column per series, so `[:, 0]` selects the first.
January and February have too little history and appear as `NaN`.
March has three identical returns and a volatility of zero.

![The loss occurs in April. Three-month volatility is 3.46% in April, May and June before falling to zero in July.](../assets/examples/basics-rolling.png)

??? example "Plot the returns and their trailing volatility"

    ```python
    import matplotlib.pyplot as plt

    months = np.arange(1, 9)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True,
                                      layout="constrained")
    top.bar(months, 100 * returns, color=np.where(returns < 0, "#be5328", "#2466a0"))
    top.axhline(0, color="0.35", lw=.8)
    top.set(title="One month with a loss", ylabel="Return (%)")
    bottom.axvspan(3.5, 6.5, color="#e5f2ef")
    bottom.plot(months, 100 * volatility, "o-", color="#007569", lw=2)
    bottom.text(5, 1.6, "April is in the window", ha="center", color="#00574e")
    bottom.text(1.5, 1.6, "Too few\nmonths", ha="center", color="0.4")
    bottom.set(title="Three windows include the loss", ylabel="Monthly volatility (%)",
               xticks=months, xticklabels="Jan Feb Mar Apr May Jun Jul Aug".split(),
               ylim=(-.35, 4.1))
    plt.show()
    ```

The windows ending in April, May and June each contain two gains of 1%
and one loss of 5%. Their sample standard deviation is **3.46% per month**.
In **July** the window covers May, June and July, so the loss drops out.
The three elevated readings all reflect the same past loss.

Here a loss stays in the statistic until it leaves the window. What if
the shock itself lasts? [Trace its effect through a model](impulse_response.md).
The pre-course
[rolling statistics lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/rolling_statistics.ipynb#rolling-statistics)
shows how to construct and align the windows.

# Can Whittle estimation separate two sources of noise?

A measured series combines a drifting level and observation noise. A shock
to the level persists. A measurement error affects a single observation.
Can we recover both standard deviations from one simulated series?

## Why take differences?

Let `y_t = mu_t + eps_t` and `mu_t = mu_{t-1} + eta_t`. The first
difference is `eta_t + eps_t - eps_{t-1}`. Independent level shocks
contribute equally at every frequency. Differencing emphasizes the
observation noise at high frequencies. Whittle estimation uses this
difference in shape to fit the two scales.

Pass the **levels** to `whittle_local_level`. The function takes the
first difference internally. Here the observation noise has standard
deviation 1 and the level shock has standard deviation 0.5.

```python
import numpy as np
from quanttoolbox.config import EstimationConfig
from quanttoolbox.econometrics.whittle import whittle_local_level

# Simulate a local-level series with known standard deviations
rng = np.random.default_rng(0)
n = 500
sigma_epsilon_true, sigma_eta_true = 1.0, 0.5
mu = np.cumsum(sigma_eta_true * rng.standard_normal(n))
y = mu + sigma_epsilon_true * rng.standard_normal(n)

fit_config = EstimationConfig(tol=1e-6, max_iters=1000)
result = whittle_local_level(y, sv=np.array([1.0, 1.0]), config=fit_config)
print("estimated (sigma_epsilon, sigma_eta):", np.round(result.theta, 4))
print("converged:", result.converged)
print("stderr:                             ", np.round(result.stderr, 4))
print("true      (sigma_epsilon, sigma_eta):", [sigma_epsilon_true, sigma_eta_true])
```

```text
estimated (sigma_epsilon, sigma_eta): [0.9144 0.5254]
converged: True
stderr:                              [0.0424 0.0495]
true      (sigma_epsilon, sigma_eta): [1.0, 0.5]
```

The estimated standard deviations are **0.914** and **0.525**. The
first is about two estimated standard errors below the true value,
while the second is half a standard error above it.

![A flat contribution from level shocks and a rising contribution from measurement noise produce the combined spectrum](../assets/examples/whittle-components.png)

??? example "Compare the fitted spectrum with the known components"

    ```python
    import matplotlib.pyplot as plt

    assert result.converged
    truth = np.array([sigma_epsilon_true, sigma_eta_true])
    frequency = np.linspace(0, np.pi, 200)
    scale = 2 * np.pi
    gain = 2 * (1 - np.cos(frequency))
    observation = gain * truth[0]**2 / scale
    state = np.full_like(frequency, truth[1]**2 / scale)
    fitted = (gain * result.theta[0]**2 + result.theta[1]**2) / scale

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.fill_between(frequency, 0, state, color="#2466a0", alpha=.5, label="Level shocks")
    ax.fill_between(frequency, state, state + observation, color="#be5328",
                    alpha=.25, label="Measurement noise")
    ax.plot(frequency, state + observation, color="#2466a0", label="True total")
    ax.plot(frequency, fitted, "--", color="#007569", lw=2, label="Fitted total")
    ax.set(xlabel="Angular frequency (radians per observation)", ylabel="Spectral density",
           xticks=[0, np.pi/2, np.pi], xticklabels=["0", "π/2", "π"], xlim=(0, np.pi), ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8)
    plt.show()
    ```

At zero frequency, the measurement term vanishes. At π its multiplier
is four. Underestimating measurement noise therefore has the largest
visible effect on the right of the plot. The
[four-point periodogram](maths/pdgm1.py) illustrates the `2π` scaling.

## See sampling variation across repeated series

Each dot is a separate fit. Use 20 fixed seeds at each sample size, with
the same BFGS stopping rule throughout. The `tol=1e-6` threshold applies to
the largest absolute component of the gradient of the total weighted negative
log likelihood. It controls optimizer convergence. Increasing the sample
size addresses a different question about statistical precision.

![Repeated noise-scale estimates at sample sizes 100, 500, and 2000](../assets/examples/whittle-sampling-variation.png)

??? example "Python code for this figure (run blocks in page order)"

    ```python
    sample_sizes = [100, 500, 2000]
    estimates = np.empty((3, 20, 2))
    converged = np.empty((3, 20), dtype=bool)
    for i, size in enumerate(sample_sizes):
        for seed in range(20):
            simulation = np.random.default_rng(seed + 100)
            level = np.cumsum(sigma_eta_true * simulation.standard_normal(size))
            observations = level + sigma_epsilon_true * simulation.standard_normal(size)
            fit = whittle_local_level(
                observations, sv=np.array([1.0, 1.0]), config=fit_config
            )
            estimates[i, seed] = fit.theta
            converged[i, seed] = fit.converged
    assert np.isfinite(estimates).all()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    offsets = np.linspace(-0.14, 0.14, 20)  # spread dots; no additional randomness
    for j, title in enumerate(
        ["Observation-noise standard deviation", "State-noise standard deviation"]
    ):
        for i in range(3):
            good = converged[i]
            axes[j].scatter(i + offsets[good], estimates[i, good, j], alpha=0.7, color="#007569", s=22)
            if (~good).any():
                axes[j].scatter(i + offsets[~good], estimates[i, ~good, j], marker="x", color="#b33746")
        axes[j].axhline(truth[j], color="#2466a0", linestyle="-", label="True noise scale")
        axes[j].set(
            xticks=range(3),
            xticklabels=sample_sizes,
            xlabel="Observations per series",
            ylabel="Estimated standard deviation",
            title=title,
        )
        axes[j].legend(fontsize=9)
        axes[j].grid(axis="y", alpha=0.2)
    plt.show()
    print("Converged fits per sample size:", converged.sum(axis=1))
    ```

The spread of the dots shows how much estimates can vary with the sample.
Red crosses mark fits that reached the stopping limit or failed to converge.
Twenty repetitions give a visual comparison of precision. Estimating interval
coverage would require a larger experiment.

The [Advanced Kalman filtering lesson](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/comparisons/time_series_models.ipynb#kalman)
treats a latent state in the time domain. To compare the two likelihoods
on the same data, see [the local-level comparison](ects/kalman1c.py).

## Further examples

- [Whittle estimation on the Purse series](ects/whittle1.py) fits this model
  to the 71 observations reported in Harvey (1990), *Forecasting, Structural
  Time Series and the Kalman Filter*, pages 89–90.
- [A fourth-order Bloomfield model](ects/whittle2.py) passes a custom
  spectral density and its analytical Jacobian to `whittle_estimation`.

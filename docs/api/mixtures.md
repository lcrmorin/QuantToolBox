# `quanttoolbox.mixtures`

## `mixtures.gaussian_mixture`

`gaussian_mixture_fit` fits two components with scikit-learn, using multiple
initializations and covariance regularization. It reports convergence
failures and sorts the fitted components by their first mean coordinate.
For explicit EM iterations or externally fixed mixing weights, use
`estimate_em_mixture`. Both fits supply parameters for the mixture-risk
functions. See [estimating component probabilities](../examples/library_fits.md).

With `estimate_em_mixture(..., estimate_mixing_weights=False)`, the prior
weights stay fixed while the probability of each component varies by
observation. Both fits report those probabilities in `pi1_t` and `pi2_t`
for the rows retained after dropping missing values. Explicit EM returns
the last iterate if it runs out of steps. Check `converged` before using
the fit. The probabilities and total log likelihood describe that same iterate.

::: quanttoolbox.mixtures.gaussian_mixture

## `mixtures.jump_diffusion`

Given a jump model, compute portfolio and asset densities, skewness,
value at risk and expected shortfall. The module also estimates conditional
jump probabilities and decomposes portfolio risk into contributions.

::: quanttoolbox.mixtures.jump_diffusion

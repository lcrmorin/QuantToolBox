# `quanttoolbox.mixtures`

## `mixtures.gaussian_mixture`

`gaussian_mixture_fit` fits two components with scikit-learn, using multiple
initializations and covariance regularization. It reports convergence
failures and sorts the fitted components by their first mean coordinate.
For explicit EM iterations or externally fixed mixing weights, use
`estimate_em_mixture`. Both fits supply parameters for the mixture-risk
functions. See [estimating component probabilities](../examples/library_fits.md).

::: quanttoolbox.mixtures.gaussian_mixture

## `mixtures.jump_diffusion`

Given a jump model, compute portfolio and asset densities, skewness,
value at risk and expected shortfall. The module also estimates conditional
jump probabilities and decomposes portfolio risk into contributions.

::: quanttoolbox.mixtures.jump_diffusion

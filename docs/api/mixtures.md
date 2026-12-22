# `quanttoolbox.mixtures`

## `mixtures.gaussian_mixture`

!!! info "Python alternatives"
    `gaussian_mixture_fit` delegates ordinary two-component fitting to sklearn,
    with multiple initializations, covariance regularization and explicit
    convergence failures. Components are sorted by their first mean coordinate.
    `estimate_em_mixture` retains explicit EM and externally fixed mixing weights.
    Both return parameters usable by the mixture-risk functions.
    See the [fitting example](../examples/library_fits.md).

::: quanttoolbox.mixtures.gaussian_mixture

## `mixtures.jump_diffusion`

!!! info "Python alternatives"
    **Keep** — jump-diffusion-specific risk measures with no general-purpose equivalent.

::: quanttoolbox.mixtures.jump_diffusion

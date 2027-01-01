# `quanttoolbox.copula`

Compare [joint extremes under Clayton and Gumbel copulas](../examples/copulas.md)
while holding Kendall’s tau fixed.

## `copula.families`

The family determines which probabilities and densities are available.
Several families accept a parameter per observation. The Fréchet lower
bound defines a copula in two dimensions only.

The toolbox provides no PDF for AMH, Hüsler–Reiss, Marshall–Olkin, FGM,
Sloane or nested Gumbel. For nested Gumbel, use `nested_gumbel_cdf`.
The [density correction](../matlab_bugs_found.md#gumbel) shows why the
original expression disagrees with that CDF.

::: quanttoolbox.copula.families

## `copula.dependence`

Compute Kendall's tau or Spearman's rho for a supported family.
`spearman_rho_numeric` integrates a supplied copula CDF. Clayton and
Gumbel use this calculation, while Frank and Gaussian use closed forms.
At independence (`theta=0`), both Frank coefficients are zero. Close
to zero the toolbox evaluates their series expansions to avoid cancellation.
The empirical dependogram uses marginal ranks.

::: quanttoolbox.copula.dependence

## `copula.simulate`

`simulate_from_conditional_cdf` draws uniform pairs and inverts a supplied
conditional CDF by bisection. The AMH and Frank samplers use closed-form
inversions. Gaussian and Student-t samplers use Cholesky factors.

`empirical_quantile_transform` places sorted observation `i` at `i/n`,
starting with `i=0`. The top `1/n` of the probability range maps to the
sample maximum. With three observations `[1, 3, 5]` the interpolated
median is 4 and the transform at probability 1 is 5.

::: quanttoolbox.copula.simulate

# `quanttoolbox.copula`

Compare [joint extremes under Clayton and Gumbel copulas](../examples/copulas.md)
while holding Kendall’s tau fixed.

## `copula.families`

!!! info "Python alternatives"
    `statsmodels.distributions.copula.api` covers several common copula families. The toolbox also supports parameters that vary by observation and additional families. Gaussian and Student-t probabilities reuse SciPy-backed distribution helpers; the closed-form Clayton, Frank, and Gumbel calculations have been checked against statsmodels.

    No PDF is available here for AMH, Husler-Reiss, Marshall-Olkin, FGM, Sloane, or nested Gumbel. The nested Gumbel CDF is provided, but the source PDF formula failed both symbolic and finite-difference checks. See [the documented source error](../matlab_bugs_found.md) for details.

::: quanttoolbox.copula.families

## `copula.dependence`

!!! info "Python alternatives"
    Kendall's tau and Spearman's rho are available for the supported families. `spearman_rho_numeric` integrates any suitable copula CDF with `scipy.integrate.dblquad`; Clayton and Gumbel use this numerical calculation. Frank and Gaussian Spearman correlations use closed forms. The empirical dependogram uses marginal ranks.

::: quanttoolbox.copula.dependence

## `copula.simulate`

!!! info "Python alternatives"
    `simulate_from_conditional_cdf` draws uniform pairs and inverts a supplied conditional CDF by bisection. AMH and Frank use closed-form inversions; Gaussian and Student-t simulation use Cholesky factors. This generic conditional-inversion interface is useful when a family has no dedicated sampler.

::: quanttoolbox.copula.simulate

# MATLAB source corrections

When a Python result differs from the original, first check whether both calculations answer the same question. The cases below give the affected inputs, the consequence and the behavior to expect in QuantToolBox. The [source catalogue](migration_map.md) maps the rest of the library.

The source links point to the [original toolbox and examples](https://github.com/lcrmorin/hfs-archive/tree/1023b2e3d2c946150b70d990823ceea89faebb6f) and the [167 companion functions](https://github.com/lcrmorin/QuantToolBox/tree/0b44478ef71ec342f95918574c67659ce866fc9f/reference/hsf_toolbox_matlab) kept in this repository. The findings use the formulas and control flow in those revisions, together with independent calculations and Python regression tests. The original files are unchanged.

## Summary table

| Case | What can go wrong | Python behavior |
|---|---|---|
| [1. Whittle estimation](#whittle) | The Jacobian disagrees with the spectral density | Differentiate the scaled density |
| [2. Multi-asset simulation](#gbm) | Changing the correlation parameter has no effect | Apply the supplied correlation matrix |
| [3. Risk budgeting](#newton) | Incorrect curvature or a step outside the positive domain | Correct the Hessian and protect the next evaluation |
| [4. Mixture risk budgets](#mixture) | The selector and log-barrier gradient are inconsistent | Use the constrained method only |
| [5. Constrained projection](#dykstra) | A repeated iterate can still be infeasible | Check feasibility and optimality, return a failure status when necessary |
| [6. Portfolio targets](#targets) | An unset tolerance can return the same midpoint for different targets | Supply the tolerance explicitly |
| [7. Nested Gumbel copula](#gumbel) | The density disagrees with the CDF | Provide the CDF only |
| [8. Carbon budgets](#carbon) | A constant path produces an indeterminate closed form, or an interval contains no knot | Evaluate the limit and interpolate the two endpoints |
| [9. Zero radii and penalties](#zero-radius) | A threshold index is empty or the formula divides by zero | Apply the boundary value directly |
| [10. Lasso](#lasso) | Duplicate or zero columns invalidate an update | Initialize by least squares and handle zero columns |
| [11. Hinge-loss SVM](#svm) | An empty set of free support vectors leaves the intercept undefined | Use the admissible intercept interval |

For timing, missing observations and contour conventions, see [modeling choices](#conventions).

<a id="whittle"></a>

## 1. Whittle estimation

The [local-level model](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/ects/whittle_local_level.m#L28-L49) and [local linear trend](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/ects/whittle_local_linear_trend.m#L29-L60) divide the spectral density by `2π`. Their analytical derivatives omit that divisor. Taking the absolute value of a signed scale parameter also loses the derivative’s sign for negative trial values.

For example, the derivative of `σ²/(2π)` is `2σ/(2π)`. Multiplying a gradient by a constant leaves its zeros unchanged but can change the optimizer’s steps and stopping decisions. Both Python Jacobians use the signed parameter and the divisor. `tests/econometrics/test_whittle.py` compares the local-level gradient with finite differences and checks parameter recovery for both models.

<a id="gbm"></a>

## 2. Multi-asset geometric Brownian motion

[simulate_multi_gbm.m](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/maths/simulate_multi_gbm.m#L1-L22) accepts `rho` in the signature and never uses it. Two different input correlations therefore cannot control the simulated dependence. `simulate_multi_gbm` applies a Cholesky factor to the shocks. `tests/maths/test_simulation.py` compares a three-asset sample correlation matrix with its target.

<a id="newton"></a>

## 3. Newton steps for risk budgeting

The [unconstrained solver](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/rpb/compute_rb_sd_newton.m#L43-L55) and [ADMM subproblem](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/crb/compute_rb_sd_admm_newton.m#L31-L42) cap large weights but can evaluate the log-barrier derivatives at nonpositive weights. The outer-product term of the volatility Hessian also lacks one division by volatility.

For `σ = √(xᵀΣx) > 0` and `v = Σx`, the Hessian is `Σ/σ − vvᵀ/σ³`. With one asset, unit variance and a positive weight, volatility is linear and its curvature must be zero. At `x = 2` the source formula gives −0.5 before multiplying by the risk coefficient.

`portfolio/risk_budgeting.py` applies the extra divisor and floors the weights at `1e-8` before evaluating derivatives. The floor protects that evaluation. Convergence still depends on the inputs and iteration limit. `tests/portfolio/test_risk_budgeting.py` compares Newton and coordinate descent and checks the resulting risk contributions.

<a id="mixture"></a>

## 4. Gaussian-mixture risk budgets

[init_global.m](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/init_global.m#L96-L100) **does initialize `RB_lagrangian` to 1.0**. It sets `RB_Algorithm`, while the [VaR solver](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/mixture/mixture_compute_rb_var.m#L15-L53) and [expected shortfall solver](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/mixture/mixture_compute_rb_es.m#L15-L43) read `RB_algorithm`. MATLAB distinguishes those names. Running the initializer alone leaves the selector read by the solvers unset.

The alternative [VaR gradient](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/mixture/mixture_compute_rb_var.m#L116-L124) and [ES gradient](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/mixture/mixture_compute_rb_es.m#L115-L123) use `b/log(x)` where differentiating `b log(x)` gives `b/x`. The transformation from the raw argument to `1e-5 + abs(raw)` also requires a sign factor away from zero.

Python implements the constrained contribution-matching method with SLSQP. It omits the alternate unconstrained branch. `tests/mixtures/test_gaussian_mixture.py` checks equal contributions under equal budgets for both risk measures.

<a id="dykstra"></a>

## 5. Constrained projection

[Linear constraints](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/optim/proximal_linear_constraints.m#L8-L46), [inequalities](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/optim/proximal_inequality.m#L14-L32) and [turnover](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/optim/proximal_turnover.m#L17-L50) stop on identical successive iterates. Dykstra’s correction vectors may still be changing. When projecting `[2, −1, 2]` onto weights in `[0, 1]` that sum to one, `[1, 0, 1]` can repeat even though its weights sum to two. The closest feasible point is `[0.5, 0, 0.5]`.

The linear and turnover routines also skip upper-only bounds when the lower bound is empty. A zero inequality normal gives a zero denominator. The [alternate turnover QP](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/optim/proximal_turnover.m#L63-L81) refers to `x_lasso`, `C` and `D` in branches where they are undefined.

Python handles one-sided bounds and zero rows explicitly, then checks feasibility, normal-cone residuals and the primal-dual gap. `proximal_linear_constraints` and `proximal_turnover` return status `0` on convergence and `-1` on infeasibility or iteration exhaustion. **Discard a failed candidate.** Nearly tangent constraints may still exhaust the iteration budget. See the independent projection comparisons in `tests/optim/test_projection_regressions.py`.

<a id="targets"></a>

## 6. Portfolio targets in a fresh session

[test_mvo3.m](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/Examples/rpb/test_mvo3.m#L6-L27) skips the [initialization of `BISECTION_Tol`](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/init_global.m#L46-L47). With that global empty, a bracketed interior target can skip the [bisection loop](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/optim/bisection.m#L3-L41). The [volatility search](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/rpb/compute_mvo_portfolio.m#L120-L130) starts at `[0, 10]` and then returns a midpoint of 5. A successful quadratic solve at that value says nothing about whether the target was reached. Earlier initialization in the same session can hide the problem.

The [Python example](examples/rpb/test_mvo3.py) uses a configured tolerance. `tests/portfolio/test_mean_variance.py` checks volatility and return targets, including bounded portfolios.

<a id="gumbel"></a>

## 7. Nested Gumbel density

At `u = (0.3, 0.5, 0.7)` and `(θ₁, θ₂) = (1.5, 3)`, the [three-variable PDF](https://github.com/lcrmorin/QuantToolBox/blob/0b44478ef71ec342f95918574c67659ce866fc9f/reference/hsf_toolbox_matlab/copula/pdfCopulaGumbel3.m#L1-L18) gives 1.0063584. The third mixed derivative of the [CDF](https://github.com/lcrmorin/QuantToolBox/blob/0b44478ef71ec342f95918574c67659ce866fc9f/reference/hsf_toolbox_matlab/copula/cdfCopulaGumbel3.m#L1-L6) is about 1.2096325 by symbolic differentiation and 1.2096331 by central differences with step `1e-4`. The supplied density is about 16.8% below the derivative at this point.

`nested_gumbel_cdf` is available. The package omits the disputed density. The reduction identities in `tests/copula/test_families.py` check the CDF only.

<a id="carbon"></a>

## 8. Carbon budgets

[carbon_budget_Reduction.m](https://github.com/lcrmorin/QuantToolBox/blob/0b44478ef71ec342f95918574c67659ce866fc9f/reference/hsf_toolbox_matlab/hsf/carbon_budget_Reduction.m#L3-L12) gives `0/0` in the analytical output `CB1` for zero compound or exponential reduction. [carbon_budget_compound_reduction.m](https://github.com/lcrmorin/QuantToolBox/blob/0b44478ef71ec342f95918574c67659ce866fc9f/reference/hsf_toolbox_matlab/hsf/carbon_budget_compound_reduction.m#L3-L11) has the corresponding singularity in `CB2` when the combined growth factor is one. The numerical integrals remain well defined. A flat annual flow of 100 over ten years integrates to 1,000. Python evaluates the continuous limit using `exprel`.

[carbon_budget_piecewise.m](https://github.com/lcrmorin/QuantToolBox/blob/0b44478ef71ec342f95918574c67659ce866fc9f/reference/hsf_toolbox_matlab/hsf/carbon_budget_piecewise.m#L3-L19) filters the knots to the requested interval, then indexes the first remaining knot. If both endpoints lie strictly between the same two knots, the filtered array is empty. Python inserts the interpolated endpoints. A line from `(0, 2)` to `(10, 12)` has heights 4 and 6 at years 2 and 4, so the area is 10.

```pycon
>>> from quanttoolbox.sustainable_finance.carbon import carbon_budget, carbon_budget_piecewise
>>> float(carbon_budget(2020, 2030, 100, 0, method=2))
1000.0
>>> carbon_budget_piecewise(2, 4, [0, 10], [2, 12])
10.0

```

`tests/sustainable_finance/test_carbon.py` checks constant and near-zero rates against independent integration. An inclusive annual sum counts eleven observations from 2020 through 2030. That convention is selected explicitly with `discrete=True` in `carbon_budget_compound_reduction`.

<a id="zero-radius"></a>

## 9. Zero radii and zero penalties

For a nonzero vector and radius zero, [projection_L1.m](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/optim/projection_L1.m#L7-L19) can select an empty active set. At zero penalty [proximal_max.m](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/optim/proximal_max.m#L3-L9) can try to read index zero. With both the vector and penalty zero, [proximal_L2.m](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/optim/proximal_L2.m#L1-L5) divides by zero, which also affects [projection_L2.m](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/optim/projection_L2.m#L1-L3).

A ball of radius zero contains only its center. A penalty of zero leaves the input unchanged. `tests/optim/test_projection.py` checks both limits.

<a id="lasso"></a>

## 10. Lasso with duplicate or zero columns

[Coordinate descent](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/stats/regLassoCCD.m#L13-L30) and [ADMM](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/stats/regLassoADMM.m#L23-L30) can initialize the coefficients with an explicit inverse of `XᵀX`. Duplicated predictors make this matrix singular. Coordinate descent also divides by the squared column norm, which vanishes for an all-zero predictor.

Python initializes with least squares and assigns zero to an uninformative coordinate with zero denominator. When several coefficient vectors solve the same problem, compare predictions and objective values. See `test_lasso_rank_deficient_and_zero_columns` in `tests/stats/test_regression_lasso.py`.

<a id="svm"></a>

## 11. Hinge-loss SVM without a free support vector

The [dual classifier](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/svm/svm_classification_dual.m#L53-L70) estimates its intercept by averaging over `0 < αᵢ < C`. With `x = (−1, 1)`, classes `(−1, 1)` and `C = 0.1`, both multipliers equal the upper bound. The mean is empty.

Python derives the interval allowed by the optimality conditions and uses its midpoint. Here the interval is `[−0.8, 0.8]`, so the intercept is zero. `tests/svm/test_svm.py` checks this case, shifted data and the interval implied by non-support points. Squared hinge has a different slack condition and is tested separately.

<a id="conventions"></a>

## Modeling choices

- **EWMA.** [Historical initialization](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/maths/compute_ewma.m#L17-L23) uses the full sample. For a live decision, pass `initial_volatility` known at inception. A later price shock must leave earlier estimates unchanged.
- **VARX.** [Packing complete rows before forming lags](https://github.com/lcrmorin/hfs-archive/blob/1023b2e3d2c946150b70d990823ceea89faebb6f/QuantToolbox/ects/varx_constrained_estimation_onestep.m#L61-L76) makes successive observations adjacent. To preserve calendar lags, include missing months as rows and pass `missing="preserve"`. Both timing choices have regression tests in `tests/integration/test_course_timing.py`.
- **Frank contours.** [contourCopulaFrank.m](https://github.com/lcrmorin/QuantToolBox/blob/0b44478ef71ec342f95918574c67659ce866fc9f/reference/hsf_toolbox_matlab/copula/contourCopulaFrank.m#L1-L8) already masks invalid coordinates. Python’s `frank_level_curve` does so by default. `raw=True` exposes unchecked algebra for comparisons and can give values outside the unit interval.

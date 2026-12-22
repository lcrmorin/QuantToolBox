# Source catalogue

<a id="migration-map-matlab-python"></a>

This catalogue records the MATLAB source files and their Python destinations.
The original work is Thierry Roncalli's QuantToolBox and the companion code for
*Handbook of Sustainable Finance*, available in the
[code archive](https://github.com/lcrmorin/hfs-archive).

Use the [example catalogue](examples/index.md#standalone-catalogue) to choose a
lesson. The tables here record source coverage, including combined examples and
files covered by tests or standard libraries. Source mappings describe ancestry;
they do not imply identical implementations or numerical results.

See [Library alternatives](library_alternatives.md) for implementation choices and
[Source corrections](matlab_bugs_found.md) for documented numerical defects.

## Module map

Status: ✅ implemented and tested; 🟨 partly covered (see Notes). The table
records toolbox source files by destination module, with standard-library
equivalents listed [below](#not-ported). Python module paths are relative to
`src/quanttoolbox/`. Maintenance and release work are tracked in the
[current package work plan](#current-package-work-plan-2026-12-20).

| Python destination file | MATLAB source files | Status | Notes |
|---|---|---|---|
| `backtest/reporting.py` | `generate_backtest.m`, `generate_backtest2.m`, `backtest_reporting.m` | ✅ | |
| `backtest/returns.py` | `price2return.m`, `price2return2.m`, `return2price.m`, `price2unfunded.m`, `unfunded2price.m`, `capitalized_libor*.m` | ✅ | |
| `backtest/stats.py` | `maximum_drawdown.m`, `static_turnover.m`, `annualized_turnover.m`, `average_return.m`, `monthly_statistics.m`, `yearly_statistics.m`, `index_repeated_data.m` | ✅ | |
| `bond/pricing.py` | `bond/compute_bond_price.m`, `compute_bond_ytm.m`, `compute_coupon_yield.m`, `quadratic_form_bond_portfolio1.m`, `quadratic_form_bond_portfolio2.m` | ✅ | `quadratic_form_bond_portfolio*.m` also exists under `hsf/` — ported once |
| `copula/dependence.py` | `copula/KendallCopula*.m`, `SpearmanCopula*.m`, `dependogram.m`, `DebyeFunction.m`, `diLogFunction.m` | ✅ | |
| `copula/families.py` | `copula/cdfCopula*.m`, `pdfCopula*.m`, `cdfConditionalCopula*.m`, `cdfSloaneCopula.m`, `contourCopula*.m`, `singularCopula*.m` | ✅ | Gumbel3 PDF not ported — original bug, see MATLAB bugs found #7 |
| `copula/simulate.py` | `copula/rndCopula*.m`, `rndnCopula.m` | ✅ | |
| `credit/reduced_form.py` | `credit/Density_Markov_Generator.m`, `Hazard_Markov_Generator.m`, `Survival_Markov_Generator.m`, `cdfExponential.m`, `pdfExponential.m`, `invExponential.m`, `rndExponential.m`, `survivalExponential.m` | ✅ | |
| `credit/structural.py` | `credit/Black_Scholes_Model.m`, `PD_Merton_Model.m`, `B0_Extended_Merton_Model.m`, `E0_Extended_Merton_Model.m`, `PD_Extended_Merton_Model.m`, `PD_Black_Cox_Model.m`, `Merton_Jump_Model.m`, `Merton_Jump_Climate_Model.m`, `Reinders_Credit_Model.m` | ✅ | |
| `dates/convert.py` | `dates/Excel2Matlab_Dates.m`, `Matlab2Excel_Dates.m`, `is_yyyymmdd.m`, `numdate.m`, `datenum2.m`, `excel_column.m` | ✅ | |
| `dates/rebalancing.py` | `dates/generic_rebalancing.m`, `annual_rebalancing.m`, `monthly_rebalancing.m`, `quarterly_rebalancing.m`, `semi_annual_rebalancing.m`, `weekly_rebalancing.m`, `generate_trading_dates.m` | ✅ | |
| `econometrics/estimation.py` | `ects/ols_estimation.m`, `ols_constrained_estimation.m`, `gmm_estimation.m`, `gmm_constrained_estimation.m`, `ml_estimation.m`, `ml_constrained_estimation.m`, `wald_test.m` | ✅ | |
| `econometrics/kalman.py` | `ects/state_space_model.m`, `ssm_set.m`, `ssm_steady_state.m`, `Kalman_filtering.m` | ✅ | |
| `econometrics/tests.py` | `ects/adf_test.m` | ✅ | Uses `statsmodels.tsa.stattools.adfuller` |
| `econometrics/var.py` | `ects/varx_cls.m`, `varx_cml.m`, `varx_ls.m`, `varx_ml.m`, `varx_order.m`, `varx_constrained_estimation_onestep.m`, `var_constrained_estimation_onestep.m` | ✅ | |
| `econometrics/whittle.py` | `ects/whittle_estimation.m`, `whittle_constrained_estimation.m`, `whittle_local_level.m`, `whittle_local_linear_trend.m`, `maths/pdgm.m`, `maths/periodogram.m` | ✅ | Jacobian bug fixed, see MATLAB bugs found #1 |
| `linalg/special_matrices.py` | `matrix/vec.m`, `vech.m`, `vecr.m`, `xpnd.m`, `commutation_matrix.m`, `duplication_matrix.m`, `elimination_matrix.m`, `reshapec.m`, `reshaper.m`, `diagrv.m`, `lowmat.m`, `upmat.m`, `design.m` | ✅ | |
| `maths/numerical_diff.py` | `maths/numerical_gradient.m`, `numerical_hessian.m`, `numerical_jacobian.m`, `sign_operator.m` | ✅ | |
| `maths/simulation.py` | `maths/simulate_gbm.m`, `simulate_gbm2.m`, `simulate_multi_gbm.m`, `compute_ewma.m`, `momentum_ewma.m`, `volatility_target.m`, `algebraic_riccati_equation.m`, `lyapunov_equation.m` | ✅ | `simulate_multi_gbm` reimplemented correctly, see MATLAB bugs found #2 |
| `mixtures/gaussian_mixture.py` | `mixture/mixture_*.m`, `estimate_em_mixture.m`, `logl_em_mixture.m` | ✅ | |
| `mixtures/jump_diffusion.py` | `mixture/jump_*.m`, `bivariate_lognormal_skewness.m`, `lognormal_moments.m`, `lognormal_skewness.m` | ✅ | |
| `optim/bisection.py` | `optim/bisection.m`, `bisection2.m`, `explicit2implicit.m`, `implicit2explicit.m` | ✅ | |
| `optim/projection.py` | `optim/projection_L1.m`, `projection_L2.m`, `projection_Linfinity.m`, `projection_box_L2.m` | ✅ | |
| `optim/proximal.py` | `optim/proximal_L1.m`, `proximal_L2.m`, `proximal_Linfinity.m`, `proximal_bounds.m`, `proximal_equality.m`, `proximal_inequality.m`, `proximal_linear_constraints.m`, `proximal_max.m`, `proximal_turnover.m`, `soft_thresholding.m` | ✅ | Python convergence checks corrected on 2026-12-20; independent feasibility/nearest-point tests, see MATLAB bugs found #5 |
| `optim/quadprog.py` | `optim/quadprog_bc_ccd.m`, `quadprog_lasso.m`, `quadprog_mixed_norm.m`, `quadprog_mixed2_norm.m`, `quadprog_ridge.m`, `quadprog_turnover.m`, `qp_hyperplane.m` | ✅ | |
| `portfolio/black_litterman.py` | `rpb/compute_Black_Litterman_moments.m`, `implied_risk_premia.m` | ✅ | |
| `portfolio/erc_mdp.py` | `rpb/compute_erc_portfolio.m`, `mloapa/compute_ERC_*.m`, `compute_MDP_ADMM.m` | ✅ | |
| `portfolio/mean_variance.py` | `rpb/compute_mvo_portfolio*.m`, `compute_minvar_portfolio.m`, `mloapa/compute_MinVar_ADMM*.m`, `compute_MDP_ADMM.m`, `compute_mdp_*.m` | ✅ | |
| `portfolio/risk_budgeting.py` | `rpb/compute_rb_*.m`, `crb/compute_rb_sd_*.m`, `mloapa/compute_ERC_*.m`, `lagrange_rb_sd.m` | ✅ | Newton positivity floor added, see MATLAB bugs found #3 |
| `portfolio/tracking_error.py` | `rpb/compute_te_portfolio*.m`, `compute_minimum_te_portfolio.m`, `compute_te_portfolio_mixed_norm.m` | ✅ | |
| `spline/spline.py` | `spline/csspline.m`, `dspline.m`, `fspline.m`, `intspline.m`, `invspline.m`, `band.m`, `bandrv.m`, `bandsolpd.m`, `rotater.m` | ✅ | |
| `stats/distributions.py` | `stats/cdfn.m`, `cdfni.m`, `cdft.m`, `cdfti.m`, `cdftc.m`, `cdfchi2.m`, `cdfchi2c.m`, `cdff.m`, `cdffc.m`, `cdfmvn.m`, `pdfmvn.m`, `pdfn.m`, `rndmvn.m`, `gqf1_*.m`, `gqf2_*.m`, `cdfSN*.m`/`pdfSN.m`/`momSN.m`/`rndSN.m`, `cdfST*.m`/`pdfST.m`/`momST.m`/`rndST.m`, `cdfBates.m`/`pdfBates.m`, `cdfbeta.m`/`pdfbeta.m`, `cdfig.m`/`pdfig.m`, `cdfln.m`/`pdfln.m`, `cdfNormalRatio.m`/`pdfNormalRatio.m`, `pdfPoissonBinomial.m`, `cdfchi2i.m`, `pdft.m`, `compute_cdf_order_statistics.m`, `compute_inv_cdf_order_statistics.m`, `constant_correlation_matrix.m` | ✅ | |
| `stats/dose_response.py` | `stats/drcHormetic1.m`, `drcHormetic2.m`, `drcLogLogistic.m`, `drcLogNormal.m`, `drcWeibull1.m`, `drcWeibull2.m` | ✅ | |
| `stats/moments.py` | `stats/skewness_coefficient.m`, `kurtosis_coefficient.m`, `herfindahl_index.m`, `mean_absolute_difference.m`, `cov2cor.m`, `cor2cov.m`, `corrx.m`, `pearson_correlation.m`, `active_share*.m`, `asynchronous_cov.m`, `weekly_cov.m`, `rolling_correlation.m`, `rolling_volatility.m` | ✅ | |
| `stats/multivariate.py` | `stats/cdfbvn.m`, `pdfbvn.m`, `cdfbvt.m` | ✅ | `genz/*.m` superseded by `scipy`, see Library alternatives |
| `stats/regression/kernel.py` | `stats/regKernelDensity.m`, `regKernelMean.m`, `regKernelQuantile.m`, `regKernelPayoff.m` | ✅ | |
| `stats/regression/lasso.py` | `stats/regLassoCCD.m`, `regLassoADMM.m`, `regLasso.m`, `selectLasso.m`, `regElasticNet.m` | ✅ | Standalone `selectLasso` wrapper intentionally not added after review: existing coefficient paths provide first-entry ordering, now demonstrated in notebook 15b with ties/never-active caveats |
| `stats/regression/ols.py` | `stats/regOLS.m`, `regCenter.m`, `regStandardize.m`, `regCND.m`, `regPCA.m` | ✅ | |
| `stats/regression/quantile.py` | `stats/quantile_regression.m`, `qrCopulaNormal.m`, `qrCopulaStudent.m` | ✅ | |
| `stats/regression/ridge.py` | `stats/regRidge.m`, `regRidge2.m` | ✅ | |
| `stats/regression/robust.py` | `ects/robust_regression.m`, `robust_huber_regression.m`, `robust_lad_regression.m`, `robust_quantile_regression.m`, `robust_inverse_quantile_regression.m` | ✅ | |
| `sustainable_finance/carbon.py` | `hsf/carbon_budget_linear.m`, `carbon_budget_linear_reduction.m`, `carbon_budget_linear_trend.m`, `carbon_budget_piecewise.m`, `carbon_budget_compound_reduction.m`, `carbon_budget_Reduction.m` | ✅ | |
| `sustainable_finance/climate.py` | `hsf/dice_temperature_matrix.m`, `dice_temperature_simulation.m` | ✅ | |
| `sustainable_finance/ecology.py` | `hsf/species_area_relationship.m`, `endemics_area_relationship.m`, `species_abundance_distribution.m`, `hurlbert.m` | ✅ | |
| `sustainable_finance/entropy.py` | `hsf/shannon_entropy.m`, `shannon_entropy_markov_chain.m`, `estimate_markov_generator.m` | ✅ | |
| `sustainable_finance/esg.py` | `hsf/compute_esg_beta_star.m`, `compute_esg_minimum_variance.m`, `compute_pedersen_portfolio.m` | ✅ | `cdp_filter.m` not ported — tied to an unshipped dataset |
| `sustainable_finance/risk.py` | `hsf/quadratic_form.m`, `quadratic_form_risk.m`, `bond_portfolio_metrics.m` | ✅ | |
| `svm/svm.py` | `svm/svm_classification_dual.m`, `svm_classification_primal.m`, `svm_regression_dual.m`, `svm_regression_primal.m` | ✅ | |
| `viz/export.py` | `tools/save_graphic.m`, `save_graphic2.m` | ✅ | |

Two groups of loose scripts sit outside the module tracker above:
`copula1.m`–`copula4.m` (worked NORTA examples, in French, at the
`hfs-archive` toolbox root) informed the NORTA teaching extension in companion
notebook 15a; they do not require new library code. `maths/arccosh.m`/`arcsinh.m`
appear in both source trees but are covered by the [Not
ported](#not-ported) list below (superseded by NumPy either way).

## Notebook-derived helpers

These mappings cover shared helpers developed in the companion notebooks. They
are not a complete source-file index for every section of those lessons. Where
no MATLAB function exists, the Python lesson is listed as the source.

| MATLAB source files | Companion notebook | Python destination file | Coverage |
|---|---|---|---|
| No corresponding MATLAB function | [02a_ratings_and_transitions.ipynb](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/02a_ratings_and_transitions.ipynb) | [`src/quanttoolbox/credit/markov_chain.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/credit/markov_chain.py) | Expected hitting times; developed in the Python lesson. |
| No corresponding MATLAB function | [13gj_conditional_default_and_portfolio_distributions.ipynb](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/13gj_conditional_default_and_portfolio_distributions.ipynb)<br>[13hi_lgd_models_and_calibration.ipynb](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/13hi_lgd_models_and_calibration.ipynb) | [`src/quanttoolbox/credit/vasicek.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/credit/vasicek.py) | Vasicek credit formulas; developed in the Python lessons. |
| No corresponding MATLAB function | [Net-zero portfolio optimization](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/11fghil_net_zero_pathways_portfolios_and_risk.ipynb#part-11hi) | [`src/quanttoolbox/linalg/rank_reduction.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/linalg/rank_reduction.py) | Equality-constraint preprocessing; developed in the Python lesson. |
| [`HSF/11. Portfolio Optimization/chap11_net_zero5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/11.%20Portfolio%20Optimization/chap11_net_zero5.m) | [Net-zero portfolio optimization](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/11fghil_net_zero_pathways_portfolios_and_risk.ipynb#part-11hi) | [`src/quanttoolbox/optim/l1_minimize.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/optim/l1_minimize.py) | Direct SLSQP comparison plus an exact transformed-L1 epigraph LP with general linear constraints for the duration-neutral portfolio example. |
| No corresponding MATLAB function | [03b_pastor_pedersen_te.ipynb](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/03b_pastor_pedersen_te.ipynb) | [`src/quanttoolbox/portfolio/attribution.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/portfolio/attribution.py) | Reference-portfolio beta decomposition; developed in the Python lesson. |
| [`HSF/2. ESG Scoring/chap2_scoring9.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/2.%20ESG%20Scoring/chap2_scoring9.m)<br>[`HSF/2. ESG Scoring/chap2_scoring10.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/2.%20ESG%20Scoring/chap2_scoring10.m) | [02b_scoring_methodology.ipynb](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/02b_scoring_methodology.ipynb) | [`src/quanttoolbox/stats/scoring.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/stats/scoring.py) | Score transformations and aggregation. |
| [`HSF/5. Impact Investing/blended_finance_simulation.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/5.%20Impact%20Investing/blended_finance_simulation.m) | [05a_impact_market_instruments.ipynb](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/05a_impact_market_instruments.ipynb) | [`src/quanttoolbox/sustainable_finance/impact.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/sustainable_finance/impact.py) | Blended-finance cash flows and loss allocation. |
| [`HSF/8. Economic Modeling/chap8_physic4d.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/8.%20Economic%20Modeling/chap8_physic4d.m)<br>[`HSF/8. Economic Modeling/chap8_physic4e.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/8.%20Economic%20Modeling/chap8_physic4e.m)<br>[`HSF/8. Economic Modeling/chap8_physic4h.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/8.%20Economic%20Modeling/chap8_physic4h.m)<br>[`HSF/8. Economic Modeling/chap8_physic4i.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/8.%20Economic%20Modeling/chap8_physic4i.m)<br>[`HSF/8. Economic Modeling/chap8_physic4j.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/8.%20Economic%20Modeling/chap8_physic4j.m)<br>[`HSF/12. Physical Risk/compute_horizontal_resolution.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/12.%20Physical%20Risk/compute_horizontal_resolution.m) | [Ice-albedo feedback](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/08cd_nonlinear_climate_dynamics.ipynb#part-08c)<br>[Geography and map projections](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/12bcd_geography_and_climate_model_resolution.ipynb#part-12b)<br>[Climate-model resolution](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/12bcd_geography_and_climate_model_resolution.ipynb#part-12cd) | [`src/quanttoolbox/sustainable_finance/physical_risk.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/sustainable_finance/physical_risk.py) | Ice-albedo and horizontal-resolution formulas. Angular inversion and Wiechel projection were developed in Python. |
| [`HSF/10. Transition Risk/chap10_externality5a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/10.%20Transition%20Risk/chap10_externality5a.m)<br>[`HSF/10. Transition Risk/chap10_externality5b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/10.%20Transition%20Risk/chap10_externality5b.m)<br>[`HSF/10. Transition Risk/chap10_externality5d.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/10.%20Transition%20Risk/chap10_externality5d.m) | [10cde_externalities_and_environmental_policy.ipynb](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/10cde_externalities_and_environmental_policy.ipynb) | [`src/quanttoolbox/sustainable_finance/policy.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/sustainable_finance/policy.py) | Combined price-versus-quantity policy examples. |
| [`HSF/16. Exercise Solution/chap16_chap10_exercise1a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/16.%20Exercise%20Solution/chap16_chap10_exercise1a.m)<br>[`HSF/16. Exercise Solution/chap16_chap10_exercise1b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/HSF/16.%20Exercise%20Solution/chap16_chap10_exercise1b.m) | [16e_chap10_transition_risk_welfare.ipynb](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/16e_chap10_transition_risk_welfare.ipynb) | [`src/quanttoolbox/sustainable_finance/welfare.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/sustainable_finance/welfare.py) | Combined Cobb–Douglas demand and welfare calculations. |

## Not ported

The following utilities are covered by standard libraries and do not need
separate toolbox implementations.

| Original MATLAB source | Superseded by |
|---|---|
| `matrix/rows.m`, `cols.m`, `sumc.m`, `meanc.m`, `stdc.m`, `maxc.m`, `minc.m`, `prodc.m` | Native NumPy (`.shape`, `.sum()`, `.mean()`, `.std()`, ...) |
| `tools/packr.m`, `selif.m`, `seqa.m`, `lag1.m`, `lagn.m`, `missrv.m`, `miss.m`, `rev.m`, `trimr.m` | pandas/NumPy idioms (`.dropna()`, boolean indexing, `np.arange`, `.shift()`, `.fillna()`, slicing) |
| `export/*.m` (16 files) | `matplotlib.pyplot.savefig(dpi=..., bbox_inches="tight")` |
| `latex/*.m`, `tools/latex_sa.m`, `latex_tabular.m` | `pandas.DataFrame.to_latex()` / Jinja2 templates |
| `init_color.m` | matplotlib style sheets |
| `init_global.m` | `quanttoolbox.config` dataclasses |
| `maths/arccosh.m`, `arcsinh.m` | `numpy.arccosh`/`numpy.arcsinh` |

<a id="example-translation-tracker"></a>

## Example source catalogue

The tables cover 138 scripts in the original `Examples/` folder. Each row
names the source and its Python destination, including shared destinations for
combined examples. Source paths are relative to the code archive; Python paths
are relative to this repository. A test file means the behavior is checked in
tests without a separate worked example.

The 11 introductory MATLAB lessons in `tutorial/` are outside the package scope.
The [lesson catalogue](https://github.com/lcrmorin/HSF-Notebooks/blob/main/INDEX.md)
groups shared techniques in the pre-course and keeps one applied notebook per
main-course lesson. The source-to-destination mappings above retain the existing
application filenames; each lesson links to the relevant technical prerequisites.

The [numerical-foundations tutorial](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/00_tutorial.ipynb#methods)
covers introductory Python and NumPy.

**Included?** records whether the example belongs in the package coverage count.
**Status:** ✅ covered; — excluded. The `selectLasso` use case is covered by
existing coefficient paths and notebook 15b; no separate wrapper is planned.
Some examples retain the calculations without reproducing the original plotting
or spreadsheet I/O.

---

### backtest/ (9 files)

| MATLAB source file | Python destination file | Included? | Status | Notes |
|---|---|---|---|---|
| [`Examples/backtest/backtest1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest1.m) | No standalone file | No | — | Exercises `fillmiss`/`findnomiss`, now private helpers, not public functions |
| [`Examples/backtest/backtest2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest2.m) | [`docs/examples/backtest/backtest2.py`](examples/backtest/backtest2.py) | Yes | ✅ | 3 rebalancing schedules (single, 4 fixed positions, date-subset) |
| [`Examples/backtest/backtest3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest3.m) | [`docs/examples/backtest/backtest3.py`](examples/backtest/backtest3.py) | Yes | ✅ | `generate_backtest` at 4 rebalancing frequencies |
| [`Examples/backtest/backtest4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest4.m) | [`docs/examples/backtest/backtest4.py`](examples/backtest/backtest4.py) | Yes | ✅ | Per-asset bid/ask transaction costs; turnover cross-checked against `static_turnover` |
| [`Examples/backtest/backtest5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/backtest5.m) | [`docs/examples/backtest/backtest5.py`](examples/backtest/backtest5.py) | Yes | ✅ | Flat transaction cost under the actually-exercised rebalancing schedule |
| [`Examples/backtest/fillmiss1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/fillmiss1.m) | No standalone file | No | — | Same reason as `backtest1.m` |
| [`Examples/backtest/mdd1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/mdd1.m) | [`docs/examples/backtest/mdd1.py`](examples/backtest/mdd1.py) | Yes | ✅ | `maximum_drawdown`, relative mode |
| [`Examples/backtest/unfunded1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/unfunded1.m) | [`docs/examples/backtest/unfunded1.py`](examples/backtest/unfunded1.py) | Yes | ✅ | Funded vs. two unfunded formulations, cross-checked against each other |
| [`Examples/backtest/unfunded2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/backtest/unfunded2.m) | [`docs/examples/backtest/unfunded2.py`](examples/backtest/unfunded2.py) | Yes | ✅ | Small hand-traceable n=8 version of `unfunded1.py`'s round-trip |

### dates/ (5 files)

| MATLAB source file | Python destination file | Included? | Status | Notes |
|---|---|---|---|---|
| [`Examples/dates/date1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/dates/date1.m) | No standalone file | No | — | Excel I/O only, no numeric core to keep |
| [`Examples/dates/date2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/dates/date2.m) | No standalone file | No | — | Excel I/O only |
| [`Examples/dates/date3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/dates/date3.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |
| [`Examples/dates/date4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/dates/date4.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | Identical `generate_trading_dates` call already covered by `date3.m` |
| [`Examples/dates/rebalancing_dates.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/dates/rebalancing_dates.m) | [`tests/dates/test_rebalancing.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/tests/dates/test_rebalancing.py) | Yes | ✅ | Reads a MATLAB `.mat`/`datetime` file; underlying functions covered by the test suite with synthetic data instead |

### ects/ (39 `.m` files; 9 `.asc` data files are not examples)

| MATLAB source file | Python destination file | Included? | Status | Notes |
|---|---|---|---|---|
| [`Examples/ects/gmm1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/gmm1.m) | [`docs/examples/ects/gmm1.py`](examples/ects/gmm1.py) | Yes | ✅ | OLS/MLE/GMM, unconstrained and restricted, one missing y |
| [`Examples/ects/kalman1a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman1a.m) | [`docs/examples/ects/panel1.py`](examples/ects/panel1.py) | Yes | ✅ | Byte-identical to `panel1.m` — already translated as `panel1.py` |
| [`Examples/ects/kalman1b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman1b.m) | [`docs/examples/ects/kalman1b.py`](examples/ects/kalman1b.py) | Yes | ✅ | Time-domain ML under two Kalman a0 choices, compared post-hoc |
| [`Examples/ects/kalman1c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman1c.m) | [`docs/examples/ects/kalman1c.py`](examples/ects/kalman1c.py) | Yes | ✅ | Time-domain vs. frequency-domain (Whittle) ML, cross-checked against `whittle1.py` |
| [`Examples/ects/kalman2a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman2a.m) | [`docs/examples/ects/kalman2a.py`](examples/ects/kalman2a.py) | Yes | ✅ | Local Linear Trend Kalman filter on Gnp.asc, fixed variance parameters |
| [`Examples/ects/kalman2b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman2b.m) | [`docs/examples/ects/kalman2b.py`](examples/ects/kalman2b.py) | Yes | ✅ | LLT model, Whittle (frequency-domain) ML on Gnp.asc |
| [`Examples/ects/kalman2c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman2c.m) | [`docs/examples/ects/kalman2c.py`](examples/ects/kalman2c.py) | Yes | ✅ | LLT model, time-domain ML; cross-checked against `kalman2b.py` |
| [`Examples/ects/kalman3a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3a.m) | [`docs/examples/ects/kalman3a.py`](examples/ects/kalman3a.py) | Yes | ✅ | 2-state/2-obs SSM filter on Kalman3.asc, from steady-state initial mean/covariance |
| [`Examples/ects/kalman3b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3b.m) | [`docs/examples/ects/kalman3b.py`](examples/ects/kalman3b.py) | Yes | ✅ | Same model/data as `kalman3a.py` via the time-varying code path; reproduces it exactly |
| [`Examples/ects/kalman3c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3c.m) | [`docs/examples/ects/kalman3c.py`](examples/ects/kalman3c.py) | Yes | ✅ | Filtered state + 95% confidence band |
| [`Examples/ects/kalman3d.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman3d.m) | [`docs/examples/ects/kalman3d.py`](examples/ects/kalman3d.py) | Yes | ✅ | ML recovery of all 11 free SSM parameters |
| [`Examples/ects/kalman4a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman4a.m) | [`docs/examples/ects/kalman4a.py`](examples/ects/kalman4a.py) | Yes | ✅ | Simulated random-walk-coefficient regression; time-varying-Z Kalman filter recovers the path |
| [`Examples/ects/kalman4b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/kalman4b.m) | [`docs/examples/ects/kalman4b.py`](examples/ects/kalman4b.py) | Yes | ✅ | Same simulation as `kalman4a.py`, with variances estimated by ML |
| [`Examples/ects/ml1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml1.m) | No standalone file | No | — | Near-duplicate of `ml2.m`; its distinctive feature (string-name function dispatch) has no Python equivalent |
| [`Examples/ects/ml1_fn.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml1_fn.m) | No standalone file | No | — | Helper for `ml1.m`, not a standalone example |
| [`Examples/ects/ml2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml2.m) | [`docs/examples/ects/ml2.py`](examples/ects/ml2.py) | Yes | ✅ | OLS vs. Gaussian-MLE covariance, Hessian/OPG/HC estimators |
| [`Examples/ects/ml3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml3.m) | [`docs/examples/ects/ml3.py`](examples/ects/ml3.py) | Yes | ✅ | Beta-distribution MLE (LGD modeling), Hessian/OPG/HC covariance |
| [`Examples/ects/ml4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ml4.m) | [`docs/examples/ects/ml4.py`](examples/ects/ml4.py) | Yes | ✅ | Numerical vs. analytical Jacobian/Hessian, all 3 covariance estimators |
| [`Examples/ects/ols1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/ols1.m) | [`docs/examples/regression.md`](examples/regression.md) | Yes | ✅ | See `examples/regression.md` |
| [`Examples/ects/panel1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/panel1.m) | [`docs/examples/ects/panel1.py`](examples/ects/panel1.py) | Yes | ✅ | Local-level Kalman filter example (Harvey 1990), not panel data despite the filename |
| [`Examples/ects/quantile1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/quantile1.m) | [`docs/examples/ects/quantile1.py`](examples/ects/quantile1.py) | Yes | ✅ | Pinball-loss minimization vs. sorted-sample quantile vs. true Normal quantile |
| [`Examples/ects/quantile2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/quantile2.m) | [`docs/examples/ects/quantile2.py`](examples/ects/quantile2.py) | Yes | ✅ | Monte Carlo OLS vs. LAD under heteroskedastic noise |
| [`Examples/ects/robust1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/robust1.m) | [`docs/examples/regression.md`](examples/regression.md) | Yes | ✅ | See `examples/regression.md` |
| [`Examples/ects/robust2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/robust2.m) | [`docs/examples/ects/robust2.py`](examples/ects/robust2.py) | Yes | ✅ | OLS/median/LAD/Huber regression |
| [`Examples/ects/robust3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/robust3.m) | [`docs/examples/ects/robust3.py`](examples/ects/robust3.py) | Yes | ✅ | OLS/median/LAD, plus quantile regression via IRLS and the exact LP formulation |
| [`Examples/ects/varx1a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1a.m) | [`docs/examples/ects/varx1a.py`](examples/ects/varx1a.py) | Yes | ✅ | VAR(2) on Lutkepohl data via `varx_estimate(..., method="ls")` |
| [`Examples/ects/varx1b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1b.m) | [`docs/examples/ects/varx1b.py`](examples/ects/varx1b.py) | Yes | ✅ | Wald test for no Granger-causality via `wald_test` |
| [`Examples/ects/varx1c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1c.m) | [`docs/examples/ects/varx1c.py`](examples/ects/varx1c.py) | Yes | ✅ | Wald test for no instantaneous causality |
| [`Examples/ects/varx1d.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1d.m) | [`docs/examples/ects/varx1d.py`](examples/ects/varx1d.py) | Yes | ✅ | Restricted VAR(2) estimated by both LS and concentrated ML |
| [`Examples/ects/varx1e.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx1e.m) | [`docs/examples/ects/varx1e.py`](examples/ects/varx1e.py) | Yes | ✅ | Lag-order selection via `varx_order` |
| [`Examples/ects/varx2a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx2a.m) | [`docs/examples/ects/varx2a.py`](examples/ects/varx2a.py) | Yes | ✅ | Reduced form of a dynamic simultaneous-equations system |
| [`Examples/ects/varx2b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx2b.m) | [`docs/examples/ects/varx2b.py`](examples/ects/varx2b.py) | Yes | ✅ | `varx2a.py`'s model with 4 coefficients restricted |
| [`Examples/ects/varx2c.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx2c.m) | [`docs/examples/ects/varx2c.py`](examples/ects/varx2c.py) | Yes | ✅ | Same restricted model via concentrated ML; cross-checked against `varx2b.py` |
| [`Examples/ects/varx3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx3.m) | [`docs/examples/ects/varx3.py`](examples/ects/varx3.py) | Yes | ✅ | Trivial 5-obs OLS vs. `varx_estimate(..., p=0)` equivalence check |
| [`Examples/ects/varx4a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx4a.m) | [`docs/examples/ects/varx4a.py`](examples/ects/varx4a.py) | Yes | ✅ | Restricted SUR (2-eq), two-step GLS |
| [`Examples/ects/varx4b.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx4b.m) | [`docs/examples/ects/varx4b.py`](examples/ects/varx4b.py) | Yes | ✅ | Restricted SUR (3-eq), two Sigma variants compared |
| [`Examples/ects/varx5a.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/varx5a.m) | [`docs/examples/ects/varx5a.py`](examples/ects/varx5a.py) | Yes | ✅ | Simultaneous-equations system, OLS/GLS-2S/GLS-3S/LIML compared |
| [`Examples/ects/whittle1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/whittle1.m) | [`docs/examples/ects/whittle1.py`](examples/ects/whittle1.py) | Yes | ✅ | Whittle local-level MLE on the same data as `panel1.m` |
| [`Examples/ects/whittle2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/ects/whittle2.m) | [`docs/examples/ects/whittle2.py`](examples/ects/whittle2.py) | Yes | ✅ | Bloomfield exponential spectral density, custom `sdf_fn` |

### maths/ (9 files)

| MATLAB source file | Python destination file | Included? | Status | Notes |
|---|---|---|---|---|
| [`Examples/maths/grad1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad1.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |
| [`Examples/maths/grad2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad2.m) | [`docs/examples/maths/grad2.py`](examples/maths/grad2.py) | Yes | ✅ | Scalar function of 2 variables (poly + log + exp) |
| [`Examples/maths/grad3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad3.m) | [`docs/examples/maths/grad3.py`](examples/maths/grad3.py) | Yes | ✅ | Elementwise function summed first, same trick as `grad1.m` |
| [`Examples/maths/grad4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad4.m) | [`docs/examples/maths/grad4.py`](examples/maths/grad4.py) | Yes | ✅ | Same elementwise-via-sum trick as `grad3.m` |
| [`Examples/maths/grad5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/grad5.m) | [`docs/examples/maths/grad5.py`](examples/maths/grad5.py) | Yes | ✅ | Both scalar and explicit-sum formulations |
| [`Examples/maths/hess1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/hess1.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |
| [`Examples/maths/hess2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/hess2.m) | [`docs/examples/maths/hess2.py`](examples/maths/hess2.py) | Yes | ✅ | Numerical gradient + Hessian vs. analytical |
| [`Examples/maths/pdgm1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/pdgm1.m) | [`docs/examples/maths/pdgm1.py`](examples/maths/pdgm1.py) | Yes | ✅ | Raw periodogram of a 4-obs series, verified against the source's own comment |
| [`Examples/maths/pdgm2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/maths/pdgm2.m) | [`docs/examples/maths/pdgm2.py`](examples/maths/pdgm2.py) | Yes | ✅ | Same as `pdgm1.py`, 8-obs series |

### matrix/ (9 files)

| MATLAB source file | Python destination file | Included? | Status | Notes |
|---|---|---|---|---|
| [`Examples/matrix/design1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/design1.m) | No standalone file | No | — | `design()`'s rounding behavior is exercised directly by the test suite instead |
| [`Examples/matrix/matrix1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/matrix1.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | Elimination/duplication/commutation matrix shapes and sums |
| [`Examples/matrix/matrix2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/matrix2.m) | [`docs/examples/matrix/matrix2.py`](examples/matrix/matrix2.py) | Yes | ✅ | 7 matrix identities checked for M=1..10 |
| [`Examples/matrix/reshape1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/reshape1.m) | [`docs/examples/matrix/reshape1.py`](examples/matrix/reshape1.py) | Yes | ✅ | vech/xpnd (both orderings) and reshaper/reshapec |
| [`Examples/matrix/shiftc1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/shiftc1.m) | No standalone file | No | — | Exercises `shiftc`, superseded by `numpy.roll`/slicing |
| [`Examples/matrix/shiftr1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/shiftr1.m) | No standalone file | No | — | Exercises `shiftr`, same reason |
| [`Examples/matrix/submat1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/submat1.m) | No standalone file | No | — | Exercises `submat`, superseded by NumPy fancy indexing |
| [`Examples/matrix/vec1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/vec1.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |
| [`Examples/matrix/vech1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/matrix/vech1.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |

### optim/ (11 files)

| MATLAB source file | Python destination file | Included? | Status | Notes |
|---|---|---|---|---|
| [`Examples/optim/bisection1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/bisection1.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |
| [`Examples/optim/explicit1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/explicit1.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |
| [`Examples/optim/explicit2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/explicit2.m) | [`docs/examples/optim/explicit2.py`](examples/optim/explicit2.py) | Yes | ✅ | Explicit/implicit round-trip for one constraint |
| [`Examples/optim/explicit3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/explicit3.m) | [`docs/examples/optim/explicit3.py`](examples/optim/explicit3.py) | Yes | ✅ | Explicit-to-implicit for 3 simultaneous zero-restrictions |
| [`Examples/optim/prox_L1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/prox_L1.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |
| [`Examples/optim/prox_L2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/prox_L2.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |
| [`Examples/optim/prox_Linfinity.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/prox_Linfinity.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |
| [`Examples/optim/prox_turnover1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/prox_turnover1.m) | [`docs/examples/optim/prox_turnover1.py`](examples/optim/prox_turnover1.py) | Yes | ✅ | Proximal-L1 vs. both projection-L1 algorithms |
| [`Examples/optim/prox_turnover2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/prox_turnover2.m) | No standalone file | No | — | Exercises `proximal_turnover` via MATLAB-only `fminunc`/`optimoptions`; function already covered by the test suite |
| [`Examples/optim/proximal1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/proximal1.m) | [`docs/examples/optim/proximal1.py`](examples/optim/proximal1.py) | Yes | ✅ | Bounds, inequalities, equalities, combined linear constraints |
| [`Examples/optim/turnover1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/optim/turnover1.m) | [`docs/examples/building_blocks.md`](examples/building_blocks.md) | Yes | ✅ | See `examples/building_blocks.md` |

### rpb/ (21 files)

| MATLAB source file | Python destination file | Included? | Status | Notes |
|---|---|---|---|---|
| [`Examples/rpb/test_bl1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl1.m) | [`docs/examples/black_litterman.md`](examples/black_litterman.md) | Yes | ✅ | See `examples/black_litterman.md` |
| [`Examples/rpb/test_bl2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl2.m) | [`docs/examples/rpb/test_bl2.py`](examples/rpb/test_bl2.py) | Yes | ✅ | Sensitivity analysis across 5 view scenarios |
| [`Examples/rpb/test_bl3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl3.m) | [`docs/examples/rpb/test_bl3.py`](examples/rpb/test_bl3.py) | Yes | ✅ | Sigma-target MVO mode |
| [`Examples/rpb/test_bl4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl4.m) | [`docs/examples/rpb/test_bl4.py`](examples/rpb/test_bl4.py) | Yes | ✅ | TE-target-matching mode |
| [`Examples/rpb/test_bl5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl5.m) | [`docs/examples/rpb/test_bl5.py`](examples/rpb/test_bl5.py) | Yes | ✅ | TE-target-matching plus a full-view Black-Litterman example |
| [`Examples/rpb/test_bl6.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_bl6.m) | [`docs/examples/rpb/test_bl6.py`](examples/rpb/test_bl6.py) | Yes | ✅ | Raw `quadprog` call plus TE-target-matching and a gamma-recovery check |
| [`Examples/rpb/test_box1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_box1.m) | [`docs/examples/rpb/test_box1.py`](examples/rpb/test_box1.py) | Yes | ✅ | ERC + box-constrained RB at progressively wider bounds |
| [`Examples/rpb/test_erc1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_erc1.m) | [`docs/examples/risk_budgeting.md`](examples/risk_budgeting.md) | Yes | ✅ | See `examples/risk_budgeting.md` |
| [`Examples/rpb/test_erc2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_erc2.m) | [`docs/examples/rpb/test_erc2.py`](examples/rpb/test_erc2.py) | Yes | ✅ |  |
| [`Examples/rpb/test_erc3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_erc3.m) | [`docs/examples/rpb/test_erc3.py`](examples/rpb/test_erc3.py) | Yes | ✅ |  |
| [`Examples/rpb/test_lasso1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso1.m) | [`docs/examples/rpb/test_lasso1.py`](examples/rpb/test_lasso1.py) | Yes | ✅ | Unconstrained/budget-constrained MVO plus ridge/lasso |
| [`Examples/rpb/test_lasso2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso2.m) | [`docs/examples/rpb/test_lasso2.py`](examples/rpb/test_lasso2.py) | Yes | ✅ | Representative points from the ridge/lasso static/dynamic sweep |
| [`Examples/rpb/test_lasso3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso3.m) | [`docs/examples/rpb/test_lasso3.py`](examples/rpb/test_lasso3.py) | Yes | ✅ | Ridge/lasso penalties via `solve_qp` |
| [`Examples/rpb/test_lasso4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso4.m) | [`docs/examples/rpb/test_lasso3.py`](examples/rpb/test_lasso3.py) | Yes | ✅ | Byte-identical to `test_lasso3.m` |
| [`Examples/rpb/test_lasso5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_lasso5.m) | [`docs/examples/rpb/test_lasso5.py`](examples/rpb/test_lasso5.py) | Yes | ✅ | Mixed ridge+lasso penalties toward two target vectors |
| [`Examples/rpb/test_minvar1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_minvar1.m) | [`docs/examples/mean_variance.md`](examples/mean_variance.md) | Yes | ✅ | See `examples/mean_variance.md` |
| [`Examples/rpb/test_minvar2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_minvar2.m) | [`docs/examples/rpb/test_minvar2.py`](examples/rpb/test_minvar2.py) | Yes | ✅ | MinVar with general linear constraints |
| [`Examples/rpb/test_mvo1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_mvo1.m) | [`docs/examples/mean_variance.md`](examples/mean_variance.md) | Yes | ✅ | See `examples/mean_variance.md` |
| [`Examples/rpb/test_mvo2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_mvo2.m) | [`docs/examples/rpb/test_mvo2.py`](examples/rpb/test_mvo2.py) | Yes | ✅ | Gamma-, mu-, and sigma-problem modes |
| [`Examples/rpb/test_mvo3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_mvo3.m) | [`docs/examples/rpb/test_mvo3.py`](examples/rpb/test_mvo3.py) | Yes | ✅ | Sigma-problem under 3 weight-bound configurations |
| [`Examples/rpb/test_te1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/rpb/test_te1.m) | [`docs/examples/mean_variance.md`](examples/mean_variance.md) | Yes | ✅ | See `examples/mean_variance.md` |

### stats/ (18 files; `ridge.inc` is a shared data snippet, not an example)

| MATLAB source file | Python destination file | Included? | Status | Notes |
|---|---|---|---|---|
| [`Examples/stats/count1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/count1.m) | No standalone file | No | — | Exercises `counts`/`countmiss`, superseded by `np.histogram`/`pd.value_counts` |
| [`Examples/stats/cov1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/cov1.m) | [`docs/examples/stats/cov1.py`](examples/stats/cov1.py) | Yes | ✅ | Closed-form OLS vs. Gaussian MLE, Hessian/OPG/HC standard errors |
| [`Examples/stats/elasticnet1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/elasticnet1.m) | [`docs/examples/stats/elasticnet1.py`](examples/stats/elasticnet1.py) | Yes | ✅ | Elastic net path (alpha=0.5) |
| [`Examples/stats/elasticnet2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/elasticnet2.m) | [`docs/examples/stats/elasticnet1.py`](examples/stats/elasticnet1.py) | Yes | ✅ | Same translation as `elasticnet1.m` (alpha=0.25) |
| [`Examples/stats/kalman1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/kalman1.m) | [`docs/examples/stats/kalman1.py`](examples/stats/kalman1.py) | Yes | ✅ | Time-varying-beta model, box-constrained MLE |
| [`Examples/stats/kalman2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/kalman2.m) | [`docs/examples/stats/kalman2.py`](examples/stats/kalman2.py) | Yes | ✅ | Same model as `kalman1.py`, deliberately bad start |
| [`Examples/stats/kernel1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/kernel1.m) | [`docs/examples/stats/kernel1.py`](examples/stats/kernel1.py) | Yes | ✅ | Gaussian kernel density on two correlated series |
| [`Examples/stats/lasso1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/lasso1.m) | [`docs/examples/stats/lasso1.py`](examples/stats/lasso1.py) | Yes | ✅ | Lambda-sweep with R²/df/complexity reporting |
| [`Examples/stats/lasso2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/lasso2.m) | [`docs/examples/stats/lasso2.py`](examples/stats/lasso2.py) | Yes | ✅ | Penalized-form lasso path |
| [`Examples/stats/lasso3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/lasso3.m) | Existing path API and [lesson 15b](https://github.com/lcrmorin/HSF-Notebooks/blob/main/notebooks/hsf/15b_lasso_regularization_path.ipynb) | Yes | ✅ | First-entry ordering is covered without a separate wrapper |
| [`Examples/stats/ml_ols.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/ml_ols.m) | [`docs/examples/stats/cov1.py`](examples/stats/cov1.py) | No | — | Helper for `cov1.m`, inlined directly into `cov1.py` |
| [`Examples/stats/pca1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/pca1.m) | [`docs/examples/stats/pca1.py`](examples/stats/pca1.py) | Yes | ✅ |  |
| [`Examples/stats/qreg1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/qreg1.m) | [`docs/examples/stats/qreg1.py`](examples/stats/qreg1.py) | Yes | ✅ | Linear quantile regression at 9 tau levels |
| [`Examples/stats/qreg2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/qreg2.m) | [`docs/examples/stats/qreg2.py`](examples/stats/qreg2.py) | Yes | ✅ | Local-linear/quadratic kernel mean & quantile regression |
| [`Examples/stats/quantile1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/quantile1.m) | No standalone file | No | — | Exercises `quantile_classification`/`unique2`, superseded by `pd.qcut`/`np.unique` |
| [`Examples/stats/quantile2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/quantile2.m) | No standalone file | No | — | Same reason as `quantile1.m` |
| [`Examples/stats/ridge1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/ridge1.m) | [`docs/examples/regression.md`](examples/regression.md) | Yes | ✅ | See `examples/regression.md` |
| [`Examples/stats/ridge2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/stats/ridge2.m) | [`docs/examples/stats/ridge2.py`](examples/stats/ridge2.py) | Yes | ✅ | `ridge_tau_targeted` cross-checked against fixed-lambda `ridge` |

### svm/ (12 files)

| MATLAB source file | Python destination file | Included? | Status | Notes |
|---|---|---|---|---|
| [`Examples/svm/svm1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm1.m) | [`docs/examples/svm.md`](examples/svm.md) | Yes | ✅ | See `examples/svm.md` |
| [`Examples/svm/svm2.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm2.m) | [`docs/examples/svm/svm2.py`](examples/svm/svm2.py) | Yes | ✅ |  |
| [`Examples/svm/svm3.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm3.m) | [`docs/examples/svm/svm3.py`](examples/svm/svm3.py) | Yes | ✅ | Matches `svm4.py` exactly (primal/dual duality) |
| [`Examples/svm/svm4.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm4.m) | [`docs/examples/svm/svm4.py`](examples/svm/svm4.py) | Yes | ✅ | Matches `svm3.py` exactly |
| [`Examples/svm/svm5.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm5.m) | [`docs/examples/svm/svm5.py`](examples/svm/svm5.py) | Yes | ✅ | Covered by `svm3`/`svm4` at 4 representative C values |
| [`Examples/svm/svm6.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm6.m) | [`docs/examples/svm/svm6.py`](examples/svm/svm6.py) | Yes | ✅ | OLS/LAD/quantile/SVM comparison |
| [`Examples/svm/svm7.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm7.m) | [`docs/examples/svm/svm7.py`](examples/svm/svm7.py) | Yes | ✅ | Dual formulation, matches `svm6.py`'s primal results |
| [`Examples/svm/svm8.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm8.m) | [`docs/examples/svm/svm8.py`](examples/svm/svm8.py) | Yes | ✅ | Fixed-seed n=1000 synthetic dataset |
| [`Examples/svm/svm_regression_dual_theo.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm_regression_dual_theo.m) | [`src/quanttoolbox/svm/svm.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/svm/svm.py) | Yes | ✅ | Function source, not an example — merged into `svm.py` |
| [`Examples/svm/svm_regression_primal_theo.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/svm_regression_primal_theo.m) | [`src/quanttoolbox/svm/svm.py`](https://github.com/lcrmorin/QuantToolBox/blob/main/src/quanttoolbox/svm/svm.py) | Yes | ✅ | Function source, not an example — merged into `svm.py` |
| [`Examples/svm/theo6.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/theo6.m) | [`docs/examples/svm/svm6.py`](examples/svm/svm6.py) | Yes | ✅ | Duplicate of `svm6.m`'s scenario |
| [`Examples/svm/theo7.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/svm/theo7.m) | [`docs/examples/svm/svm6.py`](examples/svm/svm6.py) | Yes | ✅ | Duplicate of `svm6.m`'s scenario |

### tools/ (5 files)

| MATLAB source file | Python destination file | Included? | Status | Notes |
|---|---|---|---|---|
| [`Examples/tools/hline1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/tools/hline1.m) | No standalone file | No | — | Display/formatting helper, not a ported function |
| [`Examples/tools/indnv1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/tools/indnv1.m) | No standalone file | No | — | `indnv` superseded by NumPy indexing |
| [`Examples/tools/latex1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/tools/latex1.m) | No standalone file | No | — | LaTeX table export, use `pandas.to_latex` |
| [`Examples/tools/recode1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/tools/recode1.m) | No standalone file | No | — | `recode` superseded by `numpy.where`/pandas idioms |
| [`Examples/tools/retcode1.m`](https://github.com/lcrmorin/hfs-archive/blob/main/Examples/tools/retcode1.m) | No standalone file | No | — | Return-code display helper, not a standalone function |

---

### Summary

| Folder | Total | Excluded | In scope | Covered | Remaining |
|---|---|---|---|---|---|
| `backtest/` | 9 | 2 | 7 | 7 | 0 |
| `dates/` | 5 | 2 | 3 | 3 | 0 |
| `ects/` | 39 | 2 | 37 | 37 | 0 |
| `maths/` | 9 | 0 | 9 | 9 | 0 |
| `matrix/` | 9 | 4 | 5 | 5 | 0 |
| `optim/` | 11 | 1 | 10 | 10 | 0 |
| `rpb/` | 21 | 0 | 21 | 21 | 0 |
| `stats/` | 18 | 4 | 14 | 14 | 0 |
| `svm/` | 12 | 0 | 12 | 12 | 0 |
| `tools/` | 5 | 5 | 0 | 0 | 0 |
| **Total** | **138** | **20** | **118** | **118** | **0** |

The 118 covered cases comprise 117 existing implementations/examples and one
use case covered by existing APIs: `selectLasso` ordering in notebook 15b.
Coverage does not imply a separate Python file for every original script.

<a id="current-package-work-plan-2026-12-20"></a>

## Package work plan

The active list covers integration and release preparation. Completed changes
and their original validation records remain in the
[historical work plan](https://github.com/lcrmorin/QuantToolBox/blob/main/reports/roadmap-checkpoint-2026-12-20.md).
The [replacement tracker](library_alternatives.md#current-implementation-status)
records which numerical engines are used. Source coverage above is a catalogue,
not a queue of functions to reproduce one for one.

| Work | State | Next action or acceptance condition |
|---|---|---|
| Reusable portfolio solves | Integrated and validated | Frontier/target parity, feasibility and failure recovery pass; measured construction-inclusive speedups are recorded in the integration audit. |
| Ridge, ElasticNet and Lasso paths | Integrated and validated | Current/minimum profiles cover rank-deficient fits, penalty conventions, ordering and endpoints. Named teaching algorithms remain. |
| Bates distribution | Delegated and validated | Scaled SciPy Irwin–Hall passes independent support, shape and moment checks. The missing-feature proposal is closed. |
| Library interoperability | Documented and tested | Eight runnable blocks explain statistical conventions and library mappings. |
| Technical pre-course and applied lessons | Validated | Seven combined technical lessons and 52 main-course notebooks. Chapter 8 groups related emissions and scenario applications; lesson titles describe their content. Execution evidence stays in maintenance records. |
| API reference coverage | Complete | All ten notebook-derived helper modules and public configuration dataclasses appear in the strict-built reference. |
| Standard statistics | Integrated; validation recorded separately | SciPy handles inverse-Gaussian and sample-moment calculations; normal log-density supplies the lognormal PDF. pandas handles rolling volatility. Centered rolling correlation remains local after the high-offset comparison. |
| Release 0.4.0 preparation | Prepared; publication open | Release notes, installed-artifact checks and compatible refs are recorded in the release guide. Authorize the release separately before tagging. |
| CI and release workflow | Updated | Main, pull requests and releases share validation; exact artifacts are checked before publication. |

The [integration audit](https://github.com/lcrmorin/QuantToolBox/blob/main/reports/integration-2026-12-21/summary.md)
records the earlier 1,383-test implementation and its notebook run. The later
[standard-statistics audit](https://github.com/lcrmorin/QuantToolBox/blob/main/reports/standard-statistics-2026-12-21/summary.md)
records the additional replacements and compatibility checks. See
[release preparation](release_preparation.md) for reproduction.

### Closed decisions

- Publication, Python 3.10–3.13 and minimum-dependency CI, calendar integration,
  projection fixes, special matrices, general Lasso/SVM APIs and the wording
  review are complete. They are maintained features, not recurring porting tasks.
- `selectLasso` needs no separate wrapper. Coefficient paths and notebook 15b cover
  first-entry ordering, including ties and variables that never enter the path.
- Display/export helpers, duplicate examples and standard NumPy utilities remain
  excluded. Reopen an exclusion only for a specific user requirement.
- The Gumbel3 PDF remains omitted pending a verified formula. Dataset-specific CDP
  loading remains outside the general package until a concrete data consumer exists.
- OLS, restricted VARX, spline and root contracts remain supported. New numerical
  backends require demonstrated compatibility and a measurable maintenance or user benefit.
- Historical audits, outputs and recovery copies are retained as evidence. Their
  preservation does not imply active implementation work or authorize deletion.

### Separate work

[Upstream PRs and ideas](library_alternatives.md#upstream-follow-up-2026-12-20)
have their own review and acceptance processes. They are not toolbox release
features. Research protocols, proprietary-data acquisition and empirical studies
remain in their owning projects. The notebook tracker records unavailable inputs
without turning those omissions into unconditional package tasks.

<a id="notes-for-translators"></a>

## Implementation conventions

- Every module still using MATLAB `global` state (ADMM/CCD tolerances,
  MVO problem context, GMM/ML/Whittle settings) should take the
  corresponding dataclass from `quanttoolbox.config` as an explicit
  argument with a default instance.
- `crb/` and `rpb/` together account for ~95 MATLAB files, many of them
  near-identical solver variants (ADMM/CCD/Newton/fmincon x
  unconstrained/box/linear constraints). These collapse into
  `portfolio/risk_budgeting.py` as a single class — check the original
  file names only to confirm behavioral parity during testing, not to
  preserve a 1:1 file structure.
- MATLAB is 1-indexed and column-major; watch for off-by-one loop
  bounds and `reshape`/`vec` ordering differences when porting
  arithmetic directly.
- `quadprog(...)` calls (MATLAB Optimization Toolbox) map to
  `qpsolvers.solve_qp` or `cvxpy` — solver choice affects numerical
  tolerance, so regression-test against the MATLAB output where
  precision matters (e.g. SVM support vectors).
- When translating a formula that depends on a specific
  scaling/normalization convention (e.g. a `2π` factor, a `1/n`
  normalization), verify it against a known closed-form result or a
  numerical derivative rather than trusting the transcription —
  several bugs found during this port were exactly this kind of silent
  scaling-factor mismatch.

## Course integration: shorter lessons

The current source adds `sustainable_finance/eeio.py` for the three Chapter 8
input-output lessons, `sustainable_finance/dice.py` for the explicit DICE-2013R
course calibration, and `solve_l1_linear_program` in `optim/l1_minimize.py` for
constrained transformed absolute deviations in Chapter 11. These additions are available on repository main and remain unreleased on PyPI.

The DICE course engine is separate from the historical `climate.py` interface:
output columns, growth conventions and time-step handling are explicit. Existing
historical calls retain their behavior. The five-year course trajectory is a
compatibility target; shorter steps scale transfers, forcing ramps and land decay
with time rather than repeating a five-year update.

Workbook readers, chart layouts, long literal input tables and optional reference
material remain in HSF-Notebooks. They are not new numerical package APIs.
The welfare and grid-resolution lessons reuse existing APIs. The tests include
independent small input-output economies, a CVXPY comparison for the LP and
carbon mass/unit/first-step checks for DICE.

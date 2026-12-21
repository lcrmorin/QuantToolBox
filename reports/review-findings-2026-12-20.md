# Package correctness review — 2026-12-20

The additional review found significant numerical correctness defects in backtesting, credit calibration and estimation. These are new findings beyond the fixes documented in [the December 19 report](review-fixes-2026-12-19.md). The package source and tests were not changed during this review.

The current suite still passes: **859 tests on Python 3.12.2**, in 164.88 seconds. Independent small counterexamples reproduce the failures below against the canonical local package. Passing the existing suite therefore does not cover these numerical invariants. This was a targeted review, not a proof of correctness for every module or model.

## Highest priorities

| ID | Priority | Issue | Reproduced consequence | Source |
|---|---|---|---|---|
| B1 | P1 | Rebalance costs compare holdings in different price-normalization bases. | One fully held asset priced `[100,200,200]`, with unchanged 100% allocation and 1% costs, produces wealth `[100,199,199]` and 50% turnover. No shares need to change, so the correct wealth is `[100,200,200]`. | `backtest/reporting.py:166–177` |
| B2 | P1 | Asset eligibility uses the price at the end of the future holding interval. | With two equally weighted assets, changing only a future price to NaN changes already-realized wealth from 90 to 100. This is look-ahead bias. | `backtest/reporting.py:151–159` |
| C1 | P1 | Merton calibration accepts a failed, badly scaled optimizer result. | Identical economics expressed in millions produce default probability 3.4619%; expressed in currency units, 82.7487%, with equity repricing error −58.21%. | `credit/structural.py:169–178` |
| E1 | P1 | GMM covariance calculation can stop before updating moment variance, and applies the efficient formula to arbitrary fixed weights. | Estimating the mean of `[-10,-10,10,10]` gives standard error 0.5 when started at the optimum, but 5.0 when started at 1. Both converge to the same mean; the correct asymptotic standard error is 5.0. Explicit identity weighting also returns 0.5. | `econometrics/estimation.py:274–302` |
| E2 | P1 | Maximum likelihood treats all-NaN trial likelihoods as an empty sum and accepts optimizer success. | Normal scale estimation from `[-.2,.2,-.2,.2]`, starting at .5, returns scale −.51, `converged=True`, zero valid observations and log likelihood 0. The MLE is .2. | `econometrics/estimation.py:411–426`, `488` |

P1 means a correction should precede reliance on the affected calculation. It is not a claim that every call to the module fails.

## Other confirmed correctness issues

| ID | Priority | Issue and minimal result | Source |
|---|---|---|---|
| O1 | P2 | Both vectorized bisection variants return approximately `[1,.5]` for roots `[0,.5]` in brackets `[0,1]`. Endpoint handling is collective rather than per element. A separate invalid bracket also causes valid elements to return NaN, contrary to the documented independent-element contract. | `optim/bisection.py:56–66`, `104–114` |
| B3 | P2 | Yearly beta divides covariance by portfolio variance. Portfolio returns exactly twice benchmark returns report beta .5 instead of 2. | `backtest/stats.py:350` |
| B4 | P2 | The yearly table inserts weekend zero returns and then annualizes with √260. Seven business-day prices `[100,101,100,102,101,103,102]` give headline volatility 24.0384% but yearly volatility 20.4739%. | `backtest/stats.py:195–197`, `269`, `337` |
| B5 | P2 | Documented YYYYMMDD integer date bounds are passed directly to `pd.Timestamp`. Bounds `20230102`–`20230104` produce a 1970 row of NaNs, and the comprehensive report raises `IndexError`. | `backtest/stats.py:217–218`, `296–297`; `backtest/reporting.py:344–345` |
| B6 | P2 | Entirely missing funding data is converted into zero returns. Prices `[100,110,121]` with all-NaN funding rates produce a valid-looking flat `[100,100,100]` funded/unfunded index; the spread-index function does the same. Missing funding must remain unavailable or be explicitly rejected. | `backtest/returns.py:144`, `185`, `259–265` |
| C2 | P2 | AMH and Frank simulation at independence (`theta=0`) returns NaN second coordinates. Frank at `theta=50`, eight draws, seed 0, returns two infinities. Valid copula samples must be finite and in `[0,1]`. | `copula/simulate.py:117`, `134` |
| C3 | P2 | A valid Markov chain whose target is unreachable returns negative hitting times near −2.20e16 instead of infinity. The example is `[[.1,.9,0],[.2,.8,0],[0,0,1]]`, target state 2. | `credit/markov_chain.py:31` |
| C4 | P2 | Finite Gaussian threshold caps can reverse a rating bucket. For `[[.01,.99],[0,1]]`, `inf_limit=1`, reconstructed first-bucket probability is −.148655. Tail truncation cannot justify a negative bucket probability. | `credit/vasicek.py:55–56` |
| E3 | P2 | Weighted Whittle analytical gradients apply weights twice. For a smooth positive constant spectrum and positive weights `[1,2,3,4]`, the actual internal gradient at the exact optimum is −.35087719; an independent finite difference gives 0. Numerical-gradient fitting converges, while the analytical-gradient fit fails. | `econometrics/whittle.py:125–128` |
| E4 | P2 | Singular Kalman innovations receive an artificial finite likelihood without checking their support. A deterministic known zero state assigns the same log likelihood 10.59398693 to observations 0 and 100. The impossible observation requires rejection or −infinity. | `econometrics/kalman.py:186–194` |

## Boundary handling and documented limitations

These should be distinguished from typical interior-parameter failures:

- **C5 — Already-defaulted Markov state at time zero.** `survival_markov_generator([0,1e-8], [[-.1,.1],[0,0]])` reports survival 1 for the default state at time zero, then 0 immediately afterward. It should be 0 at both horizons. Source: `credit/reduced_form.py:68`.
- **C6 — Black–Cox starting below the barrier.** Assets 80, barrier 100, drift .05, volatility .2, horizon 1 produces PD 2.08677. The function should explicitly handle already-defaulted firms or reject this domain; a probability above one is invalid. Source: `credit/structural.py:330–336`.
- **L1 — Known mean–variance target search limitation.** The module already documents that boundary checks use `gamma_max=100` but the default search interval stops at 10. With `mu=[.01,.02]`, identity covariance and long-only bounds, return .016 is attained at gamma 20 and weights `[.4,.6]`; default target matching returns NaNs. A `(0,100)` search succeeds. This is a documented inherited limitation, not a newly introduced regression. Source: `portfolio/mean_variance.py:147–150`, `210`.
- **L2 — Stable-model precondition is not validated.** `steady_state(T=2,Q=1)` returns covariance −1/3. This input violates the documented stability precondition, so this is a validation gap, not an incorrect result on a stable model. Source: `econometrics/kalman.py:97`.

## Reproduction and verification

Evidence is saved in [review-evidence-2026-12-20](review-evidence-2026-12-20/):

- `package-review-backtest.py` and its output reproduce B1–B6.
- `package-review-credit.py` and its output reproduce C1–C6.
- `package-review-econometrics.py` and its output reproduce E1–E4 and L2.
- `package-review-optim.py` and its output reproduce O1 and L1.
- `package-pytest.log` records the full 859-test pass.
- `source-manifest.json` identifies the package source reviewed.

The scripts are diagnostic reproductions of the current failures, not proposed permanent passing tests. The backtest script selects the canonical checkout explicitly; the other scripts take it from `PYTHONPATH`. They use small fixed inputs and do not write package source or notebook outputs.

The package tests were run with coverage and pytest cache output disabled for the full rerun. An earlier targeted backtest test run refreshed generated coverage/cache files. Git index access was unavailable during one review check; no commit or push was attempted.

## Proposed correction order

1. Fix B1/B2 holdings accounting and missing-price policy, with self-financing and no-look-ahead regression cases.
2. Normalize Merton calibration and require successful residual checks; verify monetary-unit invariance.
3. Correct GMM covariance for both estimated and fixed weights; reject invalid likelihood trials and zero-observation ML results.
4. Repair vectorized bisection and copula simulation limits, followed by yearly statistics/date handling and funding-data policy.
5. Correct weighted Whittle derivatives and Kalman support checks; then address credit boundary cases and the documented search/validation limitations.

Each fix should have a regression test that fails on the current counterexample, plus a nearby ordinary case. Keep package API work here; upstream NumPy Financial proposals and notebook research examples are separate scopes. The disclosed small-sample `09e` Whittle nonconvergence is not itself one of these new findings.

# Bugs found in the original MATLAB source

While porting QuantToolBox to Python, every numeric routine was tested
against an independent source of truth where one was available: known
analytical solutions, Monte Carlo simulation, algebraic identities that
must hold exactly, or agreement with established libraries (scipy,
statsmodels, scikit-learn). That process surfaced several genuine defects
in the **original MATLAB code** — not porting mistakes, but bugs that
were already present in the source being translated. This document
records each one: what it is, how it was found, what its practical impact
would have been, and how the Python port handles it.

A separate, much longer list of *porting* bugs (mistakes introduced while
translating and then caught by testing) is not reproduced here — see the
"Notes for translators" section of `docs/migration_map.md` for those.
This file is specifically about defects that predate the port.

---

## 1. Whittle estimation: analytical Jacobian is missing a `1/(2π)` factor

**Files:** `ects/whittle_local_level.m` (`local_level_sdf_jacobian`),
`ects/whittle_local_linear_trend.m` (`local_linear_trend_sdf_jacobian`)

**The bug:** `local_level_sdf.m` defines the spectral density as

```
sdf = (2*(1-cos(lambda))*sigma1^2 + sigma2^2) / (2*pi)
```

i.e. the raw quadratic form scaled by `1/(2π)`. But its companion
Jacobian function differentiates the *unscaled* quadratic form only:

```
J1 = 4*(1-cos(lambda))*sigma1
J2 = 2*sigma2
```

The true derivative of `sdf` with respect to `sigma1`/`sigma2` is `J1/(2π)`
and `J2/(2π)` — the Jacobian function silently omits the `1/(2π)` factor
that the function it's supposed to be differentiating actually has. The
same inconsistency is repeated in the local-linear-trend variant.

**How it was found:** the Python port's Whittle MLE, using the analytical
gradient exactly as translated from MATLAB, converged to noticeably
worse-fitting parameter estimates than the same optimization using a
plain numerical (finite-difference) gradient — a strong signal that the
analytical gradient was wrong. Directly comparing the two gradients at
the same point confirmed it: they differed by a factor of almost exactly
`2π` (6.283...) at every point checked, which is exactly what an omitted
`1/(2π)` scaling factor would produce.

**Practical impact:** supplying this incorrectly scaled analytical Jacobian to
`fminunc`/`fmincon` can alter steps, line searches and stopping decisions. Scaling
a gradient preserves its zeros but does not guarantee that an optimizer reaches
the correct solution, or converges at all. The original observation of slower,
less stable fitting is a diagnostic finding, not an eventual-convergence
promise. Scoring updates also receive steps of the wrong magnitude when their
gradient and curvature scaling are inconsistent.

**Fix in the Python port:** `quanttoolbox.econometrics.whittle`'s
`_local_level_sdf_jacobian` and `_local_linear_trend_sdf_jacobian`
include the missing `1/(2*pi)` factor, with the derivation documented
inline. Verified with a regression test
(`test_whittle_local_level_analytical_gradient_matches_numerical`) that
directly asserts the analytical and numerical gradients agree to within
`1e-4`, so this can't silently regress.

---

## 2. `simulate_multi_gbm.m` ignores its own correlation parameter

**File:** `maths/simulate_multi_gbm.m`

**The bug:** the function signature is
`simulate_multi_gbm(x0, mu, sigma, rho, t, nS)`, explicitly taking a
correlation parameter `rho` — but the function body is byte-identical to
`simulate_gbm.m` (the *single-asset*, uncorrelated simulator). `rho` is
accepted as an argument and then never referenced anywhere in the
function body.

**How it was found:** while reading the source ahead of porting, simply
diffing `simulate_multi_gbm.m` against `simulate_gbm.m` showed they were
character-for-character identical apart from the function name — an
unusual thing to happen by coincidence, and a giveaway that this was an
abandoned or unfinished implementation rather than an intentional
simplification.

**Practical impact:** any caller of `simulate_multi_gbm` in the original
codebase expecting correlated multi-asset paths would silently get
**independent** single-asset-style paths instead (broadcast across
whatever the actual multi-dimensional inputs were, ignoring cross-asset
correlation entirely). This is the kind of bug that's easy to miss
downstream, since the output still "looks like" a plausible simulation —
it just has the wrong joint distribution.

**Fix in the Python port:**
`quanttoolbox.maths.simulation.simulate_multi_gbm` is a genuine
N-asset correlated simulator, implemented via Cholesky decomposition of
the correlation matrix (the mathematically standard approach, and what
the original's signature/docstring evidently intended). This is a
deliberate *departure* from faithfully reproducing the original's
behavior, documented explicitly in the module docstring, since faithfully
reproducing a bug that discards the function's one documented purpose
would be pointless. Verified with a test that simulates a 3-asset system
and checks the empirical correlation matrix of the simulated returns
matches the target correlation matrix to within Monte Carlo sampling
error.

---

## 3. Newton's method has no positivity floor, and can diverge

**Files:** `crb/compute_rb_sd_admm_newton.m`,
`rpb/compute_rb_sd_newton.m` (the same Newton core is used, with minor
variations, in both the unconstrained and ADMM-embedded risk-budgeting
solvers)

**The bug:** the risk-budgeting Lagrangian's gradient and Hessian both
contain a `b ./ x` term (and `b ./ (x.*x)` in the Hessian), which is only
mathematically valid for `x > 0` — weights are supposed to stay strictly
positive near the solution. The only safeguard the original code has is
`RB_Newton_Correction`, which — when enabled — does
`x = min(x, RB_Newton_xMax)`, an **upper** cap only. Nothing in the
original prevents a Newton step from driving `x` negative, at which point
`b ./ x` and `b ./ (x.*x)` become numerically unstable (large, sign-flipped,
or in degenerate cases divide-by-zero), and the iteration can diverge
rather than converge.

**How it was found:** while testing the Python port's risk-budgeting
target-matching frontier (which evaluates the box-constrained solver at
extreme risk-aversion values as part of finding the achievable target
range), a call with a high risk-aversion parameter hung for minutes
instead of returning. Tracing it down: Newton's method was diverging to
large negative weight values, and since nothing detected the divergence,
both the inner ADMM loop and the outer bisection search kept running to
their full iteration budgets on a broken, non-converging state — up to
tens of millions of wasted Newton steps in the worst case.

**Practical impact:** in the original MATLAB toolbox, this would manifest
as the risk-budgeting solver silently failing to converge (or converging
to a nonsensical negative-weight "solution") for sufficiently extreme
risk-aversion parameters or unusual covariance structures, rather than
detecting the problem and reporting it. Since the failure mode is
divergence rather than an outright crash, it's the kind of thing that
could produce a bad optimization result without an obvious error message
— particularly risky in a portfolio-construction context.

**Fix in the Python port:** every Newton iteration in
`quanttoolbox.portfolio.risk_budgeting._solve_newton` clips `x` to a
small positive floor (`x = max(x, 1e-8)`) before evaluating the gradient
and Hessian, which is a minimal, standard safeguard for exactly this kind
of update rule. Verified directly: the specific input that previously
hung now completes in about a second and converges to a sensible,
strictly positive solution; a full run of the existing test suite (244
tests at the time) showed zero regressions from adding the floor.

---

## 4. Dead code path: `RB_lagrangian` global is never assigned before use

**Files:** `mixture/mixture_compute_rb_var.m`,
`mixture/mixture_compute_rb_es.m` (the `RB_algorithm != 1` / "algorithm
2" branch in each)

**The bug:** both functions offer two solver algorithms, selected by the
`RB_algorithm` global: algorithm 1 uses `fmincon` to directly minimize
risk-contribution deviations, while algorithm 2 uses `fminunc` on a
log-barrier-penalized objective that references `global RB_lagrangian`
inside its objective/gradient function
(`local_mixture_compute_rb_var2`/`local_mixture_compute_rb_es2`).
Searching the entire codebase, `RB_lagrangian` is declared as a global in
several places but **never assigned a value anywhere** before algorithm 2
would use it. Calling algorithm 2 would use whatever stale or default
value MATLAB gives an unset global (typically empty), which would error
or silently produce nonsense inside the log-barrier term
`lagrangian * sum(b .* log(x))`.

**How it was found:** while reading through the mixture risk-budgeting
code to plan the Python port, tracing every assignment site of
`RB_lagrangian` across the codebase turned up none — a `grep`-style
search for `RB_lagrangian =` (as opposed to `global RB_lagrangian` or
uses of the variable) returns no results anywhere in the source tree.

**Practical impact:** the `RB_algorithm == 1` branch (the default) works
fine and is presumably what the original toolbox's users actually
exercised; the `RB_algorithm != 1` branch appears to be genuinely
unreachable/broken code that was never completed or never tested.

**Fix in the Python port:**
`quanttoolbox.mixtures.gaussian_mixture.mixture_compute_rb_var`/
`mixture_compute_rb_es` implement only the working algorithm (the
`fmincon`-equivalent minimization via `scipy.optimize.minimize` with
SLSQP), matching the original's functional default. The broken algorithm-2
branch is not ported, and this is called out explicitly in the module
docstring so it's clear the omission is intentional rather than an
oversight.

---

## 5. Corner-case false-early-termination in the Dykstra projection loop

**File:** `optim/proximal_linear_constraints.m` (and the equivalent
pattern in `proximal_inequality.m`, `proximal_turnover.m`)

**The bug:** the loop's convergence check is exact floating-point
equality: `if x1 == x4 break end`. Dykstra's alternating-projection
algorithm can, for constraint sets that meet at a sharp corner (e.g. a
budget constraint intersecting a box constraint at a vertex), pass
through a **temporary plateau** — several consecutive iterations where
the iterate doesn't move at all in floating-point terms — before
continuing to converge toward the true intersection point. An exact
equality check can't distinguish "converged" from "stuck on a plateau
that will resume moving a few iterations later," and will exit at the
first plateau it hits.

**How it was found:** while testing the general linear-constrained
risk-budgeting solver (which uses this same Dykstra pattern) against a
symmetric two-asset equality constraint, the solver returned an
infeasible result — the equality constraint was violated. Manually
tracing the iteration sequence by hand showed the true fixed point was
still 15–20 iterations away, but the loop had exited early because the
iterate happened to repeat bit-for-bit for two consecutive steps before
resuming its (very slow, corner-geometry-driven) convergence.

**Practical impact:** for symmetric/corner-case inputs, the original
MATLAB's proximal-projection-based constrained solvers could return an
answer that looks converged (no error raised) but doesn't actually
satisfy the constraints it was supposed to enforce — a silent
correctness bug rather than a crash, which is the more dangerous kind.

**Historical port decision (superseded by the 2026-12-20 correction below):** this was **not fixed** — the same exact
floating-point equality check (via `np.allclose`, which has the same
plateau-blindness) is used in
`quanttoolbox.optim.proximal.proximal_linear_constraints`, to stay
faithful to the original's iteration structure. Instead, the limitation
is documented explicitly in the function's docstring, with a concrete
recommendation (increase `max_iters`, perturb the starting point, or
verify constraint satisfaction directly) for anyone who hits it. This was
a deliberate choice: silently "fixing" convergence-detection logic can
change *which* fixed point a general iterative algorithm reports for
other, non-corner-case inputs too, and doing that safely would need much
more careful analysis than local pattern-matching. Flagging the known
failure mode clearly seemed like the more honest and lower-risk option
than a quick patch. A related, deliberate robustness improvement was
made one level up: `portfolio.risk_budgeting.solve_constrained`'s outer
lambda-bisection now auto-expands its search bracket if the default
window doesn't contain a sign change, since that specific failure mode
(as opposed to this one) was straightforward to detect and fix safely.

---

### Python correction — 2026-12-20

The historical reproduction above is retained. The Python projection routines now
require feasibility, correction-state normal-cone residuals and a conservative
primal-dual gap; a repeated iterate alone is insufficient. Individual inequalities
are projected as exact halfspaces. Upper-only bounds, zero-radius constraints and
failed inner projections are handled explicitly. Risk budgeting propagates failed
projections rather than consuming them as valid portfolios.

The symmetric regression `v=[2,-1,2]`, `sum(x)=1`, `0<=x<=1` now returns
`[0.5,0,0.5]`, not the falsely successful `[1,0,1]`. Independent CLARABEL programs
agree within 2.90e-10 per coordinate across the recorded cases. Forty-one added
regressions and 85 focused tests pass on Python 3.10/3.12. Evidence is retained in
`reports/followup-2026-12-20/projection.md` and its neighboring logs/JSON, relative
to the repository root. Nearly tangential sets can still exhaust iterations;
that is an explicit failure, not a certified projection.

## 6. `test_mvo3.m` silently returns wrong portfolios by skipping `init_global`

**File:** `Examples/rpb/test_mvo3.m`

**The bug:** every other example in this cluster (`test_mvo2.m`, `test_bl3.m`
through `test_bl6.m`, ...) starts with `clear; clc; init_global;` before
calling `compute_mvo_portfolio`'s mu-problem/sigma-problem (target-matching)
branches. `test_mvo3.m` is the one exception: it has `clear; clc;` but never
calls `init_global`. `init_global.m` is what sets the global
`BISECTION_Tol` that `optim/bisection.m`'s convergence loop depends on:

```
while max(abs(a-b)) > BISECTION_Tol
    ...
end
```

With `BISECTION_Tol` undefined, this comparison evaluates against an empty
value, and both MATLAB and Octave treat `while <empty>` as false — so the
loop runs **zero iterations** and `bisection` silently returns the raw
bracket midpoint `(a+b)/2` (0 and 10 are `compute_mvo_portfolio.m`'s
hard-coded bisection bounds, so this is always exactly `5.0`) for *every*
target, regardless of what the target actually is.
`compute_mvo_portfolio` still reports `retcode=1` (success) for this
result, since the QP solve at that bogus gamma succeeds fine — only the
gamma value itself is wrong.

**How it was found:** while translating `test_mvo3.m` and cross-checking it
against Octave, every one of its six sigma-problem calls (two volatility
targets × three weight-bound configurations) returned `gamma=5.0` and a
volatility nowhere near the requested target, even though the identical
`compute_mvo_portfolio` call with the identical targets and bounds, made
from `test_mvo2.m`'s sigma-problem section, converges correctly. Manually
tracing the call showed the underlying objective function
(`compute_mvo_portfolio_volatility`) was being evaluated correctly at every
point tried (a real sign change exists between the bracket endpoints), but
`bisection`'s loop simply never ran. Instrumenting `bisection.m` directly
isolated it to `BISECTION_Tol` being unset in exactly this one call path.

**Practical impact:** running `test_mvo3.m` by itself in a fresh MATLAB or
Octave session reproduces this every time and produces a *complete* table
of wrong numbers — every reported volatility target is silently missed
across all three weight-bound configurations, with no error or warning of
any kind. It happens to "accidentally" work if `test_mvo2.m` (or any other
script that calls `init_global`) was run earlier in the same session,
because MATLAB's `clear` (unlike `clear all` or `clear -global`) does not
clear global variables — so whether this script produces correct output
depends entirely on execution history, not on anything in the script
itself. This is exactly the kind of bug that's easy to miss in practice: a
book/course-notes author testing examples interactively, one after another
in the same session, would very likely never observe it.

**Fix in the Python port:** not applicable to the library itself --
`quanttoolbox.optim.bisection.bisection` always has a well-defined default
tolerance (`BisectionConfig.tol`), so this failure mode can't occur in the
Python port regardless of call order. The example translation,
`docs/examples/rpb/test_mvo3.py`, produces the *correct* target-matching
numbers throughout (i.e. what `test_mvo3.m` would produce if it called
`init_global` like its neighbors do) rather than faithfully reproducing the
wrong ones, with this bug documented directly in its docstring.

---

## 7. `pdfCopulaGumbel3.m` does not match the derivative of its own CDF

**Files:** `copula/cdfCopulaGumbel3.m`, `copula/pdfCopulaGumbel3.m`

**The bug:** `cdfCopulaGumbel3.m` implements a 3-variable nested
(hierarchical) Gumbel copula CDF: `(u1, u2)` coupled at strength `theta2`
first, then combined with `u3` at strength `theta1`. `pdfCopulaGumbel3.m`
is supposed to be its density, i.e. `d³C / du1 du2 du3` — but evaluating
both independently at `theta1=1.5, theta2=3.0, u=(0.3, 0.5, 0.7)` gives
different numbers: the shipped PDF formula evaluates to ≈1.0064, while the
true third mixed partial derivative of the CDF is ≈1.2096.

**How it was found:** two independent methods to compute the true
derivative were used and cross-checked against each other before
concluding the shipped formula was wrong: (1) a 3-D central finite
difference of `cdfCopulaGumbel3.m`'s own formula (`h=1e-4`), which gave
≈1.2096330881394832; (2) exact symbolic differentiation via `sympy`
(`pip install sympy`), which gave ≈1.2096324660456708 — agreeing with the
finite-difference result to 6 significant figures, and disagreeing with
the original formula's ≈1.0063584118923428 by roughly 20%.

**Practical impact:** any use of `pdfCopulaGumbel3.m` in the original
toolbox — likelihood-based estimation of the nested Gumbel copula's
parameters, or density evaluation for this specific 3-variable family —
would silently use a wrong density. Since the two disagree by a
non-trivial relative amount (not a rounding-level discrepancy) and the
CDF itself is verified correct, this looks like a genuine algebra error
in deriving the PDF from the CDF, not a translation or transcription slip.

**Fix in the Python port:** `quanttoolbox.copula.families.nested_gumbel_cdf`
ports the (verified-correct) CDF; no corresponding PDF function is
provided. Independently re-deriving a replacement PDF by hand would risk
introducing a *different* subtle error in a rarely-used trivariate
extension, so the safer choice was to ship the CDF only and document the
finding, rather than either propagate the original's wrong formula or gamble
on an unverified from-scratch derivation.

---

## Summary table

| # | Location | Nature | Fixed in port? |
|---|---|---|---|
| 1 | `whittle_local_level.m` / `whittle_local_linear_trend.m` Jacobians | Missing `1/(2π)` scaling factor | ✅ Yes |
| 2 | `simulate_multi_gbm.m` | Unused parameter / incomplete implementation | ✅ Yes (reimplemented properly) |
| 3 | `compute_rb_sd_admm_newton.m` / Newton core | No positivity floor, can diverge | ✅ Yes |
| 4 | `mixture_compute_rb_{var,es}.m` algorithm-2 branch | Dead code (unset global) | ✅ Yes (branch not ported, documented) |
| 5 | `proximal_linear_constraints.m` | Exact-equality convergence check can false-exit on a plateau | ✅ Python fixed 2026-12-20; historical reproduction retained |
| 6 | `Examples/rpb/test_mvo3.m` | Missing `init_global` call leaves `BISECTION_Tol` unset, silently breaking all bisection-based target-matching | N/A (example script, not library code) — translation produces the correct numbers, bug documented |
| 7 | `pdfCopulaGumbel3.m` | Shipped PDF formula doesn't match `d³C/du1du2du3` of its own CDF (verified via finite difference + `sympy`) | ⚠️ Not fixed — PDF not ported at all, documented |

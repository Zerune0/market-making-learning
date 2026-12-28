# P3-C1: Online fill estimator from fills and nonfills

Issue: [P3-C1 / #22](https://github.com/Zerune0/market-making-learning/issues/22).
Inputs: [P1-C3](https://github.com/Zerune0/market-making-learning/issues/61) reviewed fit specification ([model_planner.md](../design/model_planner.md) §1, §8–§9), [P2-B1](https://github.com/Zerune0/market-making-learning/issues/13) runner logs, [P3-A1](https://github.com/Zerune0/market-making-learning/issues/7) fixed opponents.
Code: `src/qd2/models/fill.py`. Demonstration: `python scripts/demo_fill_estimator.py` (about 3 s). Evidence: [fill_estimator_demo.json](../../results/validation/fill_estimator_demo.json). Tests: `tests/test_fill_estimator.py`.

## 1. What the estimator sees

`FillEstimator(public_config, dealer_id)` reads only:
- `public_config` (offsets), and it rejects a full config envelope
- the shared A2 `feedback` packet of each period, either from a `StepResult` or a runner log row: `action_masks`, `realized_quotes`, `opportunity_occurred`, `order_side` and `outcome`

It does not import the simulator, seeds or any benchmark module, and it never reads `simulator_private` or audit data. `tests/test_fill_estimator.py` checks both.

## 2. Model and likelihood

The family is the approved masked multinomial logit (P1-C1/C3). On a customer's side, each enabled dealer has weight $e^{\alpha-\beta\cdot\text{offset}}$, the outside option has weight 1, and a disabled side has weight exactly 0.

How each period enters:

| Period | Arrival counter ($\hat p$) | Side counter ($\hat\rho$) | Choice likelihood ($\alpha, \beta$) |
| --- | --- | --- | --- |
| No customer arrives | ✓ (as a non-arrival) | — | — |
| Customer arrives, chooses the outside option (**no trade**) | ✓ | ✓ | ✓ outcome = outside |
| Customer arrives, a dealer fills | ✓ | ✓ | ✓ outcome = that dealer |
| Customer arrives, both dealers disabled on that side | ✓ | ✓ | — (outcome forced, no information) |

**No arrival is not the same as no trade.** A no-arrival period carries no information about how customers choose between quotes. A no-trade arrival is a nonfill and is fully part of the choice likelihood. Training only on fills would bias $\hat\alpha$ upward.

$\hat p=(n_\text{arr}+1)/(n_\text{periods}+2)$ and $\hat\rho=(n_\text{buy}+1)/(n_\text{arr}+2)$ (Beta(1,1); $\hat\rho$ is estimated by default since P1-C3).

## 3. Fit, status and fallback

Settings follow `configs/model_planner_draft.json`:

| Setting | Value |
| --- | --- |
| Prior / starting point | α 0, β log 2 / (max − min offset) = 0.346574 |
| Penalty | Gaussian toward the prior, λ = 0.01 |
| Refit interval | Every K_fit = 25 periods, and at each episode end |
| Solver | Damped Newton with backtracking, ≤ 50 iterations |
| Acceptance | ≥ 20 choice observations, ≥ 2 distinct active offsets, converged, finite, β ∈ [0.05, 10], \|α\| ≤ 5 |

Each refit returns a status record with:
- `status`: `accepted` or `fallback`
- `reason`: one of `accepted`, `too_few_observations`, `one_active_offset`, `solver_error`, `not_converged`, `non_finite`, `out_of_bounds`
- `fallback_rung`: 0 for an accepted fit, 2 for the last accepted fit, 3 for the prior
- the fitted and used θ, an approximate standard error (from the curvature), iterations, gradient and observation counts

Records are kept in `history`. Predictions always use `theta_used`, so they are never NaN, and the estimator never falls back to simulator truth.

**Numerical failures.** Any arithmetic or linear-algebra error raised inside the solver (for example `LinAlgError` from a singular Newton system) is caught. The refit records `reason = solver_error` with the error text and falls back to rung 2 or 3. Overflow during evaluation is not raised as a warning; it produces non-finite values, which are rejected as `non_finite`.

**Strict-JSON records.** Every record and checkpoint is valid strict JSON. A non-finite number from a failed fit (fitted θ, standard error, gradient) is stored as `null`, and `fitted_theta_finite` says whether the fitted θ was finite. `snapshot()` checks this itself (`json.dumps(..., allow_nan=False)`).

**Checkpoint validation.** `snapshot()` writes a versioned state (`schema = p3-c1-fill-estimator-v1`) with the estimator's settings, counts, choice cells, θ, last accepted θ, status and history. `restore()` checks all of it **before changing anything**:
- the schema
- strict JSON
- every setting: dealer id, offsets, λ, N_min, β bounds, |α| bound, K_fit, side-share mode and prior
- counts: non-negative integers, buys ≤ arrivals ≤ periods, forced arrivals ≤ arrivals, decisions = periods
- cells: offsets on the grid, a valid winner position, positive counts, no duplicates, and a total equal to arrivals − forced arrivals
- θ and last accepted θ: two finite numbers each, with θ either the prior or inside the bounds and the last accepted θ inside the bounds
- each refit’s decision, cumulative observations, active offsets, solver diagnostics, probabilities, reason and fallback choice
- the latest status against the last record, or the initial prior status before any refit
- the current and last accepted parameters against the sequence of fit decisions

An incompatible checkpoint raises `ValueError` and leaves the current estimator exactly as it was.

**Diagnostics.** `diagnostics()` reports the current choice count (`n_fit_obs`, also available as `choice_observations`) and the sorted `distinct_active_offsets`. The most recent fit determines `fit_reason` (also available as `reason`), `fallback_active` and `fallback_rung`. Before any refit the reason is `no_fit_yet`.

The `fallback_rung_counts` object counts refit calls by outcome. Key `"0"` counts accepted fits, `"2"` counts uses of the previous accepted fit and `"3"` counts uses of the prior. Initialization and prediction do not increment the counts. Restore reconstructs them from the validated history so existing v1 checkpoints need no migration.

**Outputs:**
- `predict_choice(side, own, rival)` gives P(own fills, rival fills, no trade | arrival)
- `predict_period(...)` gives the full 7-outcome distribution including no arrival, which sums to 1
- `choice_log_loss(cells)` gives held-out evaluation
- `diagnostics()`, plus `snapshot()`/`restore()` (validated, strict JSON) for P2-B2 checkpointing

## 4. Evidence

### A. Informative controlled dataset

Synthetic packets come from a law chosen here (α = 0.3, β = 0.8, arrival 0.8, buy share 0.5), **not** the simulator's. Quotes and inventories are random, so offsets and masks vary. There are 3,000 training periods (2,295 choice observations) and 3,000 independent held-out periods.

| | α | β |
| --- | --- | --- |
| Synthetic truth | 0.3 | 0.8 |
| Fitted ± approx. SE | 0.298 ± 0.106 | 0.832 ± 0.056 |

| Held-out choice log loss (lower is better) | |
| --- | --- |
| Fitted | **0.7723** |
| Prior | 0.8081 |
| Outcome frequencies, ignoring quotes | 0.8278 |
| Synthetic truth (best possible) | 0.7711 |

The fit beats both baselines and comes within 0.0012 of the truth. Its largest choice-probability error over all quote pairs is 0.015. $\hat p$ = 0.797 and $\hat\rho$ = 0.499.

### B. Little variation: uncertainty and non-identification

- **Every quote at offset 2** (2,319 choice observations): refit reason `one_active_offset`, so the prior is kept. With one offset the data identify only one combination of α and β, not the slope. The estimator reports this instead of inventing a slope.
- **Only 4% of quotes varied** (476 observations): accepted, but β = 0.20 ± 0.63, an SE eleven times that of dataset A. The fit is legal, yet the slope is essentially unknown, so its standard error must be reported alongside it. Don't expect exact slope recovery here.

### C. Runner logs against A's fixed opponents

This uses B's runner on A's simulator (base config, 40 episodes × 50 periods). The estimator plays `dealer_0` and reads each log row's `feedback`. The true law (α 0, β 1) is read **only by the demo script, to score predictions**.

The grid maximum covers every legal single offset and pair of active offsets. The observed maximum covers only active quotes that entered the likelihood in that run. Both columns report the largest absolute probability error over dealer fills and the outside option, using the final parameters.

| Learner vs opponent (P3-A1) | Distinct offsets | Status | θ used (α, β) | Grid max | Observed max |
| --- | --- | --- | --- | --- | --- |
| random legal vs fixed narrow | 1, 2, 3 | accepted | (0.120, 1.111) | 0.017 | 0.010 |
| random legal vs fixed wide | 1, 2, 3 | accepted | (−0.063, 1.033) | 0.023 | 0.021 |
| random legal vs random legal | 1, 2, 3 | accepted | (−0.045, 0.950) | 0.009 | 0.009 |
| fixed mid (id 4) vs fixed narrow | 1, 2 | accepted | (−0.189, 0.886) | 0.018 | 0.014 |
| fixed mid vs fixed mid | 2 | fallback (`one_active_offset`) | prior (0, 0.347) | 0.324 | 0.287 |

All runs had 80 refits, $\hat p$ ≈ 0.78–0.80 and $\hat\rho$ ≈ 0.49–0.51 (true 0.8 and 0.5). In fixed mid vs fixed narrow both policies are fixed. Their active offsets differ across dealers (2 and 1). When both compete, the log ratio of their fill probabilities is $-\beta(2-1)$, so the slope can be identified even though neither policy varies its preferred quote over time.

### D. Failure cases

| Case | Fitted θ | Reason | θ used | Rung |
| --- | --- | --- | --- | --- |
| 9 observations | — (solver not run) | `too_few_observations` | prior | 3 |
| 39 observations, all at offset 2 | — | `one_active_offset` | prior | 3 |
| Wider quotes fill more | (−4.69, −2.10) | `out_of_bounds` | prior | 3 |
| Same, after an earlier accepted fit | (−4.69, −2.10) | `out_of_bounds` | last accepted (1.05, 0.72) | 2 |

`non_finite`, `not_converged` and `solver_error` are triggered by substituting a solver result or a failing linear solve. All fall back, with finite probabilities.

### E. Robustness checks (P3-C1 review)

From `E_robustness` in the evidence file:

| Check | Result |
| --- | --- |
| `np.linalg.solve` raises `LinAlgError` after an accepted fit | `solver_error`, rung 2 (keeps the previous accepted θ); checkpoint is strict JSON |
| Fit returns θ = (NaN, ∞), NaN gradient, ∞ standard error | `non_finite`, rung 2; recorded as `null`; snapshot → strict JSON → restore gives an identical estimator |
| Restore a `dealer_0` checkpoint into `dealer_1` | Rejected (`dealer_id`); target unchanged |
| Restore into an estimator with a different K_fit or prior | Rejected; target unchanged |

Tests also reject a wrong schema, a non-strict-JSON checkpoint, θ of the wrong length or out of bounds, inconsistent or negative counts, and cells off the grid or with an invalid winner. Each time they confirm that the original estimator's snapshot is unchanged.

## 5. Known limitation (for P3-C2)

In fixed mid vs fixed mid, all 80 refits use the prior (rung 3). At the observed pair (2, 2), the prior assigns 0.25 / 0.25 / 0.50 to the two dealers and the outside option. The true probabilities are 0.106507 / 0.106507 / 0.786986. The largest observed error is **0.286986** on the outside option. The full-grid maximum of **0.323657** occurs at (3, 3), which this matchup never quotes.

With a single offset, the data still identify $\alpha - 2\beta$. Fitting α with β fixed at the prior would match the observed fill rate without claiming a slope. That changes the reviewed fallback ladder (P1-C3 §9), so it is proposed for P3-C2 review rather than implemented here.

## 6. For A

The estimator is runnable now. A can drop it into `scripts/check_agent_integration.py` runs by feeding `row["feedback"]` to `FillEstimator.observe(...)`, as part C does. It needs no simulator changes and holds no diagnostic objects.

## 7. Changes after review (PR #106)

| Review item | Change |
| --- | --- |
| Solver exceptions skipped the fallback | Caught in `refit()`: `solver_error`, rung 2 or 3 |
| NaN in diagnostic history broke strict JSON | Non-finite values stored as `null`; `snapshot()` enforces strict JSON |
| `restore()` could overwrite identity and settings | Full validation before any change; incompatible checkpoints rejected |
| Missing regression tests | 20 new tests: solver exception (both rungs), non-finite fit, strict-JSON round trip after failed fits, 15 incompatible checkpoints (5 changed settings including another dealer, 10 tampered fields), a non-strict-JSON checkpoint, and the saved robustness evidence. Every rejection test confirms the original state is preserved |

The second review added checks for incomplete and inconsistent fit records, including failed restores into an estimator with existing observations. Continuation tests cover all three rungs and verify identical counts after a strict JSON round trip. Section 4C now reports both error measures and the evidence includes per-rung counts. Existing fitted values and grid scores are unchanged.

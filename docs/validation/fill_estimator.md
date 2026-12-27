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
- `reason`: one of `accepted`, `too_few_observations`, `one_active_offset`, `not_converged`, `non_finite`, `out_of_bounds`
- `fallback_rung`: 0 for an accepted fit, 2 for the last accepted fit, 3 for the prior
- the fitted and used θ, an approximate standard error (from the curvature), iterations, gradient and observation counts

Records are kept in `history`. Predictions always use `theta_used`, so they are never NaN, and the estimator never falls back to simulator truth.

**Outputs:**
- `predict_choice(side, own, rival)` gives P(own fills, rival fills, no trade | arrival)
- `predict_period(...)` gives the full 7-outcome distribution including no arrival, which sums to 1
- `choice_log_loss(cells)` gives held-out evaluation
- `diagnostics()`, plus `snapshot()`/`restore()` for P2-B2 checkpointing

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

| Learner vs opponent (P3-A1) | Distinct offsets | Status | θ used (α, β) | Max choice error vs true law |
| --- | --- | --- | --- | --- |
| random legal vs fixed narrow | 1, 2, 3 | accepted | (0.120, 1.111) | 0.017 |
| random legal vs fixed wide | 1, 2, 3 | accepted | (−0.063, 1.033) | 0.023 |
| random legal vs random legal | 1, 2, 3 | accepted | (−0.045, 0.950) | 0.009 |
| fixed mid (id 4) vs fixed narrow | 1, 2 | accepted | (−0.189, 0.886) | 0.018 |
| fixed mid vs fixed mid | 2 | fallback (`one_active_offset`) | prior (0, 0.347) | 0.324 |

All runs had 80 refits, $\hat p$ ≈ 0.78–0.80 and $\hat\rho$ ≈ 0.49–0.51 (true 0.8 and 0.5). Variation in the **rival's** offsets alone identifies the slope (fixed mid vs fixed narrow), because the likelihood uses both dealers' quotes.

### D. Failure cases

| Case | Fitted θ | Reason | θ used | Rung |
| --- | --- | --- | --- | --- |
| 9 observations | — (solver not run) | `too_few_observations` | prior | 3 |
| 39 observations, all at offset 2 | — | `one_active_offset` | prior | 3 |
| Wider quotes fill more | (−4.69, −2.10) | `out_of_bounds` | prior | 3 |
| Same, after an earlier accepted fit | (−4.69, −2.10) | `out_of_bounds` | last accepted (1.05, 0.72) | 2 |

`non_finite` and `not_converged` are triggered in tests by substituting a solver result. Both fall back, with finite probabilities.

## 5. Known limitation (for P3-C2)

At rung 3 the estimator keeps the whole prior. In C's fixed mid vs fixed mid run this gives a choice error of 0.32 even at the quotes actually used: the prior predicts 0.25 / 0.25 / 0.50 at offsets (2, 2), against a true 0.11 / 0.11 / 0.78. With a single offset, the data still identify $\alpha - 2\beta$. Fitting α with β fixed at the prior would match the observed fill rate without claiming a slope. That changes the reviewed fallback ladder (P1-C3 §9), so it is proposed for P3-C2 review rather than implemented here.

## 6. For A

The estimator is runnable now. A can drop it into `scripts/check_agent_integration.py` runs by feeding `row["feedback"]` to `FillEstimator.observe(...)`, as part C does. It needs no simulator changes and holds no diagnostic objects.

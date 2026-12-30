# P3-C3: End-to-end estimated-model inventory runs, fallbacks and oracle gaps

Issue: [P3-C3 / #65](https://github.com/Zerune0/market-making-learning/issues/65).
Inputs: the P3-C1 fill estimator (with the solver fix in §3) and the P3-C2 learner ([PR #108](https://github.com/Zerune0/market-making-learning/pull/108), merged), A's P3-A1 fixed opponents and scenarios, A's P3-A2 findings ([PR #109](https://github.com/Zerune0/market-making-learning/pull/109)), and the P2-C3 known-model oracle.

```
python scripts/run_model_inventory.py               # all evidence, about 90 s
python scripts/run_model_inventory.py --no-costs    # without the timing run
python scripts/run_model_inventory.py --only-costs  # timing only (machine-dependent)
```

Evidence (all in `results/validation/`):

| File | What it holds |
| --- | --- |
| [model_inventory_gap.csv](../../results/validation/model_inventory_gap.csv) | 54 rows (2 horizons × 3 opponents × 3 seeds × 3 training lengths): oracle value, value of planning with estimated fills, the learner's true and believed values, every gap separately, parameter and prediction errors, frozen and training returns |
| [model_fit_log.csv](../../results/validation/model_fit_log.csv) | All 14,318 refits from the main runs and the fallback cases: reason, rung, parameters used, data counts, whether the plan was rebuilt |
| [model_inventory_fallbacks.csv](../../results/validation/model_inventory_fallbacks.csv) | The 10 fallback cases (expected and observed behavior, invocation counts), then the final counts of all 18 main runs |
| [model_inventory_summary.json](../../results/validation/model_inventory_summary.json) | Settings, checks and the means over seeds quoted below |
| [model_component_costs.json](../../results/validation/model_component_costs.json) | Fitting, planning and lookup times for B (machine-dependent; not in the reproducibility test) |

Tests: `tests/test_model_inventory.py` regenerates all fallback cases and one main run per horizon and compares them with the saved files: counts, reasons, rungs and flags must match exactly, and six-decimal numbers are compared with an absolute tolerance of 2e-6 to allow for small cross-platform floating-point differences (a value that rounds the other way differs by 1e-6). It also checks the claims below.

**Command for A** (unchanged from P3-C2):
```
python scripts/check_agent_integration.py --agent qd2.agents.model_based:ModelBasedAgent --agent-kwargs '{"start": 0.1, "end": 0.01, "decay_decisions": 1000}'
```
Result: 42 passed, 0 failed. A's five P3-A2 findings are fixed in `1fa9705` (merged with #108). A's audit PR #109 is still open. On a local branch that combines it with that fix, `--case F1`…`F5` no longer reproduce (P3-C2 doc §8).

## 1. Setup

- **Runner and environment.** Every run goes through B's `run_episodes` on A's `MarketEnvironment`, with the learner in seat 0 against A's P3-A1 opponents:
  - fixed narrow (always id 0, quoting 1/1);
  - fixed wide (always id 8, quoting 3/3);
  - random legal (uniform over the nine ids).
- **Learner.** `ModelBasedAgent` with the draft settings loaded from `configs/model_planner_draft.json`: κ 0.5, ζ 0.99, K_fit 25, λ_reg 0.01, N_min 20, β bounds [0.05, 10] and |α| ≤ 5. ε falls from 0.30 to 0.05 over 80% of each run's decisions. It receives only `public_config` and A2 step results: a test confirms that a trained learner's full checkpoint holds no simulator setting, and A's audit passes.
- **Horizons.**
  - **H = 50:** the approved base config, with 5, 20 and 80 training episodes.
  - **H = 3:** the same base law with only the horizon changed, built the way A's P3-A1 scenario configs are, with 80, 320 and 1,280 episodes. That makes about 250, 1,000 and 4,000 decisions at both horizons. The A3 debug config could not be used directly: it is a fixed three-step replay that refuses any action other than its scripted ones, and B's runner admits only approved stochastic configs.
- **Seeds:** 2026122901–03. Each run is scored after each training length.
- **Scoring.** The true law is used only after training, to score the learner. The oracle is P2-C3's `Oracle` for the same config and opponent, and our planner run with the true law reproduces its values within 1e-12 for all 6 (horizon, opponent) pairs.

## 2. Gaps, separately (flat start (0, 0), means over 3 seeds)

For a learner whose active plan uses estimated fills $\hat F$ and an estimated opponent $\hat\pi$:

| Quantity | Definition |
| --- | --- |
| $V^*$ | Oracle value: true fills, true opponent |
| $V^{F}$ | True value of the plan built from $\hat F$ **and the true opponent** |
| $V^{\hat\pi}$ | True value of the learner's own plan ($\hat F$, $\hat\pi$) |
| $\hat V$ | The value the learner believes |
| **Fill-estimation loss** | $V^* - V^{F}$ (≥ 0) |
| **Opponent-model loss** | $V^{F} - V^{\hat\pi}$ (either sign) |
| **Planning loss** | $V^* - V^{\hat\pi}$ = fill loss + opponent loss |
| **Prediction gap** | $\hat V - V^{\hat\pi}$ |
| **Online gap** | $V^{\hat\pi}$ minus the mean discounted return of the training episodes since the previous checkpoint (exploration and a plan that changed during the block) |

The frozen learner was also played for 100 (H = 50) or 400 (H = 3) evaluation episodes at each checkpoint. Its mean return agrees with the computed $V^{\hat\pi}$ in all 54 cases (largest |z| = 1.87), which checks the scoring against the simulator.

| H | Opponent | Episodes | $V^*$ | $V^{\hat\pi}$ | Fill loss | Opponent loss | Prediction gap | Max loss, any state |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | fixed narrow | 80 | 0.3291 | 0.3024 | 0.0267 | 0.0000 | +0.0162 | 0.0566 |
| 3 | fixed narrow | 320 | 0.3291 | 0.3029 | 0.0262 | 0.0000 | −0.0091 | 0.0484 |
| 3 | fixed narrow | 1280 | 0.3291 | 0.3178 | 0.0114 | 0.0000 | −0.0049 | 0.0434 |
| 3 | fixed wide | 80 | 0.4183 | 0.4157 | 0.0026 | 0.0000 | +0.0079 | 0.0989 |
| 3 | fixed wide | 1280 | 0.4183 | 0.4183 | 0.0000 | 0.0000 | −0.0165 | 0.0000 |
| 3 | random legal | 80 | 0.3790 | 0.3711 | 0.0078 | 0.0000 | +0.0179 | 0.0660 |
| 3 | random legal | 1280 | 0.3790 | 0.3790 | 0.0000 | 0.0000 | +0.0126 | 0.0000 |
| 50 | fixed narrow | 5 | 1.6590 | 1.6590 | 0.0000 | 0.0000 | +0.0521 | 0.0013 |
| 50 | fixed narrow | 80 | 1.6590 | 1.6590 | 0.0000 | 0.0000 | +0.0001 | 0.0013 |
| 50 | fixed wide | 5 | 2.1149 | 2.1108 | 0.0027 | 0.0014 | +0.3553 | 0.2468 |
| 50 | fixed wide | 80 | 2.1149 | 2.1149 | 0.0000 | 0.0000 | +0.0103 | 0.0001 |
| 50 | random legal | 5 | 1.9079 | 1.8484 | 0.0595 | −0.0000 | −0.1100 | 0.1893 |
| 50 | random legal | 80 | 1.9079 | 1.9079 | 0.0000 | −0.0000 | +0.0138 | 0.0006 |

"Max loss, any state" is the worst seed's largest $V^* - V^{\hat\pi}$ over every state and time step, not only the start. The 320 and 20-episode rows, and the per-seed rows, are in the CSV and the summary.

**Findings**

1. **Most of the loss comes from fill estimation, not from the opponent model.** Against these fixed opponents the opponent model is right after a few episodes: at most 0.0014 of loss in the seed means and 0.0041 for any single seed.
2. **The value estimate and the decision quality differ.** At H = 50 against the wide rival after 5 episodes, the learner overstates its value by 0.36 while losing only 0.004 by acting on its plan. Prediction error and decision error must be reported separately.
3. **An accepted fit is not a learned law.** Against the always-tightest rival at H = 3, every refit with enough data was accepted (4,124 of 4,146; the other 22 had too few observations), yet a mean loss of 0.011–0.027 remains, and for one seed it is still 0.034 after 1,280 episodes. The fill model's logit at offset d is α − βd. The learner's logit error is at most 0.22 at offset 1, but reaches −6.5 at offset 3. α and β were each off by about 3.5 (seed 2026122902 after 80 episodes) while their combination at offset 1 was nearly right. The data pin down how often a quote at offset 1 fills, but not wider quotes. Against a rival at offset 1, a wide quote rarely fills, so the learner underestimates wide fills, quotes wide less, and collects little data to correct this. Exploration and a fill model fitted from mostly one offset limit the learning here, not the planner. The CSV reports the logit error at each offset so this stays visible.
4. **The online gap is noise at these sample sizes for H = 50.** The standard error of a block's mean training return is 0.2–1.4, about the size of the gap itself. The exception is random legal after 5 episodes, where seed 2026122901's gap of 1.44 has a standard error of 0.08: exploration and early plans cost real return there. At H = 3 the online gap's seed means are between 0.002 and 0.052, and single seeds between −0.11 and 0.16.

## 3. Fallbacks and invocation counts

Every refit is logged with its reason and rung. Across all 14,318 refits, **0 break the reviewed ladder**:
- an accepted fit gives rung 0 with the new estimate;
- otherwise rung 2 with the last accepted fit of the same run, if there is one;
- otherwise rung 3 with the grid prior (0, 0.346574).

The check compares the parameters actually used, and a test confirms it catches a wrong rung.

| Case | How it was produced | Refits | Reasons | Rungs (0 / 2 / 3) | Observed |
| --- | --- | ---: | --- | --- | --- |
| low_data | K_fit 5, so early refits have < 20 choice observations | 100 | 94 accepted, 6 too_few_observations | 94 / 0 / 6 | First refit uses the prior |
| one_offset | Learner's quote forced to id 4 (its real update, fit and plan run), rival fixed at id 4 | 20 | 20 one_active_offset | 0 / 0 / 20 | Plan keeps the prior; p̂ 0.793 and ρ̂ 0.514 are still estimated |
| out_of_bounds | β bounds [0.05, 0.5]; data imply β ≈ 1 | 20 | 1 accepted, 19 out_of_bounds | 1 / 19 / 0 | One early noisy fit was accepted, so later rejections correctly use rung 2 (that fit), not the prior |
| solver_error | 10 normal episodes, then the solver raises | 40 | 19 accepted, 20 solver_error, 1 too_few | 19 / 20 / 1 | Plan keeps the last accepted (−0.195, 0.900); all actions legal |
| not_converged | 10 normal episodes, then the solver reports non-convergence | 40 | 20 accepted, 20 not_converged | 20 / 20 / 0 | Plan keeps (0.178, 1.181) |
| non_finite | 10 normal episodes, then the solver returns NaN | 40 | 20 accepted, 20 non_finite | 20 / 20 / 0 | Plan keeps (0.745, 1.379) |
| both_at_upper_limit | A's start state (+2, +2), random rival | 40 | 39 accepted, 1 too_few | 39 / 0 / 1 | 406 decisions at the learner's bound; alias ids have identical values (gap 0.0); 0 rival counts on disabled alias ids |
| both_at_lower_limit | A's start state (−2, −2) | 40 | 39 accepted, 1 too_few | 39 / 0 / 1 | 296 decisions at the bound; same checks |
| opposite_limits | A's start state (+2, −2) | 40 | 39 accepted, 1 too_few | 39 / 0 / 1 | 259 decisions at the bound; same checks |
| last_step | A's start state (+1, −1) with H = 1: every decision is terminal | 60 | 37 accepted, 23 too_few | 37 / 0 / 23 | A refit at every episode end; opponent mass 44.831492 equals Σ ζ^k exactly, so the decay is applied once per episode; 61 plans |

The solver faults are injected by replacing `fit_mnl` for the second half of the run. The estimator, agent and runner code are unchanged. All 10 cases pass.

**The main runs also needed fallbacks**, with no fault injected. Their 13,878 refits were 13,760 accepted, 73 too_few_observations and 45 out_of_bounds (rungs 13,760 / 19 / 99). The out-of-bounds rejections were:
- 30 at H = 3 against the wide rival;
- 14 at H = 3 against the random rival;
- 1 at H = 50 against the wide rival.

These are real sparse-data fits, so the ladder is exercised in normal use, not only in tests.

### Solver fix found by these runs

The first version of these runs also showed 27 `not_converged` rejections. When the same script ran on Windows, 21 such rejections appeared, at partly different refits, and the fit log, fallback table and summary differed between the two machines. The cause was the P3-C1 Newton solver in `qd2.models.fill._newton`, not the data:
- the solver stopped once a step improved the log-likelihood by less than 1e-13;
- with a few thousand observations the log-likelihood is about −1,000, where rounding error alone is about 2e-13;
- so the solver stopped with gradients of 1.1e-5 to 4.1e-5, just above the 1e-5 acceptance limit, although its next Newton step would have moved θ by less than 8e-8.

Whether such a fit was accepted therefore depended on the machine.

The fix keeps every tolerance (50 iterations, gradient 1e-8, acceptance 1e-5, smallest step 1e-8). It changes two things:
- the line search accepts a step that loses no more than the log-likelihood's own rounding error;
- the solver stops when a Newton step no longer changes θ, instead of using the absolute gain rule.

Results with the fix:
- In the H = 3 runs for the first seed, all 4,123 fits now end with |gradient| < 1e-8, in 6–10 iterations.
- The ordinary runs have 0 non-converged fits.
- `model_inventory_gap.csv` is byte-for-byte unchanged.
- The saved P3-C1 (`fill_estimator_demo.json`) and P3-C2 evidence regenerate unchanged.
- A regression test (`test_newton_converges_where_the_old_gain_rule_stalled`) uses the real refit that the old rule rejected, saved as `fixtures/fill_fit_stall_case.json`. It fails on the old solver and passes on the new one.

The reproduction tests compare counts, reasons and rungs exactly. Six-decimal numbers are compared with an absolute tolerance of 2e-6, to allow for small cross-platform floating-point differences.

## 4. Component costs for B

Measured on the base config (H = 50), with the fixed-narrow rival and 80 training episodes, on the Linux machine that produced these files (Python 3.13, NumPy 2.5). Times are machine-dependent; rerun `--only-costs` on another host.

| Component | Median | p95 | Calls |
| --- | ---: | ---: | ---: |
| Refit R (screening plus Newton fit) | 0.465 ms | 0.536 ms | 2 per episode (step 25 and the episode end) |
| Replan P (opponent tensor plus 50-step recursion, rebuilds only) | 2.269 ms | 2.329 ms | 2 per episode |
| Action lookup (training, includes the ε draw) | 0.009 ms | 0.013 ms | 50 per episode |
| Other update work U (counts, checks, update record), per step | 0.041 ms (mean) | | 50 per episode |

- **Training:** a model learner against a fixed rival costs 19.0–19.2 ms per episode, against 10.5–10.8 ms for two fixed agents. That's **8.5 ms of extra time per training episode**, consistent with 2R + 2P + 50 × (lookup + U) ≈ 8.0 ms plus the runner's handling of the update record.
- **Frozen evaluation** adds **0.76 ms per episode** (8.7 µs per lookup, inside the budget's 10 µs allowance).
- **For B's formula in `docs/experiments/compute_budget.md`:**
  - R = 0.465 ms and P = 2.269 ms replace the reference values 0.225 ms and 1.421 ms;
  - U is about 0.050 ms per model-dealer step (lookup plus other update work);
  - 2 refits and 2 plans per episode match the cadence the budget already assumes.

## 5. Limits

- Opponents are fixed. A learning rival breaks the opponent model's stationarity assumption, and that belongs to the P4 pairings.
- Three seeds per cell. The per-seed rows show the spread, and the H = 50 online gaps are within sampling noise.
- Settings are the draft values (`approved_for_integration: false`), loaded with `allow_draft=True`, and are not tuned. Finding 3 suggests the ε schedule or the fill model's data coverage, not the planner, is what to revisit for narrow rivals.
- The H = 3 runs use the base law with a shorter horizon, not the replay debug config (§1).

# Shared experiment log · p1-b3-v1

This is B's proposed interchange format for A's accounting checks and C's analysis. See the [metric definitions and comparison rules](../experiments/protocol.md).

## Check the saved example

```sh
python -m pytest -q tests/test_experiment_protocol.py -k example
```

The example uses [A3’s three forced events](../../configs/debug.json) with action IDs 0 and 8. The test verifies the saved rows against the [hand-calculated expectations](../../fixtures/accounting_cases.json) and recomputes the episode totals. The sample came from local fixture code for [P2-B1](https://github.com/Zerune0/market-making-learning/issues/13). Its source digest identifies that producer. Checking the sample does not require the runner or a trained policy.

The complete fixed example is available as [raw JSONL](../../results/examples/b3/raw.jsonl), [summary JSONL](../../results/examples/b3/summary.jsonl) and [metadata](../../results/examples/b3/metadata.json). Each JSONL line is one UTF-8 object. Use JSON null for undefined values. The table below projects fields from the example for a manual check.

| Step | Customer | Winner | Fill price | Dealer 0 q′ | Dealer 1 q′ | Reward 0 | Reward 1 | Market quoted | Executed |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | sell | dealer_0 | 99 | 1 | 0 | 0.85 | 0 | 2 | 2 |
| 1 | buy | dealer_1 | 103 | 1 | −1 | −0.10 | 2.85 | 2 | 6 |
| 2 | no arrival | null | null | 1 | −1 | −0.30 | −0.30 | 2 | null |

| Episode 0 | Profit | Reward sum | Discounted return | Fills | Mean q² | Boundary share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dealer_0 | 0.75 | 0.45 | 0.48425 | 1 | 1 | 0 |
| dealer_1 | 2.75 | 2.55 | 2.43675 | 1 | 2/3 | 0 |

The last two rewards each contain a 0.10 penalty and a 0.20 liquidation cost. Terminal inventories then become zero. Market volume is 2. The no-trade rate is 1/3 and the outside rate is 0/2. Mean executable quoted spread is 2 across three periods. Mean executed spread is 4 across two fills.

## Row keys and joins

Use `(run_id, mode, episode)` to join raw and summary data within one attempt. Add `step` for raw uniqueness. Both indices start at zero. A retry belongs in its own attempt directory. Use only the accepted attempt. Both dealer records describe the same market event. Count market volume and arrivals only once.

| Location | Fields and interpretation |
| --- | --- |
| `raw.jsonl`, top level | Join keys, is_fixture, step, terminal, termination_reason, next_reference_price, feedback, market and dealers. A completed horizon ends with exactly one terminal record. No terminal row is synthesized on interruption. |
| `feedback` | A2 post-action packet with step_t, shared_state before execution, joint_action, action_masks, realized_quotes, opportunity_occurred, order_side, outcome, execution_price and quantity. Null outcome means no arrival. The string `no_trade` means an arrival with no winner. A disabled quote has a null price and retains the chosen offset. |
| `market` | quoted_spread and executed_spread for the period. Both use the pre-trade reference. A missing side leaves the two-sided spread null. |
| `dealers.dealer_0` and `dealers.dealer_1` | state and next_state in own, rival, time order, legal_ids, next_legal_ids, action_id, effective_id, exploration_flag, epsilon, visit_count_before, visit_count_after, fill, q_after_execution, fee, penalty, liquidation, profit, reward, quoted_spread and q_update. Select by dealer key, independent of object order. |
| `q_update` | Null for baselines and frozen evaluation. Training Q rows carry alpha, gamma, old_q, target, td_error and new_q. Use the actual random branch for exploration_flag even if its selected action maximizes Q. Baselines have null epsilon. |
| `summary.jsonl`, market | One row per complete episode with periods, arrivals, outside, no_arrival, volume, volume_per_period, no_trade_rate, outside_rate, quoted_periods, quoted_spread and executed_spread. `market.quoted_spread` implements the proposed `market_quoted_spread`. |
| `summary.jsonl`, dealers | Each dealer has profit, reward_sum, discounted_return, fills, mean_q2, boundary_occupancy, quoted_periods, quoted_spread, executed_spread and two episode-level counts of unique state/action and state/effective-group pairs. Recompute distinct pairs across episodes from raw data. |
| `metadata.json` | One object per fixture with run_id, schema, mode, settings, config_sha256, source_sha256, python, rng, environment_draws, updates, rollout_seconds and status. Settings include the entire environment envelope for audit. No learner receives this file. Runtime excludes serialization. |

For integrated runs also store the executed Git revision, dependency versions, pilot/main designation, pairing, seat map, master seed, resolved episode counts and budgets, checkpoint paths, attempt ID, machine ID, full elapsed time, output location, failure cause and audit status. These are required before analysis. Fixture metadata alone is ineligible.

## Model training records for P3-A2 F5

The runner copies each learner’s optional `last_update` immediately after
`update`. The existing `dealers[d].q_update` key is the wire format used by
the A2 audit. Use the seat map in the run plan to interpret each dealer's
record. Baselines and frozen evaluation have a null record. Q training
retains its six numeric fields.

For model training, use C's `UPDATE_RECORD_KEYS` in
[model_based.py](../../src/qd2/agents/model_based.py). The same fields
feed [C's refit log](../../scripts/run_model_inventory.py).

- Count a fit only on `refit=true`. Track `fit_status`, `fit_reason`,
  `fallback_active` and `fallback_rung` on these rows. The current fit
  repeats between refits. Count accepted fits at rung 0, reuse at rung 2
  and prior fallback at rung 3.
- `fill_intercept_hat`, `fill_sensitivity_hat`, `p_arr_hat` and `rho_hat`
  are live estimates. `n_fit_obs` and `distinct_active_offsets` describe
  the observations available to the fit.
- `plan_fill` holds the active plan's inputs, which can lag the live estimates.
  Use `replanned`, `plan_version` and `min_opp_mass` to track refreshes
  and sparse opponent cells. Derive the one-based decision number from
  `episode * horizon + step + 1`.

No simulator truth, oracle values or random streams belong in the update.
The runner tests exercise the real producer and a mutable stand-in.

## Seeds, identifiers and configuration identity

- The draft CSV uses `p1-b3-v1-{pairing}-{exploration}-{replicate:02d}` in declared order. Each master seed is the first configured seed plus the zero-based CSV data-row number. Freeze actual seed assignments with the manifest. A retry reuses that assignment.
- `config_sha256` in the draft hashes the parsed object with keys `plan`, `environment` and `learner` and their complete JSON documents as values. The A3 combined identity separately covers both parameter sets and fixture expectations. In a fixture, hash the stored `settings` object. The fixture run ID includes the case, seed and first twelve hash digits. The source digest covers the runner, adapter, ledger, agent, seed and log source texts keyed by relative path with normalized line endings.
- `qd2.seeds.fingerprint` hashes UTF-8 JSON with sorted keys, compact separators, escaped non-ASCII and no nonfinite values. Convert the SHA-256 digest of `["qd2-v1", master, run_id, phase, owner, episode, purpose]` to an unsigned big-endian integer. The training, frozen_evaluation and fixture phases have separate streams. Fixture evaluation uses the frozen_evaluation namespace and retains is_fixture=true. Use distinct run IDs for pilots, diagnostics and main comparisons.
- For owner `environment` supply the episode number and purposes `arrival`, `side`, `allocation`, `price`. For each dealer use null episode and `exploration_gate`, `exploratory_action`, `greedy_tie_break`. Each agent starts once per phase. B uses CPython 3.13 `random.Random` (MT19937). The C reference uses NumPy's own generator for ties. Record each implementation and version. Forced events consume zero environment draws.
- Visit counts start at zero per phase and track the submitted ID at a given state. Keep all nine IDs per nonterminal state. The effective representative is `id % 3` at +2, `3 × floor(id/3)` at −2 and the ID elsewhere. Report conditional coverage over visited states separately from structural ceilings of 225H ID pairs and 165H group pairs. Use a reachability denominator only when justified. Never count terminal decisions.

Before aggregation, check unique keys, contiguous periods, exactly one summary per completed episode, assigned reward ownership and the two dealer fill counts against market volume. Use exact discrete comparisons and absolute tolerance 1e-10 with zero relative tolerance for A3 arithmetic.

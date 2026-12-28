# P3-A2: Integration findings for the Q-learner and the model learner

Issue: [P3-A2 / #32](https://github.com/Zerune0/market-making-learning/issues/32).
Files: [audit_integration.py](../../scripts/audit_integration.py),
[integration_cases.json](../../fixtures/integration_cases.json),
[integration_results.csv](../../results/validation/integration_results.csv) and
[test_audit_integration.py](../../tests/test_audit_integration.py).

**Result:** both learners receive the same information and the same rewards. Their updates
match a separate calculation. There are five findings, all about the model learner's
planning, checkpoints or logs. **F1 and F2 should be fixed before inventory pilots.**

**Versions:** main at `ddeed82` with the Q-learner (P3-B1) and fill estimator (P3-C1), plus
the estimated planner (P3-C2) at `234cbe9` from
[PR #108](https://github.com/Zerune0/market-making-learning/pull/108), which was still open.

## Findings

| ID | Finding | Type | Owner | Before pilots? |
| --- | --- | --- | --- | --- |
| F1 | Resuming in mid-episode changes later actions | Planning | C | **Yes** |
| F2 | A saved model loads under different public settings | Planning | C | **Yes** |
| F3 | A rejected checkpoint still changes the agent | Logging (checkpoint) | C | Recommended |
| F4 | The first plan can include data that arrived after the start | Planning | C | Recommended |
| F5 | Runner logs contain no update record for the model learner | Logging | B and C | Recommended |

No mismatch was found in the environment, the Q update or the model's fill and rival counts.

### Reproduce a finding

```sh
python scripts/audit_integration.py --case F1
```

Replace `F1` with any ID. Exit code 1 means it still reproduces, 0 means it no longer does,
and 2 means the model learner is not on the branch. Each command also runs the Q-learner for
comparison. Inputs are saved in `integration_cases.json`: `configs/base.json`, dealer 0 as
the learner, `FixedAgent(0)` as the rival and one 50-step episode.

Until PR #108 is merged, use a temporary branch that contains both:

```sh
git switch -c p3a2-check origin/feature/32-integration-findings
git merge origin/feature/64-model-based-planner
```

### F1. Resuming in mid-episode changes later actions

- **Case:** master seed 37, stop after step 1 and resume from B's journal.
- **Smallest failing row:** step 2, state (−1, 0, 48), exploration false. The uninterrupted
  run submits ID 5. The resumed run submits ID 8.
- **Cause:** the agent normally replans only after a refit or an episode end. `_load_model`
  replans at once from the current rival counts and arrival and buy rates, which already
  include later periods. The checkpoint does not save the active plan or its inputs.
- **How common:** in a separate check with 80 seeds, two episodes and stops after 1, 2, 3 or 5
  steps, 128 of 320 resumed runs differed. With 20 seeds, stops at steps 10, 40 and 60 gave 13
  of 60, and a stop at the episode end (step 50) gave 0 of 20. The Q-learner gave 0 of 80.
- **Suggested fix (C):** save the inputs of the active plan and rebuild the plan from them.
- **Until then:** resume the model learner only from episode ends.

### F2. A saved model loads under different public settings

- **Case:** master seed 37. Train one episode, change one public value, then load the saved
  model for frozen evaluation.
- **Observed:** changes to `gamma`, `fee`, `inventory_penalty` and `liquidation_cost` are all
  accepted. The Q-learner rejects all four.
- **Effect:** the model plans with whatever settings it is given, so an evaluation could use
  a different reward from training without an error.
- **Suggested fix (C):** save `public_config` in `model_state()` and require an exact match,
  as `QLearningAgent` does.

### F3. A rejected checkpoint still changes the agent

- **Case:** master seed 37. Remove `exploration_gate` from a trained agent's checkpoint and
  restore it into a new agent.
- **Observed:** `restore` raises `ValueError`, but the new agent now has 50 decisions instead
  of 0. The Q-learner stays at 0.
- **Suggested fix (C):** validate the random streams before replacing the model.

### F4. The first plan can include data that arrived after the start

- **Case:** master seed 8. The first decision explores, so no plan is built until step 1,
  after one observed period.
- **Expected:** the P1-C3 design refreshes the plan only every `K_fit` steps and at episode
  ends, so the initial plan should use the prior alone.
- **Effect:** plan timing depends on an exploration draw. In 200 seeds this happened in 69.
- **Suggested fix (C):** build the first plan in `reset`.

### F5. Runner logs contain no update record for the model learner

- **Case:** master seed 37, all 50 rows.
- **Observed:** `q_update` is null for every model decision, because the runner logs
  `agent.last_update` and the model learner does not set it. The Q-learner's rows are complete.
- **Effect:** fit status, fallbacks and replans cannot be checked from the logs. P3-C3 and
  P4-C1 need fallback frequency.
- **Suggested fix (B and C):** agree on a small per-step record, for example fit status,
  fallback rung, fitted parameters and plan count.

## What was compared

Each learner ran all 42 P3-A1 cases (7 scenarios, 3 opponents, both seats) through B's
runner, with two training episodes and one frozen episode per case. The expected values are
recomputed from the submitted IDs and market events, not from B's derived log fields.

| Check | Comparison | Q-learner | Model learner |
| --- | --- | --- | --- |
| `packet` | State, masks, IDs, terminal flags and feedback given to `update` against the log | 3,612 steps, all equal | 3,612 steps, all equal |
| `reward` | Environment reward, agent payload and log against a separate formula, both dealers | 7,224 rewards, max difference 1.7e-14 | 7,224 rewards, max difference 1.7e-14 |
| `q_update` | Full Q table and visit counts rebuilt from events | Max difference 2.2e-15 | n/a |
| `observation_counts` | Arrivals, buys, forced outcomes and fill cells, including nonfills | n/a | All equal |
| `opponent_counts` | Rival actions at pre-trade states, with one decay per episode | n/a | All equal |
| `planned_reward` | Reward used for planning plus the realized price move, for each event | n/a | Max difference 8.9e-16 |
| `frozen` | No exploration and no change to the saved policy | 1,806 steps, pass | 1,806 steps, pass |
| `same_information` | Every field received by the two learners | Same fields | Same fields |

**Known-model planner:** its outcomes were compared with the environment's for all 25
inventory states, all 81 joint actions and both a normal and a final step. Probabilities,
next inventories and rewards agree on 75,330 outcomes (max difference 1.2e-14).

### One transition side by side

F1's run, step 1: state (0, 0, 49), submitted ID 0 (bid 1, ask 1). A buying customer trades
with dealer 0, and the reference price stays at 101.

| Source | Reward for dealer 0 |
| --- | --- |
| Hand calculation: 1 − 0.05 fee − 0.1 × (−1)² | 0.85 |
| Environment, agent payload and log | 0.85 |

The next state is (−1, 0, 48) and `terminal` is false, so there is no liquidation charge.

## Differences to keep in mind

These are design choices, not bugs. Please confirm them before the pilots.

- **Same packets, different use.** The Q-learner uses its reward and gamma. The model learner
  also plans with the public fee, penalty, liquidation cost and offsets.
- **Model structure.** The model learner assumes a logit fill rule with an outside option and
  a zero expected price move. Both match the simulator. It learns the parameter values from
  data, but the Q-learner is not given this structure. Reports should say so.
- **Boundary IDs.** At ±2 the model treats IDs that differ only on the disabled side as one
  action. The Q-learner keeps a separate value for each ID. Compare policies by effective
  quote there.

## Run the full audit

```sh
python scripts/audit_integration.py
```

It takes about 5 seconds and writes to `results/local/p3_a2/`, which Git ignores. The command
fails if any mismatch is not assigned to a finding. `learner_source_sha256` in the table
identifies the exact learner file. After a fix, rerun the case and the full audit, and
replace the saved table.

## Limits

- Passing these checks does not show that either learner converges or trades well.
- Rivals here are fixed. Q–Q, Model–Q and Model–Model pairings belong to P4-A1.
- The settings are drafts (epsilon 0.30 to 0.05 over 80 decisions), chosen for a short run.
- The tests plant faults, such as swapped rewards and a second liquidation charge, to confirm
  that the audit detects them. They do not assert F1–F5, so fixing those will not break CI.

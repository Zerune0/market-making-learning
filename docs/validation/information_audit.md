# P3-A1: Fixed opponents and learner information audit

Issue: [P3-A1 / #7](https://github.com/Zerune0/market-making-learning/issues/7).
Inputs: [P2-A3](https://github.com/Zerune0/market-making-learning/issues/31) simulator,
[P2-B2](https://github.com/Zerune0/market-making-learning/issues/46) runner and
[P2-C3](https://github.com/Zerune0/market-making-learning/issues/63) oracle with its review
fixes ([PR #102](https://github.com/Zerune0/market-making-learning/pull/102)), from main at
`6e9bce1`.
Files: [fixed_opponents.json](../../fixtures/fixed_opponents.json),
[check_agent_integration.py](../../scripts/check_agent_integration.py) and
[test_agent_integration.py](../../tests/test_agent_integration.py).

**Status:** ready for B and C to run with their own learners. The Q-learner (P3-B1) and
the integrated estimator (P3-C1, P3-C2) were not merged when this check ran.

## Run your agent

```sh
python scripts/check_agent_integration.py --agent your.module:YourAgent
python scripts/check_agent_integration.py --agent path/to/agent.py:YourAgent --agent-kwargs '{"alpha": 0.1}'
```

This runs 7 scenarios × 3 opponents × 2 seats = 42 cases, with a new agent instance for
each. Use `--scenario`, `--opponent`, `--seat` and `--episodes` to change the selection.
The exit code is nonzero if any case fails. No environment changes are needed.

Exports go to `results/agent_integration/<agent>/`, which Git ignores. An existing
directory is never overwritten.

| File | Contents |
| --- | --- |
| `raw_transitions.jsonl` | B's runner rows plus scenario, opponent and learner seat. No oracle data |
| `oracle_reference.jsonl` | For each learner decision: nine oracle values, optimal IDs and action gap |
| `summary.jsonl` | Episode metrics, oracle start value and discounted action gap |
| `metadata.json` | Agent, revision, hashes, failures, every field the agent received and each oracle's version, config hash and opponent |

**Agent requirement not listed in A2:** B's runner reads `agent.last_exploration` after
each `act`. It must be a bool. C's reference `PlannerAgent` does not set it, so it needs
`--assume-greedy`, which logs exploration as false. Use that option only for an agent
that never explores. A learner with an exploration schedule must report the real flag.

## Fixed opponents

| Name | Action IDs | Quote | Oracle opponent |
| --- | --- | --- | --- |
| `fixed_narrow` | 0 | 1/1 | `0` |
| `fixed_wide` | 8 | 3/3 | `8` |
| `random_legal` | Uniform over 0–8 | Any of the nine | `"uniform"` |

They use B's `FixedAgent` and `RandomLegalAgent`, whose policies never update. The
submitted ID does not depend on inventory. At +2 the environment disables the bid, and at
−2 it disables the ask. A disabled side has no executable price and cannot trade. For the
random opponent, each enabled boundary quote therefore has probability 1/3. The script
rechecks these rules on every exported row.

## Scenarios

Inventories are (learner, opponent), and each case runs with the learner in both seats.

| Scenario | Inventories | Periods | What it covers |
| --- | --- | --- | --- |
| `neutral` | (0, 0) | 50 | Both sides enabled |
| `both_at_upper_limit` | (+2, +2) | 50 | No dealer can buy |
| `both_at_lower_limit` | (−2, −2) | 50 | No dealer can sell |
| `opposite_limits` | (+2, −2) | 50 | One dealer available on each side |
| `last_step` | (+1, −1) | 1 | One liquidation charge, no next action |
| `no_arrival` | (0, 0) | 50 | No customer in the first period |
| `outside_rejection` | (0, 0) | 50 | First customer rejects both dealers |

- **Events come from seeds, not overrides.** The saved seeds give the stated first event
  for all 81 joint actions, so the result does not depend on the learner. This holds for
  episode 0 in training mode. Later episodes are ordinary samples.
- **Configuration.** Scenarios keep the accepted base law and change only starting
  inventories. `last_step` also sets the horizon to 1. The runner admits only configs
  marked approved, so the derived configs keep that flag and are labelled
  `integration_diagnostic_only`. They do not approve any new experimental setting.

## Every field an agent receives

The wrapper compares all nested keys with the fixture's `learner_packets` allowlist
before forwarding a packet. A missing or an extra field stops the case. Both learners
use the same A2 interface, so B and C receive the same fields.

| Call | Fields | Q-learner use (B1 design) | Fill-model use (C2 reference) |
| --- | --- | --- | --- |
| `reset` | `dealer_id`, `mode`, `checkpoint` (null here) | Identity and mode | Identity and mode |
| `reset` | `public_config`: contract version, approval flag, offsets and units, inventory bounds, horizon, gamma, fee, inventory penalty, liquidation rule and cost, mask version | Gamma and action grid | All economic terms, for planning |
| `reset` | `seed_bundle`: the agent's own three streams | Exploration and ties | Ties; exploration once added |
| `act`, `update` | Own observation: `dealer_id`, both inventories, `time_remaining`, `reference_price`, `side_mask`, `legal_action_ids` | State key and legal IDs | State key and legal IDs |
| `update` | Own `action_id` | Entry to update | Not needed; feedback repeats it |
| `update` | `result`: both next observations, both rewards, `terminal`, `truncated`, `termination_reason` | Own reward, next state, terminal | Terminal flag |
| `update` | `result.feedback`: `step_t`, pre-trade `shared_state` and `action_masks`, `joint_action`, `realized_quotes`, `opportunity_occurred`, `order_side`, `outcome`, `execution_price`, `quantity` | Not needed for the Q update | Fill fit and rival-action counts |

Two points to keep in mind when comparing learners:

- **Rival quotes appear only after the fact.** `joint_action` and `realized_quotes` arrive
  in `update`, once both dealers have acted. They are never in the `act` observation.
- **Both rewards are in `result`.** A2 allows this. Each learner must select its own
  reward by dealer ID.

## What is excluded, and the evidence

| Excluded | Check |
| --- | --- |
| True arrival, side, fill and price parameters (`simulator_private`) | Not in any allowlist. A probing agent searches every packet and finds none; reading `fill_sensitivity` raises `KeyError` |
| Rival's current quote | Absent from the `act` observation. Reading `joint_action` there raises `KeyError`, and an injected copy is rejected before the agent sees it |
| Oracle values | The oracle is built after all rollouts and written to its own file |
| Cash ledger, simulator audit, environment seeds and draws | Not in any allowlist; the probing agent finds none |
| Environment, oracle or planner objects | After each case, the script searches the agent's attributes, containers, closures and module names. C's `OracleAgent` is rejected, as is a module that imports `qd2.env` |

## Results

Rerun on 2026-12-27 against the updated P2-C3 with Python 3.13 on macOS (Apple silicon).

| Agent | Cases | Result |
| --- | --- | --- |
| `RandomLegalAgent` (script default) | 42 | Pass |
| `FixedAgent(4)` | 42 | Pass |
| C's reference `PlannerAgent`, with `--assume-greedy` | 42 | Pass |

These results show that the interface works. They say nothing about learning quality.

As a check on the oracle reference, `FixedAgent(4)` played 1,500 `neutral` episodes in each
seat against each opponent (9,000 in total). In expectation, the discounted return equals
`start_value` minus the discounted action gap. The six mean differences were between −0.058
and +0.037, all within one standard error (about 0.06).

## Reading the oracle reference

- The oracle knows the true law and the opponent's fixed policy, so it is an
  extra-information diagnostic and not a competitor.
- P2-C3 leaves matching the oracle to the run to its caller. The script compares the full
  config hash and the opponent for every run and stops on a mismatch. The oracle covers all
  states, so it is solved on the base config with only the horizon changed. At H = 50 its
  `config_sha256` is the accepted base config's hash.
- `action_gap` is the oracle value of the state minus the oracle value of the chosen
  action. It is zero for any optimal ID, including boundary aliases.
- One episode's return is noisy and can exceed `start_value`. Do not use one episode as a
  pass or fail test of a learner.
- The dealers have the same fill law, so one oracle serves both seats. A test compares
  the two seats' transition laws.

## Limits

- This is a data-contract check, not a security boundary. Python code that deliberately
  hides an import or reads a config file can still reach the truth. Code review must cover
  that.
- The object search looks at names in the modules that define the agent's classes. It does
  not follow every module those modules import.
- Only training mode with new agents is covered. Checkpoint formats and frozen evaluation
  need the finished learners.
- B and C still need to run their own learners. That part of the acceptance checklist
  stays open until they do.

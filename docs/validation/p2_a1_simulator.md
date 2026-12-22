# P2-A1: Runnable simulator and first handoff

Related: [P2-A1 / #5](https://github.com/Zerune0/market-making-learning/issues/5).
Built from merged main `d5c62c78f6896545a6e341f5dd7149a034610b1f`, A2 contract
`1.0.0-draft.1`, A3 v2 configs/fixtures, and B's merged agent and seed modules.
PR #79 was closed unmerged. Its single-RNG implementation and result shape are
not reused. The source digest in each example identifies the executed files;
the PR commit identifies the whole release.

## Run the first trace and sampled demonstration

From the repository root with Python 3.13, these commands require only the
standard library (`-S` disables site packages):

```sh
python -S scripts/demo_environment.py --output results/reproduction/p1_a3/approved_debug
python -S scripts/demo_environment.py --config configs/base.json --random-agents --output results/reproduction/p1_a3/approved_base
```

Both commands use **B's actual `FixedAgent` / `RandomLegalAgent`**, not substitute
stubs. The first replays all three A3 events with fixed IDs 0/8. The second
samples an entire H=50 base episode with two random legal agents. Each calls
both agents on separate copies of the same pre-action snapshot, then calls the
environment once, then passes independent copies of the same learner-safe
result to each update. No Q-learning or production experiment is implemented.

Both current configs are accepted and these commands run without an override.
B's [explicit acceptance](https://github.com/Zerune0/market-making-learning/issues/29#issuecomment-7971434324)
and C's acceptance relayed by A on 2026-12-22 are recorded in both envelopes.
All four numerical/fixture fingerprints are unchanged. Explicitly unapproved
inputs remain rejected by default. Acceptance covers shared environment settings,
not production admission. The current commands write fresh outputs, preserving
the original review-mode results below.

[Current A3 acceptance evidence](../../results/validation/p1_a3_acceptance.json)
records the approved-path runs, source hashes, commands and validation results.

Historical review-mode artifacts from commit `505e0ae` (approval was false):

- [Complete three-step forced trace](../../results/examples/p2_a1/debug/trajectory.jsonl)
  and [debug metadata](../../results/examples/p2_a1/debug/metadata.json).
- [Complete sampled H=50 trace](../../results/examples/p2_a1/sampled/trajectory.jsonl)
  and [sampled metadata](../../results/examples/p2_a1/sampled/metadata.json).
- [Base transition table](../../results/examples/p2_a1/sampled/transition_table.json)
  and [debug-law transition table](../../results/examples/p2_a1/debug/transition_table.json).
- [Release evidence](../../results/validation/p2_a1_release.json), including the
  local checks and B's exact shared-revision replay.

The sampled trace is kept with its original seed and outcomes, including
negative returns. It is not evidence of learning performance. The metadata is
runner/audit-only: it records complete settings, source/config digests, actual
Python version, private seed bundles and environment draw counts. Never pass
metadata or audit records into agents.

## API and deterministic fixture access

```python
from qd2.env import MarketEnvironment, load_config
from qd2.seeds import seed_bundle

config = load_config("configs/base.json")
env = MarketEnvironment()  # accepted config; no review-mode override
seeds = seed_bundle(
    20261222, "p2-a1-example", "frozen_evaluation", "environment", episode=0
)
observations = env.reset(seed=seeds, config=config)
assert env.legal_actions(observations["dealer_0"]) == tuple(range(9))
result = env.step({"dealer_0": 0, "dealer_1": 8})
audit = env.audit_last_step()  # reviewer/runner only
```

`reset` returns the A2 dealer-keyed observation map. `step` returns exactly
`observations`, `rewards`, `terminal`, `truncated`, `termination_reason` and
`feedback`. Feedback preserves pre-trade shared state, masks, submitted IDs,
offsets and executable prices, including on no arrival. Disabled-side prices
are null. All nine IDs remain legal before terminal; boundary aliases are not
renumbered. Neither observation contains the rival's current action.

For literal A3 cases, `reset_fixture(seed=..., config=..., state=...)` initializes
the stated cash, inventories, reference price and time remaining, and
`step_forced(joint_action, event)` forces a supported event. Both require the
explicit fixture opt-in. Event fields are `opportunity_occurred`, `order_side`,
`outcome`, `price_increment`. Illegal/masked winners, multiple winners, invalid
IDs, unsupported price moves and impossible no-arrival/outside combinations
raise `ValueError`. Forced events consume **zero** environment draws.

The accepted debug config's ordinary `step` automatically follows its declared
replay without diagnostic opt-in; submitted actions must match the replay row.
External arbitrary forced events still require the explicit fixture opt-in. This avoids labeling an arbitrary
random-agent trace as the fixed A3 replay. The standalone fixture expectations
are unchanged and remain hand-calculated, independent of simulator code.

## RNG and accounting semantics

The environment consumes B's four named seeds: `arrival`, `side`, `allocation`,
`price`. Each owns a distinct CPython `random.Random` MT19937 object. A sampled
period consumes exactly one `random()` from **each** stream, including no-arrival
and both-disabled periods. This fixed draw schedule keeps exogenous stream
positions independent of agent draws and order execution. B's `qd2-v1` seed
derivation is reused; agent bundles are separately derived by dealer/phase.
Do not substitute one master-seeded shared generator. Replaying the same source,
config, seed bundle and submitted actions reproduces the episode.

The allocation probabilities are masked MNL with outside log-weight zero.
Disabled dealers are removed before normalization. There is at most one winner
per period. No arrival has null side/outcome; outside rejection has an arriving
customer and outcome `no_trade`.

Cash/inventory execute at the old price, then price moves. Each dealer receives
marked wealth change minus lambda times post-execution inventory squared. On
the last period, `L=-c*abs(q_prime)` enters that reward once; liquidation cash
flow is `q_prime*S_next+L`, final inventories are zero, and next legal IDs are
empty. No terminal bootstrap/value is added. `audit_last_step()` returns copies
of before/after state and every per-dealer A3 ledger component, separately from
the learner result. The audit also labels forced versus sampled execution,
conditional choice probabilities and private truth.

The first replay gives these independently specified values (tolerance 1e-10):

| Step | Event | Reward dealer 0 | Reward dealer 1 |
| --- | --- | --- | --- |
| 0 | Dealer 0 buys at 99 | 0.85 | 0 |
| 1 | Dealer 1 sells at 103 | -0.10 | 2.85 |
| 2 | No arrival; both liquidate | -0.30 | -0.30 |

Final cash is 0.75 / 2.75; both inventories are zero. Discounted returns are
0.48425 / 2.43675 at gamma=0.95. Fees, holding penalties and liquidation are
recorded separately. Floating-point trace serialization may show tiny rounding
differences; inventories, IDs, masks, flags and event categories must match exactly.

## Transition interface for C

`enumerate_transitions(config, state, joint_action)` is a pure diagnostic
function; `env.transition_table(joint_action)` uses the current environment
state. Both return exact event/price branches without drawing random numbers or
changing the environment. `state` contains `inventories`, `cash`,
`reference_price`, `time_remaining`. Cash may be set to zero for reward/transition
queries because reward depends on wealth differences, not cash level.

Each branch includes probability, arrival/side/outcome/price-move event,
per-dealer rewards, post-execution inventories, complete next state and terminal
flag. C may aggregate branches by next state; preserve probability-weighted
rewards when distinct events reach the same state. At terminal, next inventories
are zero; post-execution inventories remain separate for penalties/liquidation.
There is no terminal continuation value. No-arrival and outside branches remain
distinguishable for likelihood filtering.

The saved tables cover neutral inventory, each boundary, both bids disabled,
both asks disabled, opposite boundaries and terminal long/short positions.
They describe the **underlying stochastic law**, even for a debug config whose
runtime replay forces one specified outcome. They are diagnostic-only and are
not learner observations or evidence of an equilibrium.

## Verification and handoff limits

In the existing research environment:

```sh
python scripts/check_accounting_fixtures.py
python -m pytest tests/test_market_environment.py -q
python -m pytest -q
python -m pytest docs/design/planner_reference.py -q
python -m ruff check .
python -m ruff format --check .
python -m pip check
```

Checks compare the **real simulator** with all 17 unchanged literal A3 cases
and both full A2 packets. Independent C probability and reward calculations are
checked across 25 inventory pairs × 81 joint actions × two configurations =
4,050 settings. Probability tolerance is 1e-12; ledger/reward tolerance is
1e-10, both absolute with zero relative tolerance. Terminal cases use the
literal expectations rather than comparing two calls into the same ledger.

Further checks cover invalid actions without RNG/state changes, mask aliases,
single winners, terminal lifecycle, deep-copy isolation, exact replay, all four
streams, and both seats of C's reference planner consuming real simulator
packets. A fixed-state sample of 20,000 draws checks fill/outside/no-arrival and
price frequencies against independent analytic probabilities using a declared
7-standard-error binomial margin. This sampling check is probabilistic evidence,
not a correctness proof. Full test results are recorded in the release evidence.

A reran B's exact requested shared revision
`f215fe5ade6f0ca2ba42b6711b1e92b9015a5eb9` on the local Mac with Python 3.13.5:
`python scripts/demo_agent_interface.py` and
`python -m unittest discover -s tests -p test_agent_stub.py -v`.
All six tests passed, including the NumPy-dependent C compatibility test; no test
was skipped. CSV, JSONL and coverage matched the committed files byte for byte:
seeds 101/202, actions 1/3/1, rewards 0.6/0.9/2.0. A's result is appended to the
[machine record](../../results/validation/three_machine_scaffold.csv); historical
records and C's unavailable result remain visible. This establishes A's replay,
not a three-machine pass.

Remaining gates: C's own machine replay, teammate code review, later real
learner integration and production admission. A3 parameter acceptance is recorded,
and the actual accepted configs complete both episodes without the diagnostic
override. The separate unapproved-input rejection and arbitrary-forced-event
rejection tests pass. Current validation is 137 repository tests plus 8 separate
C reference tests; the original 131-test release record remains historical.
No new dependency, changed research parameter, learned policy, formal proof or
production-admission claim is part of this update.

# P1-B2 A2-compatible fixture/stub — Issue #44

## Run

From the repository root (Python 3.13):

```sh
python scripts/demo_agent_interface.py
python -m unittest discover -s tests -p test_agent_stub.py -v
```

Default `configs/scaffold.json` prints:

```text
FIXTURE/STUB: forced transitions, no simulator or trained model
(1, 0, 3) 1 True
(2, 0, 2) 3 True
(1, 0, 1) 1 True
Recorded actions: 3
```

CSV/JSONL and coverage are in `results/examples/b2/`. Three rows represent
three decisions for the selected logging dealer (default dealer_0); both agents
act and receive updates each period. ID coverage is 3 visits / 3 unique pairs,
with 27 legal pairs conditional on visited states; global coverage is unknown.
Effective boundary groups are reported separately, never substituted for ID counts.

## Shared A2 API

A2 **is present** on current main `25bf0dd` via PR #85. The stub now uses
`docs/design/agent_api.md` version `1.0.0-draft.1`:

```python
reset(*, dealer_id, public_config, seed_bundle, mode, checkpoint=None)
act(observation) -> int
update(observation, action_id, result)
```

Exploration metadata stays available as `agent.last_exploration`; `act` returns
a native integer. FixedAgent prefers its configured ID, otherwise the smallest
legal ID; RandomLegalAgent draws uniformly from sorted legal IDs. There is no
greedy tie or Q table. RandomLegalAgent remains a stochastic baseline in frozen
evaluation, while both policies' update methods perform no learning or counters.
Reset is required before use; stateless stubs reject non-null checkpoints.
Unapproved configuration requires explicit `allow_unapproved_fixture=True`.

Observations carry dealer identity, own/opponent inventory, time, reference
price, side mask and legal IDs. Results carry dealer-keyed observations/rewards,
terminal/truncated/reason and complete A2 feedback: pre-trade shared state and
masks, joint actions, realized offsets/prices, arrival, customer side and outcome.
Disabled quote prices are null. Both actions are collected before any result is
released. Each act/update call receives an independent deep copy.

Cash and inventory ledger details are kept in `audit_only` logging records.
Neither audit nor fixture wrapper/config/expected views is passed to update.
Only the six-field A2 StepResult is passed. PublicConfig and private agent seed
bundles are passed separately at reset; environment seeds never reach an agent.

## Fixture and RNG limits

This remains three forced events, not a simulator. Initial inventories are
(1,0), initial cash (-99,0), price 100, zero fees and liquidation cost, lambda .1.
Force customer sell, buy, buy to dealer_0. States remain
(1,0,3) -> (2,0,2) -> (1,0,1) -> (0,0,0). Executions use the *actual submitted*
quote ID. With fixed ID 0, the original cash [-99,-198,-97,4] and rewards
[.6,.9,1] are unchanged and tested. Random actions may change execution prices,
cash and rewards; they do not change the forced exogenous schedule. No sampled
fill probability or real market result is implied.

Boundary bid/ask disabling and nine-ID aliases now match A2. Synthetic restricted
masks test selection only; they do not redefine the environment mask policy.
At +2, effective group is action % 3; at -2 it is 3*(action//3).

Named private streams use SHA-256 seed derivation
`int.from_bytes(sha256("b2-a2-v2:{seed}:{purpose}"), "big")` and CPython
`random.Random` MT19937. Agent purpose labels are
`run0/{dealer}/fixture/{exploration_gate,exploratory_action,greedy_tie_break}`.
The forced market schedule consumes no RNG draws. Each dealer has its own
streams, no mutable RNG is shared. New v2 labels intentionally change the old
v1 random action example. Exact replay requires the same source/config/version.

## Verified compatibility and remaining gates

- B2 consumes both unchanged A2 example packets from both dealer identities;
  reward/key ownership and terminal cases are checked.
- C's unchanged `PlannerAgent` consumes B2 packets from both seats, runs act and
  update for three periods, and consumes A2 examples through its own adapter.
- Audit exclusion, mutation isolation, legality, replay, boundary aliases,
  logging and original fixed-policy arithmetic have executable checks.
- Full working-tree suite: 14 passed. C reference suite: 8 passed separately.
- Actual committed main `25bf0dd` was tested in a separate temporary snapshot:
  A2 example tests plus C reference tests: 14 passed, on this B machine only.
- This B2 correction is **uncommitted**, based on B2 `642696e` plus main
  `25bf0dd`. No shared committed revision contains the correction yet. Source
  fingerprint and local validation are recorded in the machine CSV. A/C results
  are unavailable. User commit and all three machine reruns remain necessary.

A2's `approved_for_integration=false` remains unchanged; executable compatibility
does not approve experimental parameters, production use or all team review gates.
No A/C implementation or design file is changed by B2. No Q-learning is added.
See [setup](../setup.md) for environment and exact commands.

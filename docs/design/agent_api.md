# P1-A2: Shared environment and agent contract

Contract version **1.0.0-draft.1**. C confirmed the design. Fixture checks pass on B’s machine. B’s formal interface review and real-simulator integration remain pending.
**approved_for_integration = false**. Related issue: #28.

This reconciles the following actual artifacts, not just their issue descriptions:

- A: [P1-A1 document at the reviewed PR #81 head](https://github.com/Zerune0/market-making-learning/blob/dedf6b10487569fd7db284994e259082771aac67/docs/design/environment.md).
- B: [Merged P1-B1 specification from PR #82](https://github.com/Zerune0/market-making-learning/blob/4fd25d7a3df998aa377226dffcf9a11547d19943/docs/design/q_learning.md)
  and [learner draft](https://github.com/Zerune0/market-making-learning/blob/4fd25d7a3df998aa377226dffcf9a11547d19943/configs/learner_draft.json).
- C: [P1-C1 fill-model/data requirements on upstream main](https://github.com/Zerune0/market-making-learning/blob/2a395344f1af1303ff72e3413891e690931cbb20/docs/design/fill_model_draft.md).

The companion `docs/examples/step_example.json` supplies two complete packets
with independent expected B/C views. `tests/test_agent_stub.py` exercises the B2 stub
and C’s reference planner from both seats. These checks cover example packets only.
P1-A3 still owns parameter approval and frozen accounting fixtures.

## 1. Decisions reconciled for this proposed version

| Requirement | Shared resolution | Review status |
| --- | --- | --- |
| A's global dealer order versus B's self/opponent state | Global string IDs `dealer_0`, `dealer_1`; per-agent observations identify the recipient and put its inventory first. | C confirms IDs/signature alignment; B review pending, example checks passed |
| C's mathematical dealers 1,2 and outside category 0 | Map C dealer 1 -> `dealer_0`, C dealer 2 -> `dealer_1`, and C outcome 0 -> `no_trade`. | C confirms feedback design; example adapter checked |
| Side availability versus nine action IDs | Explicit bid/ask side masks plus all nine legal IDs before terminal; disabled-side aliases retained. | C confirmed; B review pending |
| C's pre-trade data versus A's next-state output | Feedback retains pre-trade `shared_state`, `action_masks` and offset/price quote records; next observations are separate. | C confirmed; B review pending, example checks passed |
| Arrival versus outside rejection | Boolean opportunity, customer-side direction, and nullable categorical outcome are separate fields. | C confirmed; example adapter checked |
| Terminal reward versus liquidation | Environment returns final penalized reward once; terminal masks are empty and bootstrap is zero. | C confirms DP reward timing; B review pending |
| Rival-action observability | Mode F reveals both submitted actions and quotes after every completed step. | C confirmed; example consumers checked |
| Independent random streams | Four environment streams and separate per-agent streams. | Generator and seed derivation pending B confirmation |

C's confirmations come from the review feedback relayed by A, recorded in
section 8. They are scoped design confirmations, not integration test results
or approval of experimental parameter values.

## 2. Signatures and ownership

These are proposed Python signatures, not newly implemented functions:

```python
environment.reset(seed: EnvironmentSeeds, config: EnvironmentConfig) -> ObservationMap
environment.legal_actions(observation: Observation) -> tuple[int, ...]
environment.step(joint_action: dict[str, int]) -> StepResult
environment.audit_last_step() -> AuditRecord

agent.reset(*, dealer_id: str, public_config: PublicConfig,
            seed_bundle: AgentSeeds, mode: str, checkpoint=None) -> None
agent.act(observation: Observation) -> int
agent.update(observation: Observation, action_id: int, result: StepResult) -> None
```

`ObservationMap` and `StepResult` are dictionaries with the exact keys below,
not positional return tuples. JSON uses arrays where indicated. Each agent
receives only its own pre-action observation, public config and agent seed bundle.
Both receive the same learner-safe result after execution; select own reward by
the assigned dealer ID, never by iteration order. The runner collects both act
results against the same frozen pre-action snapshot before calling step or update.
Do not expose mutable shared objects: use independent deep copies or immutable
equivalents so one agent cannot alter what the other sees.

Agent reset initializes a run (or loads a supplied frozen checkpoint); do not
reset learned values or global exploration counters on every episode. Environment
reset initializes each episode. Runner-owned run/episode IDs, mode, checkpoint,
visit/update logs and seed lineage stay in runner metadata. Frozen evaluation
must not update Q values, estimator parameters or training counters.

`EnvironmentConfig` contains public settings and private simulator truth.
`PublicConfig` contains only contract version, approval status, offsets and units,
inventory bounds, horizon, gamma, fee, penalty, liquidation convention/coefficient,
and the mask-policy version. Never forward the full environment config to an
agent. True arrival/choice/price parameters, RNG state and oracle values are private.
Seed bundles contain only the recipient's own random streams, not environment
seeds supplied to a learner. Production/integrated runs must reject missing or
unapproved required settings. Explicitly labeled fixture review is permitted.

## 3. Dealer identity and observation schema

The only global dealer IDs are `dealer_0` and `dealer_1`. Every dealer-keyed map
must contain exactly those keys. Reference price is currency per asset unit;
inventory is in integer asset units. Time is integer periods, not a timestamp.

| Observation field | Type | Meaning |
| --- | --- | --- |
| `dealer_id` | string | Recipient, one of the two global IDs |
| `q_self_inventory` | integer in [-2,2] | Recipient inventory |
| `q_opponent_inventory` | integer in [-2,2] | Other dealer inventory |
| `time_remaining` | integer >= 0 | Before acting, H-step_t; after one step decreases by one |
| `reference_price` | finite number | Current public reference price |
| `side_mask` | `{bid: bool, ask: bool}` | Whether each side can execute for this recipient |
| `legal_action_ids` | sorted unique integer array | Proposed IDs 0..8 when nonterminal, empty when terminal |

B's state key is exactly `(q_self_inventory, q_opponent_inventory,
time_remaining)` after validating types/ranges; booleans are not integer inputs.
The JSON examples show both dealers' different keys and reward ownership.
C confirms that reference_price can be omitted from the planner state under
offset-based arrival/choice laws, price-independent fees, inventory masks and
liquidation costs, exogenous price increments with conditional mean zero given
the state, actions and execution outcome, and a fixed Markov opponent policy
depending only on inventories and time remaining. The objective is expected
discounted reward, with the specified inventory penalty.

Under these assumptions, expected step rewards and finite-horizon optimal
values are independent of the reference-price level, so an optimal policy can
use `(q_self_inventory, q_opponent_inventory, time_remaining)`. For a realized
outcome, the wealth change is the executed offset minus the fee, if any, plus
`q_prime * delta_S`; the absolute price cancels. Conditional mean-zero price
increments remove the last term in expectation.

`reference_price` remains in observations for quote construction and accounting.
Zero mean alone does not establish state sufficiency if fills, costs or the
opponent policy depend on absolute price. An adapting or history-dependent
opponent still requires the planner's stated approximation limits. B's
state-interface confirmation and a real-simulator check remain pending.
No pre-action observation contains current joint quotes, outcomes or hidden truth.

## 4. Actions, side masks and aliases

Each dealer chooses `action_id = 3 * bid_index + ask_index`, with indices 0..2.
Ordered public offsets are d0 < d1 < d2; bid = S-d_bid, ask = S+d_ask.
Joint action is, for example, `{"dealer_0": 0, "dealer_1": 8}`. Missing/extra
dealers, nonintegers, booleans and IDs outside 0..8 are errors, not fallback actions.

| Own inventory | Bid enabled | Ask enabled | Proposed legal IDs |
| --- | --- | --- | --- |
| -2 | true | false | 0..8 |
| -1, 0, 1 | true | true | 0..8 |
| +2 | false | true | 0..8 |
| Terminal, regardless of inventory | false | false | [] |

All nine IDs remain distinct Q entries in this draft. Do not silently canonicalize
or average them. At +2, IDs {0,3,6}, {1,4,7}, {2,5,8} are three effective ask
groups. At -2, {0,1,2}, {3,4,5}, {6,7,8} are three effective bid groups. Uniform
exploration over nine IDs gives each effective boundary quote probability 1/3;
greedy policies can still differ because alias Q values differ. B must log both
ID-level coverage and separately labeled effective-group coverage. C aggregates
opponent action probabilities over equivalent effects when constructing transitions.
C’s reference implementation aggregates boundary opponent counts by effective
side group as described in `docs/design/model_planner.md`. B’s stub reports both
raw IDs and effective groups. Formal B confirmation of the integration rule
is pending. Changing the rule requires a new mask/contract version and
explicit B/C agreement.

Disabled sides are excluded before choice normalization. Record chosen offsets
even for disabled sides, but their executable absolute prices are null, not zero
or infinity. C must apply the masks, not treat those offsets as available quotes.
An empty nonterminal legal-ID list is an error. Both asks are disabled only at
(-2,-2), and both bids only at (+2,+2); opposing boundaries leave one dealer
available on each customer side. The C1 fill draft uses the same convention
in [section 4](fill_model_draft.md).

## 5. Step result and post-action feedback

| StepResult field | Type | Meaning |
| --- | --- | --- |
| `observations` | map of dealer ID -> Observation | Next states, including liquidation if terminal |
| `rewards` | map of dealer ID -> finite number | Own undiscounted penalized wealth change in currency |
| `terminal` | bool | True only when the specified horizon ends |
| `truncated` | bool | Always false for a successful step in this version |
| `termination_reason` | null or `horizon` | `horizon` exactly when terminal |
| `feedback` | dictionary below | Shared post-action facts; available only after both actions |

| Feedback field | Type | Timing / meaning |
| --- | --- | --- |
| `step_t` | integer >= 0 | Zero-based period index before execution |
| `shared_state` | `{inventories: dealer map, time_remaining: int, reference_price: number}` | Pre-trade global state, not next state |
| `joint_action` | dealer ID -> integer | Realized submitted IDs |
| `action_masks` | dealer ID -> `{bid: bool, ask: bool}` | Pre-trade side masks; distinct from legal-ID lists |
| `realized_quotes` | dealer ID -> `{bid_offset, ask_offset, bid_price, ask_price}` | Offsets and prices in currency per unit; prices null for disabled sides |
| `opportunity_occurred` | bool | Customer arrived, independently of whether it executed |
| `order_side` | `buy`, `sell`, or null | Customer perspective; null exactly on no arrival |
| `outcome` | dealer ID, `no_trade`, or null | Winner, outside rejection, or null on no arrival |
| `execution_price` | finite number or null | Winning quote price, otherwise null |
| `quantity` | 0 or 1 | One only when outcome is a dealer ID |

**Mode F — full post-action observability:** Every completed step reveals both
dealers' `joint_action` and `realized_quotes`, including no-arrival and no-trade
steps. These fields become available only after both dealers have chosen.
C confirms this supports its opponent-policy estimator.

Opponent-action counts use the pre-trade `shared_state` on every completed
training step. This is separate from conditional fill-likelihood filtering.
Frozen evaluation does not update either estimator.

C's mathematical outcome 1 maps to `dealer_0`, outcome 2 to `dealer_1`, outcome
0 to `no_trade`. There is no mathematical choice outcome on no arrival: use null,
not the string `none` and not `no_trade`. C's active choice set comes from the
PRE-trade masks: asks for customer buy, bids for customer sell. Include outside
rejections in conditional fill estimation when at least one dealer is available.
Exclude no arrivals and both-disabled opportunities from that likelihood; keep
all periods in arrival-rate counts, including both-disabled opportunities.

## 6. Reward, terminal and diagnostic separation

For each dealer, execution updates cash and inventory at the OLD price. Then
move the reference price, compute marked wealth, penalize pre-liquidation
post-execution inventory, and finally liquidate if h=1:

```text
customer sell: X_prime = X - bid - fee; q_prime = q + 1
customer buy:  X_prime = X + ask - fee; q_prime = q - 1
W_before = X + q*S
W_pre_liquidation = X_prime + q_prime*S_next
reward = W_pre_liquidation - W_before - lambda*q_prime**2 + L(q_prime)
```

L is zero except on the last step. For the illustrative linear cost, terminal
L(q)=-c*abs(q), final cash=W_pre_liquidation+L(q), and final inventory=0.
Fees and L enter once. Do not recompute the penalty on the zero liquidated
inventory. Q bootstrap and planner boundary V_0 are zero at terminal; both
discount the final transition at the same position. The Q update rate alpha
is unrelated to C's choice-model intercept alpha; use distinct configuration names.
C confirms that this single terminal adjustment and `V_0 = 0` match its DP
reward timing; this confirmation does not approve numeric cost parameters.

`audit_last_step()` returns separate cash/wealth/fee/penalty/liquidation records
and simulator truth. It is for A's checks, never agent act/update. In the example
file, only `before`, `joint_action`, and `after` participate in learner calls;
`audit_only`, expected consumer outputs and the fixture wrapper are not forwarded.
This is a data-contract restriction, not a security boundary against arbitrary
code with direct access to environment internals.

Horizon completion is not an external interruption. The runner records aborted
or incomplete runs separately; do not fabricate a terminal transition, liquidate,
or perform an update from a partial event. Mid-episode truncation with a completed
transition needs a separately agreed bootstrap/resume policy; this version rejects
`truncated=true` for integrated learning rather than silently guessing that policy.

## 7. Validation, seeds and error handling

Before step, validate both actions, masks, time and required config values before
any state mutation or random draw. Invalid inputs raise ValueError; before-reset
or after-terminal calls raise RuntimeError. NaN/infinity, invalid inventories and
fractional time are errors; never clip them or silently coerce them to integers.

EnvironmentSeeds has four named integer seeds: `arrival`, `side`, `allocation`,
`price`. AgentSeeds has `exploration_gate`, `exploratory_action`, `greedy_tie_break`.
B's runner derives these from stable run/dealer/phase/purpose labels and records
master-seed lineage, algorithm, library version and derivation. Exact generator
and derivation remain pending B confirmation; no integrated run may substitute
a shared global RNG. Environment episode reset must replay the same actions
under the same complete configuration, seeds and implementation version.
Evaluation uses held-out streams. Seed equality does not imply identical sampled
histories for different policies or swapped dealers.

The JSON values (offsets [1,2,3], H=3, gamma=.95, fee=.05, lambda=.1 and c=.2)
are arithmetic-only examples, not P1-A3 parameter approval. Initial cash is recorded
only in audit fields. Examples include a trade at an inventory boundary and a
terminal no-arrival with liquidation. They are independent scenarios, not consecutive
steps of a single trajectory. Check independently with:

```sh
python -m pytest tests/test_agent_contract_example.py -q
python -m ruff check .
python -m ruff format --check .
```

## 8. Review and integration gate

Role C's feedback, relayed by A, confirms the design items below for contract
version 1.0.0-draft.1. This is a scoped design confirmation, not evidence that
C's implementation has passed integration checks. No GitHub review link was
supplied with the feedback.

The example wrapper records C as `design_confirmed_implementation_pending`
and lists the scope and source in `review_evidence`. These are review metadata,
not learner inputs. B's overall review remains pending, and both top-level and
public-config `approved_for_integration` flags remain false.

| Item | Current status |
| --- | --- |
| Feedback and expected_c_view | C confirms arrival/side/outcome separation, pre-trade shared_state and action_masks, and realized_quotes match its conditional MNL requirements. |
| Rival-action observability | C confirms Mode F: joint_action and realized_quotes are revealed after every completed step. |
| Terminal reward timing | C confirms liquidation enters the final reward once, with planner boundary V_0 = 0. |
| Boundary aliases | C confirms the nine-ID convention and effective side groups in section 4. B confirmation remains pending. |
| Planner signatures and dealer IDs | PR #83 implements reset/act/update. B2 exercises the two dealer identities. |
| Boundary opponent counts | The reference planner aggregates aliases by effective group. The reference suite checks this mapping. |
| Reference-price state reduction | C confirms the reduction under the assumptions in section 3. B confirmation and real-simulator checks remain pending. |
| B consumes the example | `test_a2_examples_both_dealers` passes on the B Mac at `f215fe5`. Formal B review remains separate. |
| C consumes the example | `test_c_planner_consumes_b2_packets_both_seats` and the C example adapter pass on the same Mac. C’s own machine result remains pending. |
| Experimental parameters | Horizon, gamma, fees, inventory penalty and liquidation parameters remain subject to P1-A3 approval. Example numbers are not experimental defaults. |
| Random streams and truncation | Exact seed derivation and any completed-transition truncation policy remain pending. |
| Final integration approval | Pending remaining reviews and executable compatibility checks. approved_for_integration remains false. |

Record approval dates, reviewer links and the version accepted before setting
approved_for_integration=true. Breaking field, identity or mask changes require
a new version and regenerated examples. This revision records scoped review
and clarifies assumptions without changing learner packet fields or arithmetic.

PR #79 was closed without merging. Its simulator draft uses a different result shape,
a single environment RNG and different feedback names. Before reusing it, adapt
these interfaces to A2 and run the real-simulator checks from P2.

No learned policies, production outputs, model estimates or literature claims
are validated by this contract exercise.

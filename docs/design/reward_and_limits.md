# P1-A3: Reward, inventory limits and accounting reference

Issue: [P1-A3 / #29](https://github.com/Zerune0/market-making-learning/issues/29).
Rules version: `p1-a3-accounting-v1`. API: `1.0.0-draft.1`.
Status: **tested candidate for parameter review; not a completed parameter freeze**.

The A2 interface has been merged. C's
[A2 approval](https://github.com/Zerune0/market-making-learning/pull/85#pullrequestreview-5932847654)
supports the reviewed interface; it does not establish acceptance of A3's
experimental parameter values. A requested a concrete proposal while B/C
parameter agreement remains pending. Both configurations therefore retain
`approved_for_integration: false`, also inside `public_config`.

## 1. Sources, deliverables and configuration boundary

This candidate uses upstream revision
`25bf0dda4c6c3d8cf38ffcdf6a541bf7affb877e` and these artifacts:

- [A1 decisions](environment.md), [A2 contract](agent_api.md) and
  [A2 example packets](../examples/step_example.json).
- [B1 Q-learning design](q_learning.md) and
  [learner draft](../../configs/learner_draft.json): gamma is a shared objective;
  final reward includes liquidation once; terminal bootstrap is zero. B1's
  experimental horizon is still unset and its numerical choices remain drafts.
- [C2 planner design](model_planner.md) and
  [reference implementation](planner_reference.py): matching reward timing and
  all-nine-ID boundary convention. C2 labels its example economics illustrative.

The four requested deliverables are `configs/debug.json`, `configs/base.json`,
this document, and `fixtures/accounting_cases.json`. The checker and tests are
supporting evidence, not a real simulator or trained learner.

Both configuration files have the same versioned envelope:

| Section | Consumer / meaning |
| --- | --- |
| `public_config` | The existing A2 whitelist: offsets, bounds, horizon, discount, costs, contract/mask versions and approval flag. This is the only config section passed to a learner. |
| `initial_state` | Environment reset values: reference price and both dealers' cash/inventories. Cash remains audit information. |
| `simulator_private` | True arrival, side, MNL and price-process parameters. Never pass this section or the full envelope to agent act/update/reset. |
| `debug_replay` | Only in debug: explicit actions and forced events for arithmetic replay. These are diagnostic inputs, not information available to a live learner before acting. |
| `parameter_review` | Review status and eventual acceptance evidence. This is not numerical model input. |

No environment loader exists on the reviewed main revision. P2-A1 must consume
this envelope through the A2 reset contract and expose only the public subset.
Historical simulator PR #79 used a different config/fixture format; these files
are not a claim of compatibility with that unmerged implementation.

## 2. Concrete parameter proposals and units

These are explicit review candidates, not null placeholders and not claims of
theoretically optimal choices. Every numerical row below still needs B/C
acceptance. A change must update the affected fixtures and configuration identity.

| Setting | Deterministic debug | Initial experimental base proposal | Units / reason |
| --- | --- | --- | --- |
| Inventory bounds | -2 to +2 | -2 to +2 | Integer asset units; five-level shared inventory state. |
| Quote offsets | [1, 2, 3] | [1, 2, 3] | Currency per asset unit; retains the A1/A2 nine-ID grid. |
| Initial price | 100 | 100 | Currency per asset unit; quote/accounting origin, not a planner state coordinate under the assumptions below. |
| Initial cash / inventories | Both zero | Both zero | Currency / asset units; standalone fixtures also exercise explicitly stated nonzero starting states. |
| Horizon H | 3 | **50, proposed by A** | Periods; debug stays short. The base candidate has 25H = 1,250 decision states per learner, beyond the three-step example. This is not a compute-budget forecast or team-approved horizon. |
| Discount gamma | 0.95 | 0.95 | Dimensionless per period; retains B1/A2's proposed value for both learners. |
| Execution fee f | 0.05 | 0.05 | Currency per executed unit; charged only to the winning dealer and only once. |
| Inventory penalty lambda | 0.1 | 0.1 | Currency per squared inventory unit per period; applies to post-execution, pre-liquidation inventory. |
| Liquidation coefficient c | 0.2 | 0.2 | Currency per inventory unit; L(q) = -c abs(q). |
| Arrival probability | Underlying law 0.8; events forced by replay | 0.8 | Probability per period, separate from conditional execution probability. |
| Customer buy / sell share | Underlying law 0.5 / 0.5; replay forces side | 0.5 / 0.5 | Conditional on an arrival; customer perspective. |
| MNL intercept / sensitivity | 0 / 0.5 | 0 / 0.5 | Intercept dimensionless, sensitivity inverse offset units. A1 proposal for simulator truth; not C's fitted estimates or prior. |
| Outside-option weight | 1 | 1 | Utility normalization; outside option remains available. |
| Price increments | [0], probability [1] | [-1, 0, 1], probabilities [0.25, 0.5, 0.25] | Currency per asset unit; after execution, independent of the order event. |

The debug configuration is deterministic because its complete three-event
sequence is supplied and the checker makes no random draws. A seed alone is
not the definition of this debug mode. In base mode, eventual simulation must
sample the declared laws using A2's separate arrival/side/allocation/price
streams. B still owns the shared seed-derivation implementation and run budgets.

C's fill prior, fit cadence and exploration settings are learner decisions,
not true environment parameters. Do not initialize C from `simulator_private`.
Keep C2's illustrative fill values separate from this proposed environment.

## 3. Event order and common reward

For each period, before reducing time remaining:

1. Release each dealer's A2 observation, including both inventories and h.
2. Collect both actions without revealing the rival's current action. Validate
   both IDs and inventories before any mutation or random draw.
3. Sample arrival and customer side, then choose one active dealer or outside.
   No arrival has `order_side=null, outcome=null`; a rejected arrival has
   `outcome="no_trade"`. One opportunity cannot fill both dealers.
4. Execute at the old reference price S and update the winner's cash/inventory.
5. Move the reference price, including on no-arrival and rejected-arrival steps.
6. Mark pre-liquidation wealth and compute the inventory penalty using q_prime.
7. If h=1, liquidate both dealers and include only the net adjustment L in reward.
8. Reduce h by one and publish A2's result and Mode F post-action feedback.

Write X for cash, q for inventory, and W=X+q*S for marked wealth. A customer
sell means the dealer buys; a customer buy means the dealer sells:

```text
customer sell, winning dealer:
    bid = S - bid_offset
    X_prime = X - bid - f
    q_prime = q + 1
customer buy, winning dealer:
    ask = S + ask_offset
    X_prime = X + ask - f
    q_prime = q - 1
nonwinner or no execution:
    X_prime = X
    q_prime = q

W_before = X + q*S
W_pre_liquidation = X_prime + q_prime*S_next
penalty = lambda*q_prime**2
L = -c*abs(q_prime) if h == 1 else 0
reward = W_pre_liquidation - W_before - penalty + L
```

Fees are already in X_prime and must not be subtracted again from reward.
At terminal, the full closing cash flow is `q_prime*S_next + L`, so:

```text
X_after = X_prime + q_prime*S_next + L
q_after = 0
W_after = X_after
```

The full closing proceeds are not an extra profit: their marked value was
already in W_pre_liquidation. L is the nonpositive cost relative to that mark.
For a short position the closing cash flow is negative. Liquidation uses c;
it does not incur a second copy of execution fee f under this convention.

At nonterminal steps, cash/inventory after the step equal X_prime/q_prime.
Record W_before, X_prime, q_prime, W_pre_liquidation, fee, penalty, L, closing
cash flow, final cash/inventory/wealth and reward separately. The identity is:

`W_after - W_before = reward + penalty`.

## 4. Terminal flags and discount alignment

The A2 field is `terminal`; the issue's `done` and B's logging field `done`
mean that same condition. Do not introduce a second independent terminal flag.
At h=1, the returned state has h=0, both inventories zero, both sides disabled,
no legal actions, `terminal=true`, `truncated=false`, and
`termination_reason="horizon"`.

| Consumer | Nonterminal | Terminal |
| --- | --- | --- |
| Q-learning target | r + gamma * max legal next Q | r; no bootstrap or maximum over an empty mask |
| Planner backup | E[r + gamma V_(h-1)] | E[r], because V_0=0 |
| Liquidation | L=0 | L appears once inside r; no additional terminal reward/value |

Both optimize `sum(t=0..H-1, gamma**t * reward_t)`. The final reward,
including L, is discounted by `gamma**(H-1)`. Gamma discounts future rewards;
lambda charges inventory risk within each reward. They are not interchangeable.
An interrupted run is not horizon completion: retain its failed/aborted status,
and do not fabricate liquidation or a successful terminal update.

## 5. Legal sides, aliases and execution probabilities

| Own q | Bid enabled | Ask enabled | Legal IDs before terminal |
| --- | --- | --- | --- |
| -2 | true | false | 0..8 |
| -1 | true | true | 0..8 |
| 0 | true | true | 0..8 |
| +1 | true | true | 0..8 |
| +2 | false | true | 0..8 |

At terminal the ID list is empty and both sides are false. Keep ID
`3*bid_index + ask_index`. At +2, {0,3,6}, {1,4,7}, {2,5,8} are equivalent
ask groups; at -2, {0,1,2}, {3,4,5}, {6,7,8} are equivalent bid groups.
B keeps distinct Q entries; C aggregates opponent probabilities by effect.

For a customer buy use ask masks/offsets; for a customer sell use bid masks/offsets.
For each dealer let `w_i = exp(alpha - beta*offset_i)` if its side is enabled,
and exactly zero otherwise. Conditional on arrival and side:

```text
P(dealer_i) = w_i / (1 + w_0 + w_1)
P(no_trade) = 1 / (1 + w_0 + w_1)
```

Remove disabled sides before normalization. Never approximate disabling with
a large finite spread or clip inventory after an illegal execution. Both bids
are disabled at (+2,+2), both asks at (-2,-2); outside probability on that side
is then exactly one. Opposing boundaries leave one dealer active on each side.
No-arrival probability is `1-p_arrival`. Multiply the conditional choice row by
arrival and side probabilities for unconditional probabilities.

No arrival is excluded from C's conditional fill likelihood. An outside rejection
is included when at least one dealer is active. Both-disabled opportunities carry
no fill-model information. All periods still count for arrival estimation, and
Mode F reveals joint actions/quotes after every completed step.

## 6. Price state and the proposal to C

The proposed base increments are additive, independent of the order event and
mean zero. Fills depend on offsets, masks on inventories, and fees/penalties/L
do not depend on the absolute price. For a realized outcome:

`reward = executed_offset_minus_fee + q_prime*delta_S - lambda*q_prime**2 + L`.

Thus S cancels, and the price term has conditional expectation zero. Under a
fixed Markov opponent policy depending only on inventories and time, the expected
reward and inventory transition law support omitting S from the planner state.
S remains in observations for quoting and accounting. This answers C2's A4 as
an explicit environment proposal; it does not prove exact best response to an
adapting/history-dependent opponent or certify a price-dependent model.

## 7. Hand calculations and executable evidence

`fixtures/accounting_cases.json` contains 17 literal reference cases with both
dealers' initial states, actions, forced outcomes, expected ledger fields and
plain arithmetic. They are independent scenarios, not one stitched trajectory.
Nonzero starting cash/inventory is explicit; the base reset still starts flat.
Cases using base h=1,2,3 represent late-episode states, not a shortened H=50 run.

Coverage includes both trade directions, no arrival, outside rejection, price
rises/falls while long/short, both boundaries, both-disabled sides, opposing
boundaries, swapped dealer identities, flat termination, and terminal trades
with nonzero fees and nonzero long/short liquidation. Two cases reproduce A2's
accounting numbers under the same economic coefficients.

| Worked case, dealer 0 | Cash before | Cash after execution | q_prime | W_pre | Penalty | L | Closing cash flow | Final cash | Reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Buy at 99, nonterminal, S=100 | 0 | -99.05 | +1 | 0.95 | 0.1 | 0 | 0 | -99.05 | 0.85 |
| Same buy on final step | 0 | -99.05 | +1 | 0.95 | 0.1 | -0.2 | +99.8 | 0.75 | 0.65 |
| Sell at 101 on final step | 0 | 100.95 | -1 | 0.95 | 0.1 | -0.2 | -100.2 | 0.75 | 0.65 |

For the last two rows, final inventory is zero and final wealth equals final
cash. In the first row, final wealth remains 0.95 because inventory remains +1.
The table does not equate negative cash with loss or a long holding with profit.

The deterministic debug sequence buys one unit, then has two no-arrival steps
at S=100. Dealer 0 rewards are `[0.85, -0.1, -0.3]`; final cash is 0.75 and
inventory zero. Its discounted return is
`0.85 + 0.95*(-0.1) + 0.95**2*(-0.3) = 0.48425`.
The final -0.3 includes the last penalty -0.1 and L=-0.2 once.

From the repository root:

```sh
python scripts/check_accounting_fixtures.py --output results/validation/p1_a3_accounting_check.json
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

The standalone checker requires only Python's standard library. It calculates
the ledger independently with decimal arithmetic and compares against the
literal expected numbers, using absolute tolerance 1e-10 and no relative
tolerance. Discrete inventories and terminal flags are exact. Tests separately
compare every fixture reward with C2's `realized_reward`, exercise every
inventory/action pair's normalized masked choice probabilities, reject forced
illegal fills and verify replay/discounting and reference-price shifts.

Measured validation on Python 3.13.5: all 17 cases and debug replay pass;
44 repository tests pass; Ruff lint/format checks pass. C's default agent rejects
both unapproved configs, while its explicit fixture mode accepts their public
subsets. This is fixture and reference-code evidence, not an executed real
simulator, Q-learning run, all-pairing smoke test, training reproduction or formal
correctness proof. B2's separate API alignment remains an integration dependency.

## 8. Exact proposal identity and acceptance still needed

The checker prints a SHA-256 parameter fingerprint. It hashes sorted compact
JSON of schema/rules version, execution mode, initial state, private laws,
public config (excluding its approval flag), and debug replay when present.
Review metadata and approval flags are excluded so adding review evidence does
not change the numerical proposal's identity.

| File | Parameter fingerprint |
| --- | --- |
| configs/debug.json | `f3ae0127a84aaff4584471355f03f2eda7c4bdd29670775a30272ce1fd7a7a64` |
| configs/base.json | `6f5ea26c9142db3488750ac9440f80685b7c154b72c3eb058c2d80132058fe59` |

| Acceptance item | Owner | Evidence / status |
| --- | --- | --- |
| Prepare concrete configs, event order, masks and hand-worked cases | A | Delivered here; checks above performed. |
| Accept the same H, gamma, lambda, fee, liquidation convention/cost and parameter fingerprints | B | Pending explicit acceptance. A2 merge alone is insufficient. |
| Accept those same settings and price-process assumptions in the planner | C | Pending explicit parameter acceptance. Earlier interface approval is recorded separately. |
| Choose learner priors, exploration/seed details and experiment budgets | B/C with A review | Outside this numerical environment proposal; do not infer settings from simulator truth. |
| Run actual simulator/learner compatibility checks | A/B/C, later integration tasks | Pending; no runnable simulator on the reviewed main revision. |

B and C should name the accepted configuration fingerprint and common horizon,
gamma, lambda and liquidation convention in their review. If values change,
update configs and affected literal expectations, rerun targeted checks, and
request acceptance of the changed identity. Record approval links before
promoting a configuration. **Do not close A3 as fully accepted or authorize
production while those parameter acceptance rows remain pending.**

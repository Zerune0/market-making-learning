# P1-A3: Reward, inventory limits and accounting reference

Issue: [P1-A3 / #29](https://github.com/Zerune0/market-making-learning/issues/29).
Rules version: `p1-a3-accounting-v1`. API: `1.0.0-draft.1`.
Status: **v2 environment parameters accepted by B and C; integration checks passed**.

The A2 interface has been merged. C's
[A2 approval](https://github.com/Zerune0/market-making-learning/pull/85#pullrequestreview-5932847654)
supports the reviewed interface; it does not establish acceptance of A3's
experimental parameter values. B explicitly accepted the v2 settings and exact
fingerprints in [issue #29](https://github.com/Zerune0/market-making-learning/issues/29#issuecomment-7971434324).
Role A (`anirudhdusi08-ui`) confirmed on 2026-12-22 that C accepted the same v2
proposal. C's decision is recorded as `accepted_v2_via_role_A`: this is a
user-relayed approval, without a direct C comment URL or a C-machine test result.
Both configurations now set `approved_for_integration: true`, also inside
`public_config`. This approves the shared environment settings, not production
experiment admission or separate learner settings.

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

The original reviewed revision had no environment loader. P2-A1 now implements
this envelope in `src/qd2/env.py` and exposes only the public subset to agents;
see [the release checks](../validation/p2_a1_simulator.md). Historical PR #79
was closed unmerged; this implementation follows the merged A2/B2 contracts.

## 2. Accepted initial parameters and units

These are concrete initial settings accepted by B and C, not claims of
theoretically optimal choices. The acceptance evidence is recorded in section 8
and both config envelopes. A numerical change must update affected fixtures and
configuration identity and be reviewed again.

| Setting | Deterministic debug | Accepted initial experimental base | Units / reason |
| --- | --- | --- | --- |
| Inventory bounds | -2 to +2 | -2 to +2 | Integer asset units; five-level shared inventory state. |
| Quote offsets | [1, 2, 3] | [1, 2, 3] | Currency per asset unit; retains the A1/A2 nine-ID grid. |
| Initial price | 100 | 100 | Currency per asset unit; quote/accounting origin, not a planner state coordinate under the assumptions below. |
| Initial cash / inventories | Both zero | Both zero | Currency / asset units; standalone fixtures also exercise explicitly stated nonzero starting states. |
| Horizon H | 3 | **50** | Periods; debug stays short. The base setting has 25H = 1,250 decision states per learner, beyond the three-step example. This is not a compute-budget forecast. |
| Discount gamma | 0.95 | 0.95 | Dimensionless per period; shared value for both learners. |
| Execution fee f | 0.05 | 0.05 | Currency per executed unit; charged only to the winning dealer and only once. |
| Inventory penalty lambda | 0.1 | 0.1 | Currency per squared inventory unit per period; applies to post-execution, pre-liquidation inventory. |
| Liquidation coefficient c | 0.2 | 0.2 | Currency per inventory unit; L(q) = -c abs(q). |
| Arrival probability | Underlying law 0.8; events forced by replay | 0.8 | Probability per period, separate from conditional execution probability. |
| Customer buy / sell share | Underlying law 0.5 / 0.5; replay forces side | 0.5 / 0.5 | Conditional on an arrival; customer perspective. |
| MNL intercept / sensitivity | 0 / 0.5 | **0 / 1.0** | Intercept dimensionless, sensitivity inverse offset units. Exact diagnostic below motivates higher base sensitivity. Debug retains its accounting law; neither is C's fitted estimate or prior. |
| Outside-option weight | 1 | 1 | Utility normalization; outside option remains available. |
| Price increments | [0], probability [1] | [-1, 0, 1], probabilities [0.25, 0.5, 0.25] | Currency per asset unit; after execution, independent of the order event. |

The debug configuration is deterministic because its complete three-event
sequence is supplied and the checker makes no random draws. A seed alone is
not the definition of this debug mode. In base mode, the simulator samples the declared laws using A2's separate arrival/side/allocation/price
streams. B still owns the shared seed-derivation implementation and run budgets.

C's fill prior, fit cadence and exploration settings are learner decisions,
not true environment parameters. Do not initialize C from `simulator_private`.
Keep C2's illustrative fill values separate from these accepted environment settings.

### 2.1 Exact oracle policy and headroom diagnostic

The original base sensitivity 0.5 gives a weak quote-width comparison on this
grid. **Accepted base v2 uses sensitivity 1.0**, with every other economic parameter
unchanged. Debug v2 retains 0.5 because forced arithmetic does not measure
fill-model learning. Both configurations now have recorded parameter acceptance.

[The diagnostic](../../scripts/oracle_headroom.py) independently enumerates all
25 inventory pairs, all nine own IDs, and both dealers' possible fills, outside
rejection and no arrival. It performs exact finite-horizon backward induction
for every h=1..50. Rival inventory evolves even when our dealer does not trade.
It integrates the independent zero-mean price move analytically, uses the same
gamma, fees, penalty, masks and single terminal cost, and sets V_0=0. There is
no approximate best-response iteration, sampled trajectory or fitted parameter.
The oracle receives truth only as an explicitly labeled diagnostic.

Three fixed, nonlearning opponents are evaluated: uniform over the nine legal
IDs (aliases aggregate at boundaries), always 3/3, and always 2/2. Each respects
disabled sides. This is an optimal dynamic response **against the specified
fixed Markov opponent**, not a dynamic competitive equilibrium or a best response
to an adapting learner. No production-matrix or parameter-search expansion is
authorized by this small two-setting design check.

Starting at q_self=q_rival=0, H=50, define V* as optimal expected discounted
penalized reward and Vwide as the return from always choosing ID 8 (3/3), against
the same opponent. Values have currency units per episode per dealer.

| Sensitivity | Fixed rival | Flat optimal bid/ask | V* | Vwide | (V*-Vwide)/V* | (V*-Vwide)/Vwide |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | Uniform legal IDs | 3/3 | 4.169463321 | 3.609078700 | 13.440% | 15.527% |
| 0.5 | Always 3/3 | 3/3 | 4.596718972 | 4.001990002 | 12.938% | 14.861% |
| 0.5 | Always 2/2 | 3/3 | 4.210270619 | 3.644588999 | 13.436% | 15.521% |
| 1.0 | Uniform legal IDs | 2/2 | 1.907931527 | 0.867823425 | 54.515% | 119.853% |
| 1.0 | Always 3/3 | 2/2 | 2.114874325 | 0.957906996 | 54.706% | 120.781% |
| 1.0 | Always 2/2 | 2/2 | 1.964370955 | 0.891292634 | 54.627% | 120.396% |

The first percentage is the fraction of oracle value missed by always quoting
widest; the second is the uplift relative to that baseline. These denominators
explain the approximate 13%/55% observation. The flat quote shown is optimal for
**every tested h=1..50 and rival inventory -2..2**, for each listed opponent; this
does not assert a result for arbitrary horizons or opponent policies.

The wider gap is not all a benefit of learning inventory control: at sensitivity
1.0, a fixed 2/2 quote already improves on fixed 3/3. We therefore also evaluate
all nine constant policies, choosing the best once at the start of an episode.
Against the uniform rival at H=50, the best constant is 2/2, with value
1.047436693. Its gap to the oracle is 0.860494834, or **45.101% of oracle value**.
For the other two rivals that fraction is 43.735% and 44.763%. At sensitivity
0.5, 3/3 is already the best constant policy for all three rivals at H=50.

The H=50 policy at rival inventory zero is the same across the three rivals:

| Own inventory | Optimal offsets at sensitivity 0.5 | Optimal offsets at sensitivity 1.0 |
| --- | --- | --- |
| -2 | bid 1, ask disabled | bid 1, ask disabled |
| -1 | 2/3 | 1/3 |
| 0 | 3/3 | 2/2 |
| +1 | 3/2 | 3/1 |
| +2 | bid disabled, ask 1 | bid disabled, ask 1 |

This supports 1.0 as a more informative initial design: flat quotes have an
interior optimum and inventory changes the preferred quotes. It does **not**
establish that C learns accurately, that parameters are identifiable from a
finite sample, or that either learner outperforms the other. Absolute oracle
value is lower at 1.0 because fills are less frequent; a larger percentage gap
alone is not a claim of a better economic outcome. Exploration, fit diagnostics
and learning performance still need their planned empirical checks.

Saved evidence: [p1_a3_oracle_headroom.json](../../results/validation/p1_a3_oracle_headroom.json).
It records all assumptions and parameter identities, the full-horizon summary,
and readable policy/value samples at h=1,2,3,5,10,25,50. All intermediate horizons
are computed; tests compare every state/action value with C2's independent
NumPy planner, and separately compare all nine constant-policy evaluations.
There is no Monte Carlo uncertainty; comparisons use absolute tolerance 1e-10
and ties within 1e-12. These numerical checks are not a formal correctness proof.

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
8. Reduce h by one and publish A2's result, including joint actions and realized
   quotes in post-action feedback on every completed step.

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
no fill-model information. All periods still count for arrival estimation.
Both dealers observe joint actions and realized quotes after every completed
step, including no-arrival steps; neither sees the current rival action before
choosing its own action. This uses A2's existing feedback fields.

## 6. Price state and planner assumptions

The accepted base increments are additive, independent of the order event and
mean zero. Fills depend on offsets, masks on inventories, and fees/penalties/L
do not depend on the absolute price. For a realized outcome:

`reward = executed_offset_minus_fee + q_prime*delta_S - lambda*q_prime**2 + L`.

Thus S cancels, and the price term has conditional expectation zero. Under a
fixed Markov opponent policy depending only on inventories and time, the expected
reward and inventory transition law support omitting S from the planner state.
S remains in observations for quoting and accounting. This answers C2's A4 as
the accepted environment assumptions; it does not prove exact best response to an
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

The three-step deterministic debug replay keeps S=100 and exercises both ledgers:

1. Dealer 0 buys at 99: cash -99.05, q=+1, reward 0.85; dealer 1 remains flat.
2. Dealer 1 sells at 103: cash 102.95, q=-1, wealth 2.95 and reward 2.85.
   Dealer 0 receives the holding penalty -0.1 without a fill.
3. No arrival; both receive reward -0.3, comprising holding penalty -0.1 and
   liquidation adjustment -0.2 exactly once. Closing cash flows are +99.8 for
   dealer 0 and -100.2 for dealer 1; both final inventories are zero.

Dealer 0 rewards `[0.85, -0.1, -0.3]` give final cash 0.75 and discounted return
`0.85 + 0.95*(-0.1) + 0.95**2*(-0.3) = 0.48425`.
Dealer 1 rewards `[0, 2.85, -0.3]` give final cash 2.75 and discounted return
`0 + 0.95*2.85 + 0.95**2*(-0.3) = 2.43675`.

From the repository root:

```sh
python -S scripts/check_accounting_fixtures.py --output results/validation/p1_a3_accounting_check.json
python -S scripts/oracle_headroom.py --output results/validation/p1_a3_oracle_headroom.json
python -m pip install -r requirements.txt
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

The standalone accounting checker and oracle diagnostic require only Python's
standard library; `-S` runs them without site packages. The **test suite requires
NumPy and pytest**: it imports C2's `docs/design/planner_reference.py`, which
imports NumPy. [requirements.txt](../../requirements.txt) declares
`numpy==2.5.4` and `pytest==9.2.0`.
[CI](../../.github/workflows/python-ci.yml) installs that requirements file and
runs `pip check` before formatting, linting and pytest. No dependency change is
needed; NumPy is already installed by that CI step.

The accounting checker calculates
the ledger independently with decimal arithmetic and compares against the
literal expected numbers, using absolute tolerance 1e-10 and no relative
tolerance. Discrete inventories and terminal flags are exact. Tests separately
compare every fixture reward with C2's `realized_reward`, exercise every
inventory/action pair's normalized masked choice probabilities, reject forced
illegal fills and verify replay/discounting and reference-price shifts.

Original P1-A3 checks on Python 3.13.5: all 17 cases and debug replay pass;
54 repository tests pass; Ruff lint/format checks pass. C's default agent rejects
both unapproved configs, while its explicit fixture mode accepts their public
subsets. This is fixture and exact fixed-opponent reference-code evidence, not an executed real
simulator, Q-learning run, all-pairing smoke test, training reproduction or formal
correctness proof. B2 fixture compatibility was checked at `f215fe5`. These are historical
pre-acceptance results. The current A3 acceptance check passes all 137 repository
tests, plus 8 separate C reference tests. The actual accepted configs run through
B's stubs and C's default planner without an unapproved-fixture override; explicit
unapproved copies still fail. The real simulator completes the accepted H=3
replay and H=50 sampled demonstration. See
[acceptance evidence](../../results/validation/p1_a3_acceptance.json) and
[P2-A1 integration details](../validation/p2_a1_simulator.md).

## 8. Exact proposal identity and recorded acceptance

The checker prints a SHA-256 parameter fingerprint. It hashes sorted compact
JSON of schema/rules version, execution mode, initial state, private laws,
public config (excluding its approval flag), and debug replay when present.
Review metadata and approval flags are excluded so adding review evidence does
not change the numerical proposal's identity.

Each parameter fingerprint covers its configuration, **not fixture expectations**.
The checker now also hashes the complete parsed `fixtures/accounting_cases.json`
(including expected numbers, tolerances and replay expectations). A combined
proposal fingerprint hashes the config-path-to-parameter-fingerprint mapping
plus that fixture fingerprint. Editing an expected number therefore changes
the combined identity even if the configs do not change. JSON whitespace and
object key order do not affect these hashes. Because the fixture hash includes
the entire fixture document, even a fixture metadata edit changes that hash.
Implementation and diagnostic-output versions are tracked separately by the
Git commit; the saved oracle diagnostic also records its script's SHA-256.

| File | Parameter fingerprint |
| --- | --- |
| configs/debug.json (v2) | `d499a98cdbec998cbc945ffda9f98d4c035cdbbc32dc323171783371d6f67ea5` |
| configs/base.json (v2) | `e633484e62042631bc1c6ac7b05cffc8af1889ce8363eb0ebd2c6d38d82460f5` |

Fixture fingerprint: `a157c019d4ae108fd18b703ef4d1a21060d9c23c34eebd8ddce859dcc55559a1`.
Combined proposal fingerprint: `78810659ca33eacdb826a19e7787c60eb6d78ab240b31a3099297fef88632922`.

| Acceptance item | Owner | Evidence / status |
| --- | --- | --- |
| Prepare concrete configs, event order, masks and hand-worked cases | A | Delivered here; checks above performed. |
| Accept the same H, gamma, lambda, fee, liquidation convention/cost and parameter fingerprints | B | [Explicit v2 acceptance](https://github.com/Zerune0/market-making-learning/issues/29#issuecomment-7971434324), corroborated by [B's cross-check](https://github.com/Zerune0/market-making-learning/issues/29#issuecomment-7971499748). Recorded in both config envelopes; numerical fingerprints are unchanged. |
| Accept those same settings and price-process assumptions in the planner | C | Accepted v2, relayed by A on 2026-12-22. Both configs record C as `sgp131-eng`, source `user_relay`, and the same base/debug/combined fingerprints. No direct C comment URL or C-machine execution is claimed. |
| Choose learner priors, exploration/seed details and experiment budgets | B/C with A review | Outside this numerical environment proposal; do not infer settings from simulator truth. |
| Run actual simulator/learner compatibility checks | A/B/C | P2-A1 checks the simulator against B's real stubs and C's reference packets on A's machine. This does not establish Q-learning integration or C's own machine result. See the release checks. |

B's cross-check message is evidence of B's work. C's acceptance is supported by
A's separate confirmation, recorded with its provenance in both config envelopes.
The actual accepted public configs now pass the default B stub and C reference
interfaces; the simulator also runs both full episodes without a fixture override.
The rejection tests use explicitly unapproved copies and remain independent of
the accepted-path checks. Arbitrary forced events still require diagnostic opt-in.
These checks do not assert a production-ready learned policy.

Adding acceptance changes review/status metadata and approval flags, not the
four numerical/fixture identities above. The fixture file remains byte-identical,
including its historical pre-acceptance metadata, because the entire parsed file
is part of the accepted fingerprint. Current acceptance is authoritative in the
config envelopes and this evidence record, not a rewritten historical fixture.

The B3 draft manifest hashes the entire envelope, so it is regenerated for this
acceptance update. All 180 run IDs, seeds, settings and draft statuses remain
unchanged; no production runs are inferred from this refresh. The existing B3
example keeps its original metadata/data and original full saved-settings hash.
Its compatibility check excludes only later review/status/approval annotations
and compares every numerical field. Original P2-A1 review-mode traces and their
release record also remain unchanged at commit `505e0ae`; their earlier pending
status is historical. New accepted-path evidence is recorded separately.

A change to a numerical value or fixture expectation requires targeted checks
and acceptance of the new identity. Parameter acceptance is complete for this
v2 proposal. Teammate PR review, C's own-machine replay, real learner integration
and production admission remain separate tasks; none is certified by this sign-off.

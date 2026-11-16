# Environment design — P1-A1

Status: proposed design for review, not an approved experimental configuration.
Related issue: https://github.com/Zerune0/market-making-learning/issues/4
Author role: A. B interface review and C accounting review are pending.

## Scope and symbols

Two dealers quote simultaneously for one asset. At most one unit customer order
can execute in each period. Inventories are public and restricted to
{-2, -1, 0, 1, 2}. There is an outside option, so an arrival need not execute.

| Symbol | Meaning | Units |
| --- | --- | --- |
| X_i | Dealer i cash | currency |
| q_i | Dealer i inventory | asset units |
| S | Reference price | currency per asset unit |
| W_i = X_i + q_i S | Marked wealth | currency |
| f | Identical fee per executed unit | currency |
| lambda | Quadratic inventory penalty coefficient per period | currency per squared inventory unit |
| gamma | Common discount factor | dimensionless |
| h | Periods remaining before action | periods |
| L(q) <= 0 | Terminal liquidation cost relative to marked wealth | currency |

Cash, marked wealth, trading profit and penalized reward are distinct. Report
wealth changes and inventory penalties separately. Negative cash can finance
inventory and is not by itself a trading loss.

## Period sequence

```text
Observe public state at S, h
  -> both dealers independently submit quotes
  -> validate both actions and apply inventory-side restrictions
  -> sample customer arrival and customer side
  -> select one dealer or the outside option
  -> update execution cash and inventory
  -> move the reference price to S_next
  -> calculate marked wealth and inventory penalty
  -> if h = 1, liquidate and include its net cost once
  -> reduce h by one and release permitted feedback
```

Neither act call may see the other dealer's current action. Collect both actions
before exposing outcomes or mutating the state. The price moves even on a
no-trade period under the proposed event order; its distribution remains a team
decision. At h = 0, no further action or step is permitted.

## Observations and proposed action encoding

Use stable player order (dealer 0, dealer 1) for inventories, rewards and actions.
The proposed tabular state is (q_0, q_1, h). The public observation also supplies
S for quote construction and each dealer's identity. Omitting S from the tabular
state requires translation-invariant price increments, fills depending on
offsets rather than absolute prices, and compatible rewards/liquidation. If
these assumptions fail, add the relevant price state; do not silently merge
states with different transition laws.

Let d_0 < d_1 < d_2 be the three offsets; numeric values are not yet approved.
Propose action ID = 3 * bid_index + ask_index:

| Action ID | Bid offset | Ask offset |
| --- | --- | --- |
| 0 | d_0 | d_0 |
| 1 | d_0 | d_1 |
| 2 | d_0 | d_2 |
| 3 | d_1 | d_0 |
| 4 | d_1 | d_1 |
| 5 | d_1 | d_2 |
| 6 | d_2 | d_0 |
| 7 | d_2 | d_1 |
| 8 | d_2 | d_2 |

An enabled bid is S minus its offset; an enabled ask is S plus its offset.
At q = +2 the bid is disabled; at q = -2 the ask is disabled. Both sides
are enabled at q = -1, 0, 1. Disabled sides never participate in customer
choice and cannot execute. Remove them before normalizing choice probabilities,
retaining the outside option. A disabled quote is not a zero-price quote.

Proposed boundary encoding retains the nine IDs and ignores the disabled-side
offset, leaving economically equivalent actions. B/C must confirm this or agree
on canonical IDs in P1-A2 before implementation. Out-of-range action IDs and
malformed joint actions should raise an error before any state mutation.

Proposed public post-step feedback: submitted joint action IDs (after both
decisions), customer arrival/side, execution winner or no winner, execution
price/quantity, next public observation, per-dealer rewards and terminal flag.
This disclosure supports opponent-action estimation and needs B/C confirmation.
No-arrival and outside-option rejection remain distinct logged outcomes.
True fill probabilities, hidden model parameters, random-generator state and
oracle values belong only in separate audit diagnostics, never learner inputs.
P1-A2 will fix exact field names and act/update signatures.

## Ledger and reward

For the winning dealer, with unit execution price p:

| Customer action | Dealer action | Cash after execution | Inventory after execution |
| --- | --- | --- | --- |
| Buys | Sells at ask p | X + p - f | q - 1 |
| Sells | Buys at bid p | X - p - f | q + 1 |
| No arrival or rejects quotes | No execution | X | q |

The nonwinning dealer has no execution cash or inventory change. Both dealers
can still experience wealth changes from price movement and inventory penalties.
Fees enter cash once; do not subtract them again from the wealth-based reward.

Write X_prime and q_prime for values after execution and before liquidation:

```text
W_before = X + q*S
W_pre_liquidation = X_prime + q_prime*S_next
penalty = lambda*q_prime^2
reward = W_pre_liquidation - W_before - penalty
```

On the last step only, add L(q_prime) to this same reward. After liquidation,
cash is X_prime + q_prime*S_next + L(q_prime), inventory is zero and marked
wealth equals cash. Log pre- and post-liquidation values separately. Compute
the penalty on q_prime, not on the zero inventory after liquidation.
L is the net cost, not the entire cash proceeds from closing the position.

Use done=true, zero Q bootstrap and planner boundary V_0=0. There is no second
terminal reward or terminal value charging L again. Both learners optimize
sum from t=0 to H-1 of gamma^t * reward_t, including terminal costs at H-1.

## Independent worked example

This is arithmetic with debug assumptions, not an experimental setting:
S stays at 100, fees are zero, initial cash and inventory are zero, and both
listed executions are forced for illustration.

| Event | Cash | Inventory | Marked wealth | Wealth change | Reward before terminal cost |
| --- | --- | --- | --- | --- | --- |
| Initial | 0 | 0 | 0 | — | — |
| Customer sells to dealer at bid 99 | -99 | 1 | -99 + 100 = 1 | 1 | 1 - lambda |
| Customer buys from dealer at ask 101 | 2 | 0 | 2 | 1 | 1 |

The round-trip wealth gain is 2 only because both trades occurred at the stated
prices. Its discounted return is (1 - lambda) + gamma, assuming L(0)=0.
Spread alone does not guarantee a fill or a round trip.

If the first trade is instead the final step and L(1)=-c for c>=0, liquidation
converts cash -99 and one unit into cash 1-c and zero units. Final reward is
1-lambda-c. If a subsequent nonterminal no-trade period moves S from 100 to
102 while holding that unit, wealth rises from 1 to 3 and reward is 2-lambda.
These cases separate price exposure, execution profit and inventory cost.

## Unresolved parameter decisions

For P1-A1, the goal is to make proposals and unresolved decisions visible; these
items do not all need to be finalized for this first draft. Every numeric value
below is a debug proposal, not an agreed experimental setting or an optimal
choice. The proposals reflect the unapproved
[debug configuration in simulator PR #79](https://github.com/anirudhdusi08-ui/market-making-learning/blob/d718e8015b03666d4f875d5df891d1764ee5b456/configs/debug.json).
The fixed-price, zero-fee worked example above is a separate arithmetic example.

Confirmation roles: **A** = anirudhdusi08-ui (environment/accounting), **B** =
Zerune0 (Q-learning/experiments), **C** = sgp131-eng (model/planning/analysis).
The responsibility column identifies who must confirm each proposal; it does
not record an approval that has already occurred.

| Parameter | Current proposal | Agreed or pending? | Responsible for confirming |
| --- | --- | --- | --- |
| Quote offsets | Three offsets [1, 2, 3] currency per asset unit on each side; bid = S - offset, ask = S + offset; nine combinations. | Pending — debug grid only; experimental grid not frozen. | A proposes the grid/units; B and C confirm action encoding and suitability. |
| Arrival probability | P(one customer arrival in a period) = 0.8; P(no arrival) = 0.2. An arrival can still select the outside option. | Pending — not an estimated real-market arrival rate. | A confirms the arrival rule with B and C. |
| Customer-side probabilities | Conditional on arrival, P(customer buys) = 0.5 and P(customer sells) = 0.5. These are customer-side, not dealer-side, directions. | Pending — symmetric debug proposal. | A confirms side/sign conventions; B and C confirm the shared sampling assumptions. |
| Price increments | After execution or no-trade, draw delta S from [-1, 0, +1] currency per asset unit with probabilities [0.25, 0.5, 0.25], independently of the order event. | Pending — law, timing and sufficiency of the state require review. | A leads; B and C confirm state representation and transition compatibility. |
| Horizon H | 3 periods for the short debug rollout; the worked round-trip demo uses 2. Main-experiment horizon remains undecided. | Pending — no production horizon is proposed as agreed. | A, B and C jointly confirm the common horizon; B checks execution budget. |
| Discount gamma | 0.95 per period for both learners; terminal reward receives the same discount position. | Pending — common objective required, numeric value unapproved. | A, B and C jointly confirm; B checks Q updates and C checks planner discounting. |
| Inventory penalty lambda | 0.1 currency per squared inventory unit per period; subtract lambda * q_prime^2 using post-execution, pre-liquidation inventory. | Pending — coefficient unapproved; do not infer it from the zero-penalty worked demo. | A verifies timing/units; B and C confirm the identical objective and coefficient. |
| Liquidation cost | c = 0.2 currency per inventory unit; net adjustment L(q_prime) = -c * abs(q_prime), included once in the final reward. | Pending — linear cost function and coefficient require confirmation. | A verifies cash/wealth reconciliation; B and C confirm terminal handling and the cost choice. |

### Other decisions retained for review

| Decision | Current proposal | Agreed or pending? | Responsible for confirming |
| --- | --- | --- | --- |
| Execution fee | 0.05 currency per executed unit, identical for dealers; the worked arithmetic example separately uses zero. | Pending — debug fee only. | A leads; B and C confirm. |
| Dealer/outside-option choice law | Enabled-dealer weight exp(-0.5 * relevant_offset), outside weight 1; normalize after disabling prohibited sides and select at most one winner. Equal weights imply equal selection probabilities. | Pending — debug choice family and sensitivity, not an approved fitted model. | A and C propose/confirm the model; B reviews the execution interface. |
| Boundary action aliases versus canonical mask | Retain all nine action IDs and ignore the disabled-side offset, as described above. | Pending — explicit B/C interface review required. | A, B and C. |
| Public post-trade disclosure and field names | Reveal realized joint quotes and customer/execution outcomes after simultaneous decisions; exclude hidden simulator truth from learner packets. | Pending — exact shared contract belongs in P1-A2. | A defines the packet; B and C confirm their data needs. |

Record each eventual confirmation with its issue/PR reference and date; until
then, keep the row pending. P1-A2 resolves the shared interface, and P1-A3 records
approved parameter values in separate debug/base configurations with independent
fixtures. Listing these decisions completes the decision-table portion of
P1-A1 without claiming that the settings are frozen. This draft does not
authorize production runs.

## Review and validation limits

B should verify that the observations and action encoding support the Q learner;
C should independently reproduce the ledger and confirm transition requirements.
Both reviews and parameter approval remain pending. This document provides no
simulator test result, benchmark number, empirical finding or correctness proof.

Static no-inventory Nash, static joint-profit maximization and dynamic best
response to a fixed opponent are different benchmarks. A static Nash is not an
equilibrium certificate for the dynamic inventory game. A profitable deviation
is not proof of collusion.

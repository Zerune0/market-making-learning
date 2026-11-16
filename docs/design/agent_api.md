# Debug environment contract v0.1

Related: upstream issues #5, #28 and #29. This is an executable proposal, not
B/C approval or a frozen research configuration. The upstream main branch had
no learner stubs, agreed configuration or interface artifacts when inspected.
The demo therefore supplies local fixed-quote stubs, not B's actual learner.

## Run it

From the repository root with Python 3.13:

```sh
python scripts/demo_environment.py --worked
python scripts/demo_environment.py --seed 42
python scripts/demo_environment.py --enumerate
python -m unittest discover -s tests -p test_market_environment.py -v
```

Use `python3` if that is the name of your Python 3.13 interpreter. The new
simulator and these checks use only the standard library. Repository-wide
pytest and Ruff checks still require the team's installed dependencies.

The worked demo forces a buy at 99 and a sale at 101 with reference price 100,
zero fees/penalty and horizon two. Dealer 0 cash goes 0 -> -99 -> 2; inventory
goes 0 -> 1 -> 0; wealth goes 0 -> 1 -> 2. These are selected debugging events,
not evidence of expected profit. Other parameters remain those of debug.json.

Each output line is JSON with `learner` and `audit_only` objects. Only `learner`
is passed to the stubs. `--enumerate` instead prints probability-weighted oracle
outcomes at the initial state without executing any transition.

## Entry points

```python
config = load_config("configs/debug.json")
environment = MarketEnvironment()
observation = environment.reset(seed=42, config=config)
actions = tuple(agent.act(observation) for agent in agents)
result = environment.step(actions)
for agent, action in zip(agents, actions):
    agent.update(observation, action, result)
```

Import these symbols from `qd2.env`; reusable code is under `src/qd2` as issue
#5 requests. No existing `qfc_research` module is replaced. The demo configures
its import path; other runners should include `src` in their module path.

| Function | Inputs and output |
| --- | --- |
| load_config(path) | Strict JSON fields -> validated immutable Config; missing/extra fields fail |
| reset(seed, config) | Integer seed plus explicit Config -> Observation; resets RNG, state and audit |
| legal_sides(observation, dealer) | Dealer 0 or 1 -> (bid_enabled, ask_enabled) |
| legal_actions(observation, dealer) | Tuple of allowed action IDs; empty after terminal |
| step(joint_action) | Two integer IDs in dealer order -> immutable StepResult |
| enumerate_transitions(joint_action) | Audit-only tuple of Transition(probability, result, audit); no mutation/RNG draw |
| step_forced(joint_action, side=..., winner=..., price_move=...) | Audit-only fixture hook; rejects impossible outcomes |
| audit() | Last completed transition's independent audit packet; raises before any step |

The sample stub provides reset(), act(observation) and update(before, action,
result). Assign dealer identity at agent construction; collect both actions
before step or either update. Never give an agent the environment, Config,
audit packet or oracle output. Python object separation is an interface
discipline, not a security boundary against arbitrary malicious Python code.

## Learner-facing fields

Tuple position always denotes dealer 0 then dealer 1. JSON serializes tuples as
arrays. Observation and result dataclasses are frozen and contain immutable fields.

| Field | Type | Meaning / units |
| --- | --- | --- |
| Observation.inventories | pair of int | Public inventory in asset units |
| Observation.time_remaining | int | Periods before the next action; zero at episode end |
| Observation.reference_price | float | Currency per unit |
| StepResult.observation | Observation | State after this transition, including liquidation if terminal |
| StepResult.rewards | pair of float | Undiscounted per-period penalized wealth changes, currency |
| StepResult.done | bool | Terminal; bootstrap must be zero |
| StepResult.feedback | Feedback | Public information revealed only after joint actions |
| Feedback.joint_action | pair of int | Realized action IDs |
| Feedback.quotes | two (bid, ask) pairs | Currency per unit; disabled quotes are None |
| Feedback.event | str | trade, no_arrival, or outside |
| Feedback.customer_side | str or None | buy/sell from customer viewpoint; None on no arrival |
| Feedback.winner | int or None | Executing dealer; None when no execution |
| Feedback.execution_price | float or None | Actual execution price |
| Feedback.quantity | int | One for execution, zero otherwise |

No current opponent action or simulator probability appears in Observation.
Post-step joint quotes and customer outcomes are shared equally with both
agents, consistent with C's requested fit data. Config true fill parameters and
price probabilities are never embedded in learner packets. Gamma is an agreed
learner objective parameter; it does not scale the environment's period reward.
Do not pass the entire private Config merely to communicate gamma.

## Action and execution rules

Action `3 * bid_index + ask_index` uses three ascending offsets on each side.
Quotes are S-offset_bid and S+offset_ask. At q=+2 disable the bid; at q=-2 disable
the ask. All nine IDs remain accepted before terminal, with the disabled offset
ignored. This deliberate boundary alias convention awaits B/C review. A side
mask is not a zero-price quote. Invalid action inputs fail before state changes
or RNG consumption. Calls before reset or after terminal fail explicitly.

The debug fill law is a provisional multinomial choice model: enabled dealer
weight is exp(-fill_sensitivity * relevant_offset); outside weight is positive.
Normalize after removing disabled sides. If neither dealer has an enabled side,
the arrival selects the outside option with probability one. Customer buy/sell
is sampled only after arrival, and at most one dealer executes. This simple
family is a development choice inspired by issue #20, not an approved fitted
model or an empirical claim. Price moves are independent discrete increments
drawn after execution, including no-trade steps. Quotes use the old price.

All debug numeric values are explicitly in configs/debug.json. The status must
be debug_unapproved. There is intentionally no claimed approved configs/base.json.

## Accounting and terminal convention

Customer sell: dealer cash decreases by bid+fee and inventory increases by one.
Customer buy: dealer cash increases by ask-fee and inventory decreases by one.
Nonwinners pay no execution fee. All dealers experience the subsequent price
move and penalty on their own post-execution inventory, even on no-trade steps.

Let q_prime and X_prime denote post-execution, pre-liquidation state:

```text
W_before = X + q*S
W_pre = X_prime + q_prime*S_next
penalty = inventory_penalty * q_prime**2
L = -liquidation_cost * abs(q_prime) on the final step, otherwise 0
reward = W_pre - W_before - penalty + L
terminal cash = W_pre + L; terminal inventory = 0
```

Fees already affect cash. Do not subtract them again. L excludes full liquidation
proceeds and is charged once, within the last reward. Learners use zero terminal
bootstrap; planner boundary is V_0=0. Discount reward_t at gamma**t, including the
final transition. The audit records cash before/after execution/after liquidation,
pre/post wealth, pre-liquidation inventory, fees, penalties and L separately.

The internal environment is translation invariant for these debug laws, so a
tabular state (q0,q1,time_remaining) suffices for its dynamics. An opponent policy
conditioned on additional history or absolute price needs additional state for
an exact fixed-opponent oracle. No dynamic equilibrium or benchmark is certified.

## Remaining handoff decisions

B/C must review field names, boundary aliases, public disclosure, gamma, horizon,
fee, penalty, liquidation, fill law and price process. All parameter values are
debug proposals. Issue #29's approved fixtures and #44's real stubs are not
available; this draft cannot claim compatibility with unprovided artifacts.
Transition enumeration shares the execution ledger with sampling, so agreement
between those methods alone is not independent accounting validation. The
separately hand-calculated fixture numbers supply that check.

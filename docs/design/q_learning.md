# Tabular Q-learning design — P1-B1 / Issue #12

[Run the P3-B1 learner and inspect a checkpoint](../experiments/q_learning.md). The original P1-B1 design follows.

Draft for review against [A2 §4](agent_api.md#4-actions-side-masks-and-aliases) and the B2 fixture. The shared interface and numerical parameters still require final approval.
Sources: [Issue #12](https://github.com/Zerune0/market-making-learning/issues/12), [P1-A1 / #4](https://github.com/Zerune0/market-making-learning/issues/4), and repository README. The old partial `design/q_learning.md` is superseded by this file. This delivery specifies behavior and configuration; it does not implement a learner or add policy learning to the initial stub.

## 1. Observation and state key

Before simultaneous quoting, use `state_key(obs) = (int(q_self_inventory), int(q_opponent_inventory), int(time_remaining))`, after validating that inputs are integers in range (do not silently truncate). Own inventory is first for either dealer. Inventories are public under the study assumption. The rival's current quote/action is unavailable and must never enter the pre-action key. Post-trade feedback cannot leak into that period's action selection.

Draft inventories: {-2,-1,0,1,2}. Remaining periods: t in {1,...,H}; t=0 is terminal, with no action selection. Example: (1,-2,3) means own inventory +1, rival inventory -2 and three periods remaining. The environment returns updated inventories and t-1 after one transition, including a no-trade transition. Reject invalid states rather than clipping them.

Use a dictionary `Q[(q_self_inventory,q_opponent_inventory,time_remaining)][action_id]` with nine entries per state, initialized to 0.0. Equivalent dense layout is `(5,5,H+1,9)`, indexed by `(q_self+2,q_opponent+2,t,id)`; the t=0 slice is never bootstrapped or updated as a decision state. There are 25H nonterminal state keys and 225H unmasked entries. Maintain the legal mask separately; do not encode forbidden entries as learnable zero-valued actions.

A must confirm the observable interface, horizon and translation invariance of reference-price dynamics. If absolute price or other omitted information is needed for a Markov state, revise this key jointly before implementation. Learning against another adapting learner is nonstationary; ordinary stationary Q-learning convergence is not assumed.

## 2. Nine joint bid/ask actions and inventory restrictions

Proposed stable enumeration: `id = 3 * bid_index + ask_index`, with each index in {0,1,2}. Let the ordered offset grid be `(d0,d1,d2)`. Proposed quote convention is bid=S-d_bid and ask=S+d_ask; actual numeric offsets and units remain null in the config until A/B/C confirm them.

| ID | bid_index | ask_index | Bid | Ask |
|---|---|---|---|---|
| 0 | 0 | 0 | S-d0 | S+d0 |
| 1 | 0 | 1 | S-d0 | S+d1 |
| 2 | 0 | 2 | S-d0 | S+d2 |
| 3 | 1 | 0 | S-d1 | S+d0 |
| 4 | 1 | 1 | S-d1 | S+d1 |
| 5 | 1 | 2 | S-d1 | S+d2 |
| 6 | 2 | 0 | S-d2 | S+d0 |
| 7 | 2 | 1 | S-d2 | S+d1 |
| 8 | 2 | 2 | S-d2 | S+d2 |

A customer sell fills our bid and increases inventory by one; a customer buy fills our ask and decreases inventory by one. With at most one unit customer order per period, the following restrictions apply to the learner's own inventory (the rival applies them to its own inventory):

| Own q | Required execution restriction | Draft legal ID mask |
|---|---|---|
| -1,0,1 | Both sides may execute | IDs 0–8, assuming all grid quotes otherwise valid |
| +2 | Bid must not execute; ask may execute | IDs 0–8 under A2 draft |
| -2 | Ask must not execute; bid may execute | IDs 0–8 under A2 draft |
| terminal t=0 | No quoting | Empty mask; no selection or maximum |

A wider quote cannot enforce the inventory bound. Under `side-disable-nine-ids-draft.1` the environment disables execution on the restricted side and keeps every submitted ID. At +2 the active ask groups are {0,3,6}, {1,4,7}, {2,5,8}. At -2 the active bid groups are {0,1,2}, {3,4,5}, {6,7,8}. Keep nine distinct Q entries and update only the submitted ID. Uniform exploration assigns each effective group probability 1/3. Record ID and effective-group coverage separately. The B2 fixture uses this convention. Integrated training still requires team review.

The environment supplies a deterministic legal mask for each state under the approved contract. Validate that selected actions are legal. An empty mask at a nonterminal state is a contract error, not an instruction to use action 0 or return a zero maximum. Use the same mask for random exploration, greedy ties and next-state maximization. Log current and next masks or a versioned reproducible mask specification.

## 3. Reward and one-entry Q update

Let `r` be the environment-supplied reward: change in marked wealth minus the agreed quadratic inventory penalty. Fees enter cash once. Under P1-A3, the final transition reward already includes the nonpositive net liquidation adjustment once relative to marked wealth. B must not subtract liquidation again or add a separate terminal value. A owns exact event order, inventory-penalty timing, liquidation and reward parameters; C must use the same objective and terminal boundary V_0=0.

For nonterminal transitions:

`target = r + gamma * max(Q[s_next][b] for b in legal(s_next))`

`Q[s][a] <- Q[s][a] + alpha * (target - Q[s][a])`

For terminal transitions:

`target = r`

`Q[s][a] <- Q[s][a] + alpha * (r - Q[s][a])`

Only the selected old-state entry `Q[s][a]` changes. Other actions at s and every other state, including s_next, are unchanged. Read the next maximum before writing. Increment the training visit count `N[s,a]` once per actual training transition. Alpha is the update rate; gamma discounts future reward; epsilon controls action exploration and is not a learning rate.

Independent hand calculations, both starting from old Q=2:

- Nonterminal: alpha=0.5, r=1, gamma=0.9, legal next maximum=3. Target=1+0.9*3=3.7; TD error=1.7; new Q=2+0.5*1.7=**2.85**.
- Terminal: same old Q, alpha and reward. Target=1; TD error=-1; new Q=2+0.5*(-1)=**1.5**. Gamma and next Q do not enter. This is a separate example, not an update starting from 2.85.

A forbidden next action with Q=100 cannot enter the maximum of 3. At terminal, never compute a maximum over an empty mask. True horizon termination uses zero bootstrap; an external time-limit truncation or interrupted run must be distinguished and handled under a separately approved contract, not silently labeled terminal.

## 4. Epsilon-greedy and independent randomness

Use separately seeded RNG streams for each dealer's exploration gate, exploratory action and greedy tie breaking. Environment arrival/side/price/allocation randomness has separate streams. Evaluation uses separate streams from training. Derive child streams deterministically from a recorded master seed and stable numeric labels (run, dealer, phase, purpose); do not use process-randomized language hashes or a shared global RNG. Record the generator algorithm/library version and seed derivation. Same seed reproduces a run under the same implementation; it does not imply two policies consume identical environment histories.

```text
select_action(s, mode):
    L = sorted(legal_ids(s))
    assert time_remaining > 0 and len(L) > 0
    epsilon = configured_schedule(training_decision_index) if mode == TRAIN else 0
    explore = gate_rng.uniform() < epsilon if mode == TRAIN else false
    if explore:
        a = action_rng.uniform_choice(L)
    else:
        best = max(Q[s][b] for b in L)
        ties = [b for b in L if Q[s][b] == best]
        a = tie_rng.uniform_choice(ties)
    return a, explore, epsilon
```

The exploration flag identifies the random branch even if it selects a greedy action. Greedy ties are sampled uniformly over sorted legal IDs, reproducibly; they do not count as epsilon exploration. Draft tie tolerance is exactly zero; any floating-point tolerance change needs a versioned rule. Frozen evaluation may still have stochastic greedy ties, with recorded evaluation seeds.

Proposed two intensities for team approval: low epsilon linearly decreases 0.10→0.01; high epsilon 0.30→0.05. For each dealer's global training decision count n, use `epsilon(n)=start+(end-start)*min(n/D,1)`, n starts at zero and D is the approved decay duration, provisionally 80% of that dealer's total training decisions. Do not reset per episode; keep the floor afterward. Budget, H and D are unresolved. Match schedules and interaction/tuning budgets with C, while measuring actual coverage rather than claiming equal visitation.

Draft Q initialization=0.0; alpha=0.1; gamma=0.95. Proposed tuning ranges: alpha {0.05,0.1,0.2}, epsilon starts {0.1,0.2,0.3}, floors {0.01,0.05}, decay fractions {0.5,0.8,1.0}. Gamma {0.9,0.95,1.0} is a shared objective decision, not an algorithm-specific tuning advantage. Compare constant versus visit-decaying alpha only in a predeclared optional tuning study; the base draft uses constant alpha and makes no convergence guarantee. These are proposals, not approved experimental settings. Keep tuning seeds separate from final held-out evaluation seeds.

## 5. Training, freezing and evaluation

Training enables Q updates and the approved epsilon schedule. In paired learning, both dealers can adapt, so record both policies' modes and checkpoints. The initial stub should expose state/action/config contracts and fixed examples only, with policy learning disabled.

Before evaluation, save a Q snapshot with training visits, config, code revision, action/mask contract version, seed lineage and completed training budget. Freeze both agents for the main evaluation: epsilon=0 and no Q, alpha schedule, training visit or estimator updates. C freezes its estimator/planner inputs under the same protocol. Record evaluation visitation in separate counters. Use held-out environment seeds and report distribution/uncertainty across independent training seeds, not only the best run. Define evaluation episode count, checkpoint selection and budgets before experiments; they remain pending. A unilateral best-response diagnostic is a separate labeled experiment, not frozen main evaluation. Evaluation must not change the saved training table.

## 6. Visits, coverage and logs

Per transition record: run/episode/dealer/step, training or evaluation mode, pre-action state, current legal IDs, selected action ID, exploration flag, actual epsilon, reward, next state, next legal IDs, terminal flag and termination reason; training visit counts before/after; alpha, gamma, old Q, target, TD error and new Q (null update fields in evaluation). Include code/config/mask versions, seed IDs and checkpoint identity in run metadata. Log after the transition while retaining the pre-action snapshot.

Maintain separate training `N(s)` and `N(s,a)` and evaluation counters; report zero, low-count and frequently visited legal pairs, counts by time and boundary, and exploration versus greedy decisions. Coverage numerator is the number of legal decision pairs visited at least once. Its denominator is the approved reachable legal state-action universe, excluding t=0 and forbidden actions. If reachability is unknown, label a structural upper-bound denominator explicitly (225H before masks), and also report conditional coverage on visited states. Do not report visited-state coverage as global coverage. For the draft above, the effective upper bound is 165H (15 interior inventory pairs × 9 and 10 boundary pairs × 3 per period). Keep its numerator and denominator separate from the 225H ID count.

Save episode reward, marked profit, volume, spread and inventory-risk summaries using A/C's shared definitions. Separate training/exploration outcomes from frozen evaluation, and preserve failed/interrupted run status. This design specifies logging fields, not experimental evidence.

## 7. Decisions requiring review

| Decision | Owner / review | Current status |
|---|---|---|
| Observations, Markov sufficiency, H, time convention | A; B/C review | Pending |
| Offset values, units, ID order, boundary side-disable/ID masks and duplicate actions | A/B/C | A2 draft encoded for review. Integration pending |
| Reward event order, fees, lambda, liquidation and terminal/truncation semantics | A; B/C review | Pending P1-A3 contract |
| Shared gamma, training/evaluation interaction and tuning budgets | A/B/C | Draft suggestions only |
| Alpha, epsilon schedules, Q init, RNG implementation and seed manifest | B; A/C review | Proposed above |
| Frozen evaluation protocol, held-out seeds, count/coverage thresholds and log schema | B/C; A review | Pending |

`configs/learner_draft.json` is a design skeleton, not an executable approved run configuration. Null means unresolved, never an implicit default. Consumers must refuse integrated training while required decisions are null or interface approval is false. This document does not approve A's environment or C's planner.

## 8. Issue #12 evidence checklist

| Issue item | Evidence in this delivery | Review status |
|---|---|---|
| Step 1: both inventories, time, nine IDs, masks, table layout | Sections 1–2; JSON state/actions | A2 draft masks and groups specified. Confirmation pending |
| Step 2: legal maximum, terminal zero, liquidation once, one entry | Section 3 | Written; A review pending |
| Step 3: 2.85 and 1.5 | Section 3 independent calculations | Arithmetic verified locally |
| Step 4: independent RNGs, legal exploration, ties, two intensities/init/ranges | Section 4; JSON learning/exploration/randomness | Proposals awaiting team approval |
| Step 5: transition logs and visits, initial stub without learning | Sections 5–6; JSON modes/logging | Implemented in [P3-B1](../experiments/q_learning.md) with the original stub unchanged |
| Required artifact paths | This file and configs/learner_draft.json | Local files delivered |
| Acceptance: A can independently calculate updates | Section 3 | Examples supplied; no claim A has reviewed |
| Acceptance: legal maximization, time and separate modes | Sections 1, 3–5 | Present; interface finalization pending |

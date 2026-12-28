# P3-C2: Estimated-transition planner with a state-conditioned opponent model

Issue: [P3-C2 / #64](https://github.com/Zerune0/market-making-learning/issues/64).
Inputs: [P3-C1](https://github.com/Zerune0/market-making-learning/issues/22) fill estimator, [P2-C1](https://github.com/Zerune0/market-making-learning/issues/21) and [P2-C3](https://github.com/Zerune0/market-making-learning/issues/63) checked planner, [P1-A3](https://github.com/Zerune0/market-making-learning/issues/29) masks and rewards, [P3-A1](https://github.com/Zerune0/market-making-learning/issues/7) fixed opponents and audit, [P3-B1](https://github.com/Zerune0/market-making-learning/issues/14) Q learner (exploration parity).
Code: `src/qd2/agents/model_based.py`. Demo: `python scripts/demo_model_based.py` (about 5 s). Evidence: [model_based_demo.json](../../results/validation/model_based_demo.json), [known_vs_estimated_values.csv](../../results/validation/known_vs_estimated_values.csv), [transition_normalization.csv](../../results/validation/transition_normalization.csv). Tests: `tests/test_model_based.py`.

**Command for A** (runs the agent through the P3-A1 fixtures and information audit):
```
python scripts/check_agent_integration.py --agent qd2.agents.model_based:ModelBasedAgent --agent-kwargs '{"start": 0.1, "end": 0.01, "decay_decisions": 1000}'
```
Result on the current `main`: **42 passed, 0 failed** (7 scenarios × 3 opponents × both seats).

## 1. What the agent does

`ModelBasedAgent` receives only `public_config` and the learner-facing `StepResult`, the same inputs as B's Q learner. It holds no simulator, benchmark or private-parameter object, and a test checks its source.

| Step | How |
| --- | --- |
| Fills | `FillEstimator` (P3-C1): masked MNL with an outside option, fitted from fills **and** nonfills; Beta(1,1) arrival rate and buy share; refit every 25 decisions and at each episode end; reviewed fallback ladder |
| Opponent | `OpponentModel`: counts the rival's realized action at the **pre-trade** public state (q_self, q_opp, time_remaining), by effective action |
| Transitions | For each own id, outcome and next-state probabilities are averaged over the rival's **predicted distribution** at that state, never its unseen current action. One fill moves one dealer's inventory by one |
| Values | Backward induction with the public γ and horizon, $V_0 = 0$. The reward at h = 1 contains the single liquidation adjustment; no terminal value is added. $E[\Delta S] = 0$ is assumed (P1-C3 §8.1) |
| Acting | Greedy on Q with uniform tie-breaks over exact maxima; ε-greedy in training (§4) |

**Prior decision from P1-C3, checked:**
- The fill prior is the public-grid prior (α 0, β = log 2 / offset range), never simulator values.
- The buy share is estimated, not fixed at 0.5.
- The fallback ladder is the reviewed one (accepted → last accepted → prior).

The intercept-only fallback proposed in P3-C1 §5 is **not** adopted here. It changes the reviewed ladder and needs an A/B decision first.

## 2. Opponent model and sparse cells

The rival's actions are counted by effective id: at the rival's bounds, ids that differ only on its disabled side count as one. Sparse cells borrow from coarser ones (P1-C2 §2):

$(q_\text{self}, q_\text{opp}, h) \;\rightarrow\; (q_\text{self}, q_\text{opp}) \;\rightarrow\; q_\text{opp} \;\rightarrow\;$ uniform over the rival's effective ids,

each step with prior strength κ·|effective ids| (κ = 0.5, so 4.5 inside the bounds and 1.5 at them). With no data a cell is uniform. With many observations its own counts dominate. A cell never visited at one time step inherits the same inventories' pattern from other time steps. Counts decay by ζ = 0.99 at each training episode end. Tests cover each of these cases.

The rival's distribution **depends on the state**. Against A's fixed-narrow opponent (always id 0), after 80 training episodes the predicted probability of id 0 at the flat start is 0.999996. An unconditional histogram would hide state dependence that a learning rival will have.

## 3. Correctness checks

**The planning path equals the checked known-model planner** when given true inputs. With the true fill law and a known opponent, the agent's recursion reproduces `qd2.planning.solve` (P2-C1, checked in P2-C2 and P2-C3):

| Config | Opponent | Max abs Q difference (printed by the demo) |
| --- | --- | --- |
| debug | id 0 / id 4 / uniform | 4.4e-16 / 3.3e-16 / 5.6e-16 |
| base | id 0 / id 4 / uniform | 2.4e-15 / 2.9e-15 / 5.6e-15 |

All six pass the 1e-12 tolerance recorded in the JSON. The exact differences are rounding noise whose last digits vary by platform, so the evidence files store only the tolerance check and the demo prints the values. The uniform case spreads nine-id probabilities over the rival's effective ids at its bounds, so it also checks alias handling. **Any gap in §5 is therefore estimation error, not a planning bug.**

**Transition rows.** At the fitted parameters after 80 episodes, all 11,250 rows (50 time steps × 25 states × 9 ids) sum to 1 within the 1e-12 tolerance; the largest deviation the demo prints is 4.4e-16. `transition_normalization.csv` records the check and the masked-outcome count for each time step. Each row is checked before outcomes that land in the same next state are merged. At +2 a dealer cannot buy and at −2 it cannot sell, and those outcomes have exactly zero probability for **both** dealers at every time step. As a sensitivity check, the raw outcome tensor has 405 nonzero own-buy outcomes at +1 (5 rival inventories × 9 × 9 ids), so the zero count at the bound is not an artifact of the check. Tests repeat this for random fitted parameters and opponent counts, and check that aliases have identical rows and values.

**Last step.** $Q_1$ equals the expected final reward including the single liquidation, with no bootstrap. At +2 with no fill, the h = 1 reward is $-\lambda\cdot4 - c\cdot2$ against $-\lambda\cdot4$ earlier.

## 4. Exploration parity with the Q learner

The agent uses B's `QLearningAgent` rule exactly (protocol.md):
- linear ε in the per-dealer training decision index
- the `exploration_gate` and `exploratory_action` streams
- uniform over legal ids on the random branch
- uniform over exact maxima on the greedy branch
- no exploration when frozen

With identical seeds and observations, the two agents made **identical ε values, explore decisions and random actions on 200 of 200 decisions** in the demo, 15 of which explored. A test repeats this over 300 decisions.

## 5. Learning run and known versus estimated values

The agent trains against A's fixed-narrow opponent (id 0) through B's runner on A's simulator (base config, H = 50, ε 0.30 → 0.05 over 80% of training decisions). The value comparison uses the true law **only to score** the agent:
- **believed value** $\hat V$: what the agent's plan predicts
- **true value of the learned policy** $V^{\hat\pi}$: its greedy policy evaluated under the true law and opponent
- **best-response value** $V^*$
- **prediction gap** $\hat V - V^{\hat\pi}$ and **planning loss** $V^* - V^{\hat\pi} \ge 0$

| Training episodes | Fit | Fitted (α, β) (true 0, 1) | Max planning loss | Max \|prediction gap\| | Replans |
| --- | --- | --- | --- | --- | --- |
| 5 | accepted | (0.022, 1.185) | 0.0353 | 0.627 | 11 |
| 20 | accepted | (0.056, 1.146) | 0.0207 | 0.423 | 41 |
| 80 | accepted | (−0.084, 0.907) | 0.0013 | 0.140 | 161 |

Maxima are over all states and h = 1…50. At the flat start (q = 0, 0) and h = 50:

| Training episodes | $\hat V$ | $V^{\hat\pi}$ | $V^*$ | Prediction gap | Planning loss |
| --- | --- | --- | --- | --- | --- |
| 5 | 1.273 | 1.657 | 1.659 | −0.384 | 0.0017 |
| 20 | 1.343 | 1.658 | 1.659 | −0.315 | 0.0009 |
| 80 | 1.793 | 1.659 | 1.659 | +0.134 | 0.00002 |

The policy becomes near-optimal much sooner than the value estimate becomes accurate. After 5 episodes the agent misjudges its own value by 0.38 but loses only 0.0017 by acting on its plan. **Prediction error and decision error must be reported separately.** Low decision loss does not mean the model is well estimated. The full table (5 horizons × 25 states × 3 training lengths) is in `known_vs_estimated_values.csv`.

## 6. Short case: one row and one Bellman sum

The agent after 80 episodes, at state (q_self, q_opp, h) = (0, 0, 2). The fitted parameters are α −0.084, β 0.907, p 0.809, buy share 0.498. The predicted rival action is id 0 with probability 0.999978 and each other effective id 0.000003. The chosen id is 4 (bid 2 / ask 2):

| Outcome | Next (q_self, q_opp) | p | r | $V_1$(next) | p·(r + 0.95·V) |
| --- | --- | --- | --- | --- | --- |
| own sells | (−1, 0) | 0.039649 | +1.85 | −0.1343 | +0.068291 |
| rival sells | (0, −1) | 0.098212 | 0 | +0.1315 | +0.012265 |
| own buys | (+1, 0) | 0.040019 | +1.85 | −0.1348 | +0.068910 |
| rival buys | (0, +1) | 0.099127 | 0 | +0.1315 | +0.012379 |
| no fill | (0, 0) | 0.722993 | 0 | +0.1315 | +0.090287 |
| **Sum** | | **1.000000** | | | **0.252132** = agent's $Q_2$ |

A fill earns spread 2 − fee 0.05 − penalty 0.1·1² = 1.85. There's no liquidation at h = 2.

## 7. Caching, checkpoints and frozen evaluation

- **Cache key:** the exact (α, β, p, ρ) used plus a SHA-256 digest of the whole opponent tensor. The plan is rebuilt only when that key changes, and replans happen only after a refit or an episode end (P1-C2). A test changes the opponent model at a state unrelated to the agent's own inventory and confirms the cache is rebuilt, which is the issue's common mistake. One replan (opponent tensor plus 50-step recursion) takes about 2.2 ms here.
- **Checkpoints:** `snapshot()`/`restore()` hold the agent RNG streams, the P3-C1 estimator checkpoint (validated) and the opponent counts, all strict JSON. A checkpoint from another dealer or with different settings is rejected and the agent is unchanged.
- **Frozen evaluation:** 20 episodes from a saved model leave the model byte-for-byte unchanged. There's no exploration and no updates.

## 8. Limits

- The learning evidence uses one fixed opponent (id 0). Against a learning rival the opponent model is a stationary approximation by design (P1-C3 §8.1). Its decay ζ is the only adaptation.
- Rung 3 keeps the full prior (see P3-C1 §5). This matters only when every observed quote uses a single offset.
- Settings (κ, ζ, K_fit, ε schedule) are the draft values from `configs/model_planner_draft.json` and the protocol. They are not tuned.

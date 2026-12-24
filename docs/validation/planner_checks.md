# P2-C2: Oracle checks against independent arithmetic and Monte Carlo

Issue: [P2-C2 / #62](https://github.com/Zerune0/market-making-learning/issues/62).
Inputs: [P2-C1](https://github.com/Zerune0/market-making-learning/issues/21) oracle (`src/qd2/planning.py`), [P2-A1](https://github.com/Zerune0/market-making-learning/issues/5) simulator (`src/qd2/env.py`), [P2-B1](https://github.com/Zerune0/market-making-learning/issues/13) runner (`src/qd2/runner.py`).
Evidence: [oracle_mc_checks.csv](../../results/validation/oracle_mc_checks.csv), produced by `python scripts/check_oracle_mc.py` (about 2 minutes).

## Reproduction

Run `python scripts/check_oracle_mc.py` to regenerate the validation CSV
with 2,000 episodes per start. For a quick check, run
`python scripts/check_oracle_mc.py --episodes 400`. This writes
`results/local/oracle_mc_checks_400.csv` and leaves the validation CSV intact.
Other sample sizes also default to a local file named by episode count.
Use `--output` to choose another destination. Only 2,000 episodes per start
can write to the validation CSV. Estimating a standard error requires at
least two episodes per start.

## Result

| Check | Scope | Tolerance | Outcome |
| --- | --- | --- | --- |
| Short-horizon arithmetic | 180 action values: debug and base configs × 5 inventory pairs × h ∈ {1, 2} × 9 ids | abs. diff ≤ 1e-12 | **Pass**, max abs. diff 3.3e-16 |
| Monte Carlo | Base config, H = 50, 5 starting pairs × 2000 episodes | \|z\| ≤ 3 standard errors | **Pass**, max \|z\| = 0.81 |

No discrepancy was found, so there is no failing state/action example to send to A or B.

## Setup

- **Opponent:** fixed id 4 (bid 2 / ask 2) in every state. The oracle plays `dealer_0`.
- **Inventory pairs (q_self, q_opp):** (0, 0), (−2, +2), (+2, −2), (+2, +2), (−1, +1). Both opposite-boundary pairs are included, and so is a same-boundary pair, where both dealers have the same side disabled.
- **Quantity compared:** the discounted penalized return $\sum_{t=0}^{H-1}\gamma^t r_t$ with A3's reward (spread − fee + $q'\Delta S$ − $\lambda q'^2$, with liquidation $-c\lvert q'\rvert$ only in the last period). This is the quantity the oracle optimizes. Raw cash profit is **not** comparable (see below).

## 1. Independent short-horizon arithmetic

`independent_q` in `scripts/check_oracle_mc.py` writes out the seven outcome branches for one period: for each customer side, me, the opponent or the outside option wins, plus no arrival. It computes their probabilities directly from the MNL weights with masks, and their rewards from the A3 formula. It imports nothing from `planning.py` except `solve`, whose values it checks, and a test enforces that. At h = 2 it uses its own V₁ (the maximum of its own h = 1 values).

It shares no code with the oracle. It does share the written model (A3 rules and the MNL law), so it catches implementation errors, not specification errors. Specification errors are what the Monte Carlo check covers, because it runs A's simulator.

**Worked example** (debug law, id 4 vs id 4, h = 1, at the opposite boundary (+2, −2)). My bid and the opponent's ask are disabled. With $w=e^{-0.5\cdot 2}$, a buying customer chooses between my ask and the outside option, $P = 0.8\cdot 0.5\cdot w/(1+w) = 0.10758$. If I sell, $r = 2 - 0.05 - 0.1\cdot 1 - 0.2\cdot 1 = 1.65$. Otherwise I hold +2: $r = -0.1\cdot 4 - 0.2\cdot 2 = -0.8$. $Q_1 = 0.10758\cdot 1.65 + 0.89242\cdot(-0.8) = -0.53644$, equal to the oracle to 1e-12 (`test_hand_value_at_opposite_boundaries`).

Base config, h = 2, id 4 (selected rows):

| (q_self, q_opp) | Oracle Q₂ | Independent Q₂ |
| --- | --- | --- |
| (0, 0) | 0.270432 | 0.270432 |
| (−2, +2) | −0.880695 | −0.880695 |
| (+2, −2) | −0.880695 | −0.880695 |
| (+2, +2) | −0.907056 | −0.907056 |
| (−1, +1) | −0.063513 | −0.063513 |

All 180 rows are in the CSV (`check = arithmetic`).

## 2. Monte Carlo against A's simulator

`dealer_0` plays the oracle's greedy table through B's runner in `frozen_evaluation` mode against `FixedAgent(4)`. Each episode uses its own environment seed streams (master seed 20261224, run id `p2c2-mc-<q_self>-<q_opp>`). The runner computes each reward from A's ledger and checks it against the change in marked wealth, so this check does not reuse any C reward code.

| Start (q_self, q_opp) | Oracle $V_{50}$ | MC mean ± SE (n = 2000) | z |
| --- | --- | --- | --- |
| (0, 0) | 1.9644 | 1.9631 ± 0.0439 | −0.03 |
| (−2, +2) | −0.8896 | −0.8120 ± 0.0958 | +0.81 |
| (+2, −2) | −0.8896 | −0.8762 ± 0.0964 | +0.14 |
| (+2, +2) | −1.1227 | −1.1057 ± 0.0960 | +0.18 |
| (−1, +1) | 1.3205 | 1.3360 ± 0.0582 | +0.27 |

SE is the sample standard deviation of the 2000 discounted returns divided by √2000. All five means are within one standard error of the oracle. With five tests at the 3-SE limit, the chance of a false alarm is about 1.3%.

The two opposite-boundary starts have identical oracle values. Under A3's symmetric law (buy share 0.5, symmetric price moves) the problem is a mirror image, which is a further consistency check on masks and signs.

## Why raw profit is not comparable

From the same 2000 episodes at (0, 0):

| Quantity | Mean ± SE |
| --- | --- |
| Oracle $V_{50}(0,0)$ | 1.9644 |
| Discounted penalized return | 1.9631 ± 0.0439 |
| Undiscounted reward sum | 4.6514 ± 0.1186 |
| Raw cash profit (no penalty, no discount) | 7.7060 ± 0.1175 |

Comparing raw profit with the oracle would show a gap of about 49 standard errors. That gap reflects a different objective, not a wrong oracle.

## How a discrepancy would be isolated

Had a check failed, the order would be:
1. **Transition mass:** branch probabilities per (state, joint action) against `enumerate_transitions`. P2-C1 already matches these to about 1e-15.
2. **Reward timing:** whether the reward uses post-execution inventory.
3. **Terminal adjustment:** liquidation only at h = 1, with $V_0=0$.
4. **Masks:** aliases at the bounds.
5. **Discount:** γ applied per step from t = 0.

None of these was needed.

## Limits

- The Monte Carlo check covers one fixed opponent (id 4) and one horizon (base, H = 50). Other opponents use the same code path.
- The arithmetic check is independent of the oracle's code but not of the written model. Agreement with A's simulator in the Monte Carlo check is the check on the model itself.
- P2-A2 payoff tables and the P2-A3 timing report were not used. The issue lists them as supplementary or later.

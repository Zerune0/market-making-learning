"""P3-C2 demonstration: estimated-transition planner on five inventory levels.

    python scripts/demo_model_based.py

Writes results/validation/model_based_demo.json,
results/validation/known_vs_estimated_values.csv and
results/validation/transition_normalization.csv.

Parts:
1. Planning path check. With the true fill law and a known fixed opponent,
   the agent's fitted-transition recursion must equal the checked P2-C1
   known-model values. Any later gap is therefore estimation, not recursion.
2. Learning run. The model-based agent trains with B's runner on A's simulator
   (base config) against a fixed opponent, using estimated parameters only.
3. Short case. At one five-level state: the opponent prediction, one own-action
   outcome row and the Bellman sum, printed term by term.
4. Known versus estimated. For every state at several horizons: the value the
   agent believes, the true value of its greedy policy, and the best-response
   value. Prediction gap and planning loss are reported separately.
5. Transition rows. Every (state, own id) row at every h sums to one, at the
   fitted parameters.
6. Frozen evaluation from a saved model, and exploration parity with B's
   Q learner.

**Diagnostic only:** parts 1, 4 and 5 read the true law (simulator_private)
and qd2.planning to *score* the agent. The agent itself never receives them.
"""

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.agents.baselines import FixedAgent  # noqa: E402
from qd2.agents.model_based import (  # noqa: E402
    CANON,
    NEXT,
    NID,
    OUTCOMES,
    QS,
    ModelBasedAgent,
    backward,
    load_planner_config,
    marginal,
    outcome_tensor,
    reward_table,
    transition_rows,
)
from qd2.agents.q_learning import QLearningAgent  # noqa: E402
from qd2.env import MarketEnvironment  # noqa: E402
from qd2.planning import solve  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402

SEED = 20261228
OPPONENT_ID = 0  # A's P3-A1 "fixed_narrow": quote 1/1 in every state
SCHEDULE = {"start": 0.3, "end": 0.05}  # protocol high-epsilon candidate
TRAIN_EPISODES = (5, 20, 80)
HORIZONS_REPORTED = (1, 2, 3, 10, 50)
TOL = 1e-12  # tolerance for exact-arithmetic checks
BASE = json.loads((ROOT / "configs/base.json").read_text(encoding="utf-8"))
DEBUG = json.loads((ROOT / "configs/debug.json").read_text(encoding="utf-8"))


def r6(x):
    return round(float(x), 6)


def true_fill(envelope):
    pr = envelope["simulator_private"]
    return {
        "alpha": pr["fill_intercept"] - math.log(pr["outside_weight"]),
        "beta": pr["fill_sensitivity"],
        "p_arrival": pr["arrival_probability"],
        "p_buy": pr["customer_buy_probability"],
    }


def opponent_tensor(dist, horizon):
    """Constant opponent: a nine-id distribution aggregated onto effective ids."""
    pi = np.zeros((5, NID))
    for j in range(5):
        for a in range(NID):
            pi[j, CANON[j, a]] += dist[a]
    return np.broadcast_to(pi[None, None], (horizon + 1, 5, 5, NID)).copy()


def evaluate(public_config, fill, pi, Q_policy):
    """True value of the greedy policy implied by Q_policy (smallest id on ties)."""
    H, g = public_config["horizon"], public_config["gamma"]
    T, R = outcome_tensor(public_config, fill), reward_table(public_config)
    V = np.zeros((H + 1, 5, 5))
    for h in range(1, H + 1):
        P = marginal(T, pi[h])
        Vn = V[h - 1][NEXT[..., 0], NEXT[..., 1]]
        r = R[1 if h == 1 else 0]
        q = np.einsum("ijko,ijko->ijk", P, r[:, None] + g * Vn[:, :, None, :])
        a = Q_policy[h].argmax(-1)
        V[h] = np.take_along_axis(q, a[..., None], axis=2)[..., 0]
    return V


# ----------------------------------------------------------------- part 1
def part1():
    out = []
    for name, env in (("debug", DEBUG), ("base", BASE)):
        pub, H = env["public_config"], env["public_config"]["horizon"]
        for opp in (0, 4, "uniform"):
            dist = np.full(NID, 1 / NID) if opp == "uniform" else np.eye(NID)[opp]
            _, Q = backward(pub, true_fill(env), opponent_tensor(dist, H))
            ref = solve(env, opp)
            diff = max(
                abs(Q[h, i + 2, j + 2, a] - ref["Q"][h][(i, j)][a])
                for h in range(1, H + 1)
                for i in range(-2, 3)
                for j in range(-2, 3)
                for a in range(NID)
            )
            out.append(
                {
                    "config": name,
                    "opponent": opp,
                    "tolerance": TOL,
                    "passed": bool(diff <= TOL),
                    "_exact": float(diff),
                }
            )
    return out


# ----------------------------------------------------------------- part 2
def train(episodes, schedule=SCHEDULE):
    total = episodes * BASE["public_config"]["horizon"]
    agent = ModelBasedAgent.from_config(
        allow_draft=True, **schedule, decay_decisions=max(1, math.floor(0.8 * total))
    )
    summaries = [
        s
        for _, s in run_episodes(
            MarketEnvironment(),
            {"dealer_0": agent, "dealer_1": FixedAgent(OPPONENT_ID)},
            BASE,
            run_id=f"p3c2-train-{episodes}",
            master_seed=SEED,
            episodes=episodes,
        )
    ]
    return agent, summaries


def part2_and_4():
    pub = BASE["public_config"]
    H = pub["horizon"]
    truth, pi_true = true_fill(BASE), opponent_tensor(np.eye(NID)[OPPONENT_ID], H)
    V_star, _ = backward(pub, truth, pi_true)
    runs, rows, trained = [], [], {}
    for episodes in TRAIN_EPISODES:
        agent, summaries = train(episodes)
        trained[episodes] = agent
        agent._plan()
        V_true = evaluate(pub, truth, pi_true, agent.Q)
        diag = agent.fills.diagnostics()
        pi_est = agent.opponent.tensor()
        runs.append(
            {
                "training_episodes": episodes,
                "decisions": agent.decisions,
                "replans": agent.replans,
                "fit_status": diag["status"],
                "fit_reason": diag["reason"],
                "fitted_alpha_beta": [
                    r6(diag["fill_intercept"]),
                    r6(diag["fill_sensitivity"]),
                ],
                "true_alpha_beta": [truth["alpha"], truth["beta"]],
                "p_arrival_hat": r6(diag["p_arrival"]),
                "p_buy_hat": r6(diag["p_buy"]),
                "opponent_prob_of_true_action_at_flat_start": r6(
                    pi_est[H, 2, 2, OPPONENT_ID]
                ),
                "mean_training_return": r6(
                    np.mean(
                        [
                            s["dealers"]["dealer_0"]["discounted_return"]
                            for s in summaries
                        ]
                    )
                ),
                "max_planning_loss_all_states": r6(
                    max((V_star[h] - V_true[h]).max() for h in range(1, H + 1))
                ),
                "max_abs_prediction_gap_all_states": r6(
                    max(np.abs(agent.V[h] - V_true[h]).max() for h in range(1, H + 1))
                ),
            }
        )
        for h in HORIZONS_REPORTED:
            for i, q1 in enumerate(QS):
                for j, q2 in enumerate(QS):
                    rows.append(
                        {
                            "training_episodes": episodes,
                            "time_remaining": h,
                            "q_self": int(q1),
                            "q_opp": int(q2),
                            "believed_value": r6(agent.V[h, i, j]),
                            "true_value_of_learned_policy": r6(V_true[h, i, j]),
                            "best_response_value": r6(V_star[h, i, j]),
                            "prediction_gap": r6(agent.V[h, i, j] - V_true[h, i, j]),
                            "planning_loss": r6(V_star[h, i, j] - V_true[h, i, j]),
                            "learned_id": int(agent.Q[h, i, j].argmax()),
                        }
                    )
    return runs, rows, trained, V_star


# ----------------------------------------------------------------- part 3
def part3(agent):
    pub = BASE["public_config"]
    q1, q2, h = 0, 0, 2
    fill = agent.fill_parameters()
    pi = agent.opponent.tensor()
    T, R = outcome_tensor(pub, fill), reward_table(pub)
    P = marginal(T, pi[h])
    a = int(agent.Q[h, q1 + 2, q2 + 2].argmax())
    i, j = q1 + 2, q2 + 2
    terms = []
    total = 0.0
    for o, name in enumerate(OUTCOMES):
        ni, nj = NEXT[i, j, o]
        p, r, v = (
            float(P[i, j, a, o]),
            float(R[0, i, a, o]),
            float(agent.V[h - 1, ni, nj]),
        )
        contribution = p * (r + pub["gamma"] * v)
        total += contribution
        terms.append(
            {
                "outcome": name,
                "next_state": [int(QS[ni]), int(QS[nj])],
                "probability": r6(p),
                "reward": r6(r),
                "V_next": r6(v),
                "p_times_r_plus_gamma_V": r6(contribution),
            }
        )
    return {
        "state": {"q_self": q1, "q_opp": q2, "time_remaining": h},
        "fill_parameters_used": {k: r6(v) for k, v in fill.items()},
        "opponent_prediction_effective_ids": {
            str(k): r6(pi[h, i, j, k]) for k in range(NID) if pi[h, i, j, k] > 0
        },
        "chosen_id": a,
        "outcome_row": terms,
        "probability_sum": r6(sum(t["probability"] for t in terms)),
        "bellman_sum": r6(total),
        "agent_Q": r6(agent.Q[h, i, j, a]),
        "matches": bool(abs(total - agent.Q[h, i, j, a]) <= 1e-12),
    }


# ----------------------------------------------------------------- part 5
def part5(agent):
    """Row sums for every (h, state, own id), and mask checks on raw outcomes.

    Masks are checked on the outcome tensor itself, before outcomes that land in
    the same next state are merged: at +2 a dealer cannot buy, at -2 it cannot
    sell, so those outcome probabilities must be exactly zero for both dealers.
    """
    pub, H = BASE["public_config"], BASE["public_config"]["horizon"]
    fill, pi = agent.fill_parameters(), agent.opponent.tensor()
    T = outcome_tensor(pub, fill)
    worst, count, per_h = 0.0, 0, []
    masked = {
        "own_buys": (4, None),
        "own_sells": (0, None),
        "rival_buys": (None, 4),
        "rival_sells": (None, 0),
    }
    violations = 0
    for h in range(1, H + 1):
        P = marginal(T, pi[h])
        rows = transition_rows(pub, fill, pi, h)
        w = max(abs(sum(r["next"].values()) - 1) for r in rows)
        here = 0
        for name, (i, j) in masked.items():
            o = OUTCOMES.index(name)
            block = P[i, :, :, o] if i is not None else P[:, j, :, o]
            here += int(np.count_nonzero(block))
        violations += here
        worst, count = max(worst, w), count + len(rows)
        per_h.append(
            {
                "time_remaining": h,
                "rows": len(rows),
                "row_sums_within_tolerance": bool(w <= TOL),
                "masked_outcomes_with_positive_probability": here,
            }
        )
    return {
        "rows_checked": count,
        "tolerance": TOL,
        "all_row_sums_within_tolerance": bool(worst <= TOL),
        "_exact": float(worst),
        "masked_outcomes_with_positive_probability": violations,
        "by_time_remaining": per_h,
    }


# ----------------------------------------------------------------- part 6
def part6(agent):
    pub = BASE["public_config"]
    frozen = ModelBasedAgent.from_config(
        allow_draft=True, **SCHEDULE, decay_decisions=agent.decay
    )
    saved = agent.model_state()
    returns = [
        s["dealers"]["dealer_0"]["discounted_return"]
        for _, s in run_episodes(
            MarketEnvironment(),
            {"dealer_0": frozen, "dealer_1": FixedAgent(OPPONENT_ID)},
            BASE,
            run_id="p3c2-frozen",
            master_seed=SEED + 1,
            episodes=20,
            frozen={"dealer_0": saved, "dealer_1": None},
        )
    ]
    after = frozen.model_state()
    unchanged = json.dumps(after, sort_keys=True) == json.dumps(saved, sort_keys=True)
    seeds = {"exploration_gate": 11, "exploratory_action": 22, "greedy_tie_break": 33}
    m = ModelBasedAgent.from_config(allow_draft=True, **SCHEDULE, decay_decisions=40)
    q = QLearningAgent(alpha=0.1, **SCHEDULE, decay_decisions=40)
    for a in (m, q):
        a.reset(
            dealer_id="dealer_0", public_config=pub, seed_bundle=seeds, mode="training"
        )
    rng, same, explored = random.Random(5), 0, 0
    for t in range(200):
        qi = rng.randint(-2, 2)
        obs = {
            "dealer_id": "dealer_0",
            "q_self_inventory": qi,
            "q_opponent_inventory": rng.randint(-2, 2),
            "time_remaining": rng.randint(1, pub["horizon"]),
            "reference_price": 100.0,
            "side_mask": {"bid": qi < 2, "ask": qi > -2},
            "legal_action_ids": list(range(NID)),
        }
        m.decisions = q.decisions = t
        am, aq = m.act(obs), q.act(obs)
        explored += int(m.last_exploration)
        same += int(
            m.last_exploration == q.last_exploration
            and m.last_epsilon == q.last_epsilon
            and (not m.last_exploration or am == aq)
        )
    return {
        "frozen_evaluation_episodes": len(returns),
        "frozen_mean_discounted_return": r6(np.mean(returns)),
        "frozen_model_unchanged_after_play": unchanged,
        "frozen_decisions_before_and_after": [saved["decisions"], after["decisions"]],
        "exploration_parity_with_q_learner": {
            "decisions": 200,
            "identical_epsilon_gate_and_random_action": same,
            "exploratory_decisions": explored,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/validation")
    args = parser.parse_args(argv)
    out = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    p1 = part1()
    runs, rows, trained, _ = part2_and_4()
    longest = trained[TRAIN_EPISODES[-1]]
    p3, p5, p6 = part3(longest), part5(longest), part6(longest)
    result = {
        "task": "P3-C2",
        "planner_config": {
            "file": "configs/model_planner_draft.json",
            "approved_for_integration": False,
            "applied_settings": load_planner_config(allow_draft=True),
        },
        "opponent": {"name": "fixed_narrow", "action_id": OPPONENT_ID},
        "schedule": {**SCHEDULE, "decay": "floor(0.8 x training decisions)"},
        "part1_planning_path_vs_known_model": p1,
        "part2_learning_runs": runs,
        "part3_short_case_bellman": p3,
        "part5_transition_normalization": p5,
        "part6_frozen_and_exploration": p6,
    }
    # Rounding-noise values (~1e-16) differ in the last digits between
    # platforms, so the files keep only the tolerance check; exact values
    # are printed below.
    exact_p1 = [r.pop("_exact") for r in p1]
    exact_p5 = p5.pop("_exact")
    by_h = p5.pop("by_time_remaining")
    with (out / "transition_normalization.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        w = csv.DictWriter(stream, fieldnames=list(by_h[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(by_h)
    (out / "model_based_demo.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (out / "known_vs_estimated_values.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    print(
        "1: planning path vs known model:",
        [(r["config"], r["opponent"], f"{e:.3e}") for r, e in zip(p1, exact_p1)],
    )
    for r in runs:
        print(
            f"2/4: {r['training_episodes']:>3} episodes  fit {r['fit_reason']:<20} "
            f"alpha,beta {r['fitted_alpha_beta']}  P(true opp action) "
            f"{r['opponent_prob_of_true_action_at_flat_start']}  planning loss "
            f"{r['max_planning_loss_all_states']}  prediction gap "
            f"{r['max_abs_prediction_gap_all_states']}"
        )
    print(
        f"3: state (0,0,h=2) id {p3['chosen_id']}: sum p = {p3['probability_sum']}, "
        f"Bellman {p3['bellman_sum']} = Q {p3['agent_Q']} -> {p3['matches']}"
    )
    for t in p3["outcome_row"]:
        print(
            f"   {t['outcome']:<12} next {t['next_state']} p {t['probability']:.6f} "
            f"r {t['reward']:+.4f} V {t['V_next']:+.4f} term {t['p_times_r_plus_gamma_V']:+.6f}"
        )
    print(
        f"5: {p5['rows_checked']} transition rows, max |sum-1| {exact_p5:.1e}, "
        f"masked outcomes with p>0 {p5['masked_outcomes_with_positive_probability']}"
    )
    print(
        f"6: frozen {p6['frozen_evaluation_episodes']} episodes, model unchanged "
        f"{p6['frozen_model_unchanged_after_play']}; "
        f"exploration parity {p6['exploration_parity_with_q_learner']}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

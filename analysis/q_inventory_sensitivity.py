"""Matched H=50 sensitivity against fixed rivals. No competitive pilot runs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from q_learning_curves import benchmark, policy_value, support, write_rows
from q_trials import BASE, FIXTURE, ME, RIVAL, ROOT, make_opponent, settings

# isort: split
from qd2.agents.model_based import ModelBasedAgent, load_planner_config
from qd2.agents.q_learning import QLearningAgent
from qd2.env import MarketEnvironment
from qd2.runner import run_episodes
from qd2.seeds import fingerprint

PLAN = json.loads(
    (ROOT / "configs/inventory_sensitivity.json").read_text(encoding="utf-8")
)


def jobs():
    if len(PLAN["q_alpha"]) != len(PLAN["model_kappa"]):
        raise ValueError("Candidate budgets differ")
    candidates = [(name, v) for name in ("q_alpha", "model_kappa") for v in PLAN[name]]
    for rival, seed, (name, value) in product(
        PLAN["opponents"], PLAN["seeds"], candidates
    ):
        yield rival, seed, name, value


def greedy_table(agent, layers):
    if isinstance(agent, QLearningAgent):
        return agent.policy()
    # Reuse B's exact policy evaluator, including uniform ties at the bounds.
    return dict(
        public_config=agent.public_config,
        rows=[
            [[i, j, h], agent.Q[h, i + 2, j + 2].tolist(), None]
            for h, states in layers.items()
            for i, j in sorted(states)
        ],
    )


def trial(job):
    rival, seed, parameter, value = job
    horizon, episodes = PLAN["horizon"], PLAN["episodes"]
    if (
        BASE["public_config"]["horizon"] != horizon
        or PLAN["exploration"] != "P3-B2 high"
    ):
        raise ValueError("Unexpected training design")
    schedule = settings(horizon, episodes)
    schedule.pop("alpha")
    if parameter == "q_alpha":
        learner = QLearningAgent(alpha=value, **schedule)
    elif parameter == "model_kappa":
        model = load_planner_config(allow_draft=True)
        model["kappa"] = value
        learner = ModelBasedAgent(**model, **schedule)
    else:
        raise ValueError("Unknown parameter")
    spec = FIXTURE["opponents"][rival]
    # The stream ID is shared inside one block. The comparison ID is unique.
    block = f"p3b3-h50-{rival}-{seed}"
    completed = sum(
        len(rows)
        for rows, _ in run_episodes(
            MarketEnvironment(),
            {ME: learner, RIVAL: make_opponent(spec)},
            BASE,
            run_id=block,
            master_seed=seed,
            episodes=episodes,
        )
    )
    if completed != episodes * horizon or learner.decisions != completed:
        raise ValueError("Incomplete training budget")
    # No benchmark data enter the training loop.
    oracle, table = benchmark(horizon, spec["oracle_opponent"])
    start = (0, 0, horizon)
    layers = support(table, start)
    policy = greedy_table(learner, layers)
    score = policy_value(policy, table, layers, start)
    baseline = policy_value({**policy, "rows": []}, table, layers, start)
    best = oracle.value(*start)
    if score > best + 1e-10:
        raise ValueError("Policy exceeds the matched oracle")
    return dict(
        comparison_id=f"{block}-{parameter}-{value}",
        stream_id=block,
        seed=seed,
        opponent=rival,
        parameter=parameter,
        value=value,
        decisions=completed,
        policy_exact=score,
        untrained_exact=baseline,
        gain_over_uniform=score - baseline,
        oracle_exact=best,
        exact_gap=best - score,
        settings_sha256=fingerprint(learner.policy_settings()),
    )


def generate(output, workers):
    output.mkdir(parents=True, exist_ok=False)
    grid = list(jobs())
    (output / "design.json").write_text(
        json.dumps(PLAN, indent=2) + "\n", encoding="utf-8"
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(trial, grid))
    write_rows(output / "q_inventory_sensitivity.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    generate(args.output, args.workers)

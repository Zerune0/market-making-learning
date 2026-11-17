"""Three forced transitions, independent of chosen actions; NOT a simulator."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random

from .agents.base import state_key
from .agents.baselines import FixedAgent, RandomLegalAgent


def stream(seed, purpose):
    # Stable string labels; never Python's randomized hash().
    digest = hashlib.sha256(f"b2-v1:{seed}:{purpose}".encode()).digest()
    return Random(int.from_bytes(digest, "big"))


def fixture(market_rng):
    # Market stream is separate and deliberately not consumed: all values forced.
    # A1 proposed side-disable means all nine IDs remain legal at a boundary.
    states = [(1, 0, 3), (2, 0, 2), (1, 0, 1), (0, 0, 0)]
    cash = [-99.0, -198.0, -97.0, 4.0]
    rewards = [0.6, 0.9, 1.0]

    def obs(s):
        return dict(
            zip(("q_self_inventory", "q_opponent_inventory", "time_remaining"), s)
        )

    return [
        dict(
            observation=obs(states[i]),
            next_observation=obs(states[i + 1]),
            legal_actions=list(range(9)),
            next_legal_actions=list(range(9)) if i < 2 else [],
            cash=cash[i],
            next_cash=cash[i + 1],
            reference_price=100.0,
            reward=rewards[i],
            done=i == 2,
            bid_enabled=states[i][0] < 2,
            ask_enabled=states[i][0] > -2,
        )
        for i in range(3)
    ]


def run(config):
    if config["agent"] not in ("fixed", "random"):
        raise ValueError("Unknown stub agent")
    agent = FixedAgent() if config["agent"] == "fixed" else RandomLegalAgent()
    agent.reset()
    agent_rng = stream(config["agent_seed"], "dealer0-action")
    transitions = fixture(stream(config["market_seed"], "market"))
    rows, visits = [], Counter()
    for step, transition in enumerate(transitions):
        key = state_key(transition["observation"])
        decision = agent.act(
            transition["observation"], transition["legal_actions"], agent_rng
        )
        visits[key, decision.action] += 1
        row = dict(
            run_id=config["run_id"],
            episode=0,
            step=step,
            agent_id="dealer0-" + config["agent"],
            state_key=key,
            action=decision.action,
            exploration=decision.exploration,
            seed=config["agent_seed"],
            market_seed=config["market_seed"],
            mode="fixture/stub",
            **transition,
        )
        row["next_state_key"] = state_key(transition["next_observation"])
        row["visits_after"] = visits[key, decision.action]
        rows.append(row)
        agent.update(transition | {"action": decision.action})
    coverage = dict(
        mode="fixture/stub",
        total_actions=sum(visits.values()),
        unique_pairs=len(visits),
        conditional_legal_pairs=sum(len(t["legal_actions"]) for t in transitions),
        global_coverage=None,
        visits=[
            dict(state_key=k, action=a, count=n) for (k, a), n in sorted(visits.items())
        ],
    )
    return rows, coverage


def save(rows, coverage, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "agent_stub.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (output / "agent_stub.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v) if isinstance(v, (list, tuple, dict)) else v
                    for k, v in row.items()
                }
            )
    (output / "coverage.json").write_text(
        json.dumps(coverage, indent=2) + "\n", encoding="utf-8"
    )

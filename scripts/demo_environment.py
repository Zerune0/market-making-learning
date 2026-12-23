"""P2-A1 executable rollout with B's actual stubs; no trained learner."""

import argparse
import copy
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.agents.base import DEALERS  # noqa: E402
from qd2.agents.baselines import FixedAgent, RandomLegalAgent  # noqa: E402
from qd2.env import MarketEnvironment, enumerate_transitions, load_config  # noqa: E402
from qd2.seeds import fingerprint, seed_bundle  # noqa: E402

SOURCE_PATHS = (
    "src/qd2/env.py",
    "src/qd2/seeds.py",
    "src/qd2/agents/base.py",
    "src/qd2/agents/baselines.py",
    "scripts/demo_environment.py",
)


def rollout(
    config,
    *,
    master_seed=20261222,
    random_agents=False,
    allow_unapproved_fixture=False,
    agents=None,
):
    """Copies isolate both agents; all act calls precede step and all updates."""
    config = load_config(config)
    run_id = "p2-a1-review-" + fingerprint(config)[:12]
    phase = (
        "fixture"
        if config["execution_mode"] == "deterministic_fixture_replay"
        else "frozen_evaluation"
    )
    market_seeds = seed_bundle(master_seed, run_id, phase, "environment", episode=0)
    agent_seeds = {d: seed_bundle(master_seed, run_id, phase, d) for d in DEALERS}
    env = MarketEnvironment(allow_unapproved_fixture=allow_unapproved_fixture)
    observations = env.reset(market_seeds, config)
    cls = RandomLegalAgent if random_agents else FixedAgent
    agents = agents or {
        d: cls(a, allow_unapproved_fixture=allow_unapproved_fixture)
        for d, a in zip(DEALERS, (0, 8))
    }
    for d in DEALERS:
        agents[d].reset(
            dealer_id=d,
            public_config=copy.deepcopy(config["public_config"]),
            seed_bundle=agent_seeds[d],
            mode="frozen_evaluation",
        )
    rows, discounted = [], dict.fromkeys(DEALERS, 0.0)
    for step in range(config["public_config"]["horizon"]):
        actions = {d: agents[d].act(copy.deepcopy(observations[d])) for d in DEALERS}
        for d in DEALERS:
            if actions[d] not in env.legal_actions(observations[d]):
                raise ValueError("Agent returned illegal ID")
        result = env.step(actions)
        audit = env.audit_last_step()
        rows.append(
            {
                "step": step,
                "before": copy.deepcopy(observations),
                "joint_action": actions.copy(),
                "result": copy.deepcopy(result),
                "audit_only": audit,
            }
        )
        for d in DEALERS:
            discounted[d] += (
                config["public_config"]["gamma"] ** step * result["rewards"][d]
            )
            agents[d].update(
                copy.deepcopy(observations[d]), actions[d], copy.deepcopy(result)
            )
        observations = result["observations"]
    metadata = {
        "scope": "P2-A1 simulator and B stub correctness demonstration; no learning or production result",
        "run_id": run_id,
        "master_seed": master_seed,
        "phase": phase,
        "python": platform.python_version(),
        "rng": rows[-1]["audit_only"]["rng"],
        "settings": config,
        "config_sha256": fingerprint(config),
        "source_sha256": fingerprint({p: (ROOT / p).read_text() for p in SOURCE_PATHS}),
        "environment_seeds": market_seeds,
        "agent_seeds": agent_seeds,
        "allow_unapproved_fixture": allow_unapproved_fixture,
        "steps": len(rows),
        "discounted_return": discounted,
        "final_state": audit["state_after"],
        "opportunities": sum(
            r["result"]["feedback"]["opportunity_occurred"] for r in rows
        ),
        "fills": {
            d: sum(r["result"]["feedback"]["outcome"] == d for r in rows)
            for d in DEALERS
        },
    }
    return rows, metadata


def representative_transitions(config):
    """Underlying stochastic law, including for a forced debug configuration."""
    config = load_config(config)
    horizon = config["public_config"]["horizon"]
    cases = []
    for name, pair, h in (
        ("neutral", (0, 0), horizon),
        ("upper_boundary", (2, 0), min(2, horizon)),
        ("lower_boundary", (-2, 0), min(2, horizon)),
        ("both_bids_disabled", (2, 2), min(2, horizon)),
        ("both_asks_disabled", (-2, -2), min(2, horizon)),
        ("opposite_boundaries", (2, -2), min(2, horizon)),
        ("terminal_long_short", (1, -1), 1),
    ):
        state = {
            "reference_price": 100,
            "time_remaining": h,
            "cash": dict.fromkeys(DEALERS, 0),
            "inventories": dict(zip(DEALERS, pair)),
        }
        actions = dict(zip(DEALERS, (0, 8)))
        cases.append(
            {
                "case": name,
                "before": state,
                "joint_action": actions,
                "branches": enumerate_transitions(config, state, actions),
            }
        )
    return {
        "scope": "Exact underlying stochastic law, not forced-replay frequencies; diagnostic-only",
        "config_sha256": fingerprint(config),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/debug.json")
    parser.add_argument("--output", default="results/examples/p2_a1/debug")
    parser.add_argument("--master-seed", type=int, default=20261222)
    parser.add_argument("--random-agents", action="store_true")
    parser.add_argument("--allow-unapproved-fixture", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    rows, metadata = rollout(
        config,
        master_seed=args.master_seed,
        random_agents=args.random_agents,
        allow_unapproved_fixture=args.allow_unapproved_fixture,
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trajectory.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
    )
    (out / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    (out / "transition_table.json").write_text(
        json.dumps(representative_transitions(config), indent=2, allow_nan=False) + "\n"
    )
    print(metadata["scope"])
    print(
        "Mode:",
        config["execution_mode"],
        "Approval:",
        config["approved_for_integration"],
    )
    for row in rows[:5]:
        feedback = row["result"]["feedback"]
        print(
            row["step"],
            feedback["order_side"],
            feedback["outcome"],
            row["result"]["rewards"],
        )
    print("Steps:", len(rows), "Discounted return:", metadata["discounted_return"])
    print("Saved trajectory, metadata and transition_table in", out)


if __name__ == "__main__":
    main()

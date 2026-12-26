"""P3-B1 short diagnostic. Train, resume mid-episode and evaluate a saved Q policy."""

import argparse
import json
import platform
import tempfile
from pathlib import Path

from run_experiment import ROOT, ForcedReplay, revision, source_hash

from qd2.agents.base import DEALERS
from qd2.agents.baselines import FixedAgent, RandomLegalAgent
from qd2.agents.q_learning import QLearningAgent
from qd2.checkpoint import open_journal
from qd2.env import MarketEnvironment, load_config
from qd2.runner import run_episodes
from qd2.seeds import NAMESPACE, fingerprint

D0, D1 = DEALERS
# P3-A1 uses these same non-learning opponents, including at the boundaries.
OPPONENTS = {"fixed_narrow": 0, "fixed_wide": 8, "random_legal": None}


def demo(output, *, episodes=8, seed=20261221, opponent="fixed_wide", fixture=False):
    if type(episodes) is not int or episodes <= 0:
        raise ValueError("Expected a positive training episode count")
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative master seed")
    if opponent not in OPPONENTS or (fixture and opponent != "fixed_wide"):
        raise ValueError("Choose a P3-A1 opponent. The forced fixture uses fixed_wide.")
    config_path = "configs/debug.json" if fixture else "configs/base.json"
    cfg = load_config(ROOT / config_path)
    env_type = ForcedReplay if fixture else MarketEnvironment
    learner = json.loads(
        (ROOT / "configs/learner_draft.json").read_text(encoding="utf-8")
    )
    exp = learner["exploration"]
    horizon = cfg["public_config"]["horizon"]
    total = horizon * episodes
    settings = dict(
        alpha=learner["learning"]["alpha_draft"],
        **exp["intensities"]["high"],
        decay_decisions=max(1, int(total * exp["decay_fraction_draft"])),
    )

    def policies():
        action = OPPONENTS[opponent]
        rival = (
            RandomLegalAgent()
            if action is None
            else FixedAgent(action, allow_unapproved_fixture=fixture)
        )
        return {
            D0: QLearningAgent(**settings, allow_unapproved_fixture=fixture),
            D1: rival,
        }

    inputs = dict(
        config_path=config_path,
        config_sha256=fingerprint(cfg),
        settings=settings,
        seed=seed,
        opponent=opponent,
        episodes=episodes,
        eval_episodes=2,
    )
    source = fingerprint(
        [
            source_hash(),
            Path(__file__).read_text(encoding="utf-8"),
            (ROOT / "src/qd2/agents/q_learning.py").read_text(encoding="utf-8"),
        ]
    )
    run_id = "p3-b1-" + fingerprint(inputs)[:12]
    options = dict(run_id=run_id, master_seed=seed, fixture=fixture)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory, found data in {output}")

    def train(path, *, resume=False, stop_after=None):
        agents = policies()
        with open_journal(
            path, source=source, resume=resume, every=10, stop_after=stop_after
        ) as journal:
            for _ in run_episodes(
                env_type(), agents, cfg, episodes=episodes, journal=journal, **options
            ):
                pass
            if stop_after is not None:
                if journal.count != stop_after:
                    raise RuntimeError("Training did not stop at the requested step")
                return
            return list(journal.history()), {d: agents[d].snapshot() for d in DEALERS}

    # Use a fresh environment and two fresh agents on restart. Keep the
    # resumed journal on disk so a reviewer can inspect the real checkpoint.
    split = ((episodes - 1) // 2) * horizon + max(1, horizon // 2)
    with tempfile.TemporaryDirectory() as tmp:
        full, original = train(Path(tmp) / "continuous.db")
    path = output / "training.db"
    train(path, stop_after=split)
    history, resumed = train(path, resume=True)
    if len(history) != total or resumed[D0]["policy"]["decisions"] != total:
        raise RuntimeError("Incomplete training history or visit count")
    if fingerprint([full, original]) != fingerprint([history, resumed]):
        raise RuntimeError("Training rows, summaries, policies or RNG streams differ")

    checkpoint = output / "checkpoint.json"
    metadata = dict(
        **inputs,
        run_id=run_id,
        fixture=fixture,
        source_sha256=source,
        revision=revision(),
        python=platform.python_version(),
        seed_namespace=NAMESPACE,
        restart_after_step=split,
        training_updates=total,
        restart_identical=True,
        policy_sha256=fingerprint(resumed[D0]["policy"]),
    )
    checkpoint.write_text(
        json.dumps(
            dict(metadata=metadata, checkpoint=resumed[D0]),
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    # A fresh evaluation phase takes only the saved policy, never training RNGs.
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))["checkpoint"]["policy"]
    agents = policies()
    evaluation = list(
        run_episodes(
            env_type(),
            agents,
            cfg,
            episodes=inputs["eval_episodes"],
            frozen={D0: saved, D1: None},
            **options,
        )
    )
    if fingerprint(agents[D0].policy()) != metadata["policy_sha256"]:
        raise RuntimeError("Evaluation changed Q values, counts or schedule")
    eval_rows = [r for rows, _ in evaluation for r in rows]
    if len(eval_rows) != inputs["eval_episodes"] * horizon or any(
        r["dealers"][D0]["epsilon"] != 0
        or r["dealers"][D0]["exploration_flag"]
        or r["dealers"][D0]["q_update"] is not None
        for r in eval_rows
    ):
        raise RuntimeError("Incomplete or non-frozen evaluation")

    for name, rows in (
        ("raw", [r for r, _ in history] + eval_rows),
        ("summary", [s for _, s in history if s] + [s for _, s in evaluation]),
    ):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    evidence = dict(
        **metadata,
        frozen_steps=len(eval_rows),
        policy_unchanged=True,
        training_states=len(saved["rows"]),
        visited_pairs=sum(n > 0 for _, _, counts in saved["rows"] for n in counts),
        first_update=history[0][0]["dealers"][D0]["q_update"],
    )
    (output / "checks.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--opponent", choices=OPPONENTS, default="fixed_wide")
    parser.add_argument(
        "--fixture", action="store_true", help="Use the three-step forced tape"
    )
    args = parser.parse_args()
    name = "forced_debug" if args.fixture else args.opponent
    output = args.output or ROOT / "results/local/p3_b1" / name
    try:
        report = demo(
            output,
            episodes=args.episodes,
            seed=args.seed,
            opponent=args.opponent,
            fixture=args.fixture,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))

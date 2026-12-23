"""Check the real A1 environment with baseline agents on debug or base settings."""

import argparse
import json
import platform
import subprocess
import sys
from copy import deepcopy
from importlib.metadata import version
from math import isclose
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.agents.base import DEALERS  # noqa: E402
from qd2.agents.baselines import FixedAgent, RandomLegalAgent  # noqa: E402
from qd2.env import MarketEnvironment, load_config  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402
from qd2.seeds import NAMESPACE, fingerprint  # noqa: E402


class ForcedReplay(MarketEnvironment):
    """Diagnostic only. Apply tape events to policies that choose their own IDs."""

    def __init__(self):
        super().__init__(allow_unapproved_fixture=True)

    @property
    def t(self):
        return self._config["public_config"]["horizon"] - self._state["time_remaining"]

    def step(self, joint_action):
        event = self._config["debug_replay"][self.t].copy()
        del event["joint_action"]
        return self.step_forced(joint_action, event)


def fixture_case(config, case):
    cfg = deepcopy(config)
    if cfg["execution_mode"] != "deterministic_fixture_replay":
        raise ValueError("Only deterministic debug fixtures are supported")
    if case in ("swap", "random"):
        cfg["approved_for_integration"] = cfg["public_config"][
            "approved_for_integration"
        ] = False
        cfg["status"] = "diagnostic_only"
    if case == "swap":
        for key in ("cash", "inventories"):
            values = cfg["initial_state"][key]
            cfg["initial_state"][key] = dict(
                zip(DEALERS, reversed([values[d] for d in DEALERS]))
            )
        for event in cfg["debug_replay"]:
            event["joint_action"] = {
                d: event["joint_action"][DEALERS[1 - i]] for i, d in enumerate(DEALERS)
            }
            if event["outcome"] in DEALERS:
                event["outcome"] = DEALERS[1 - DEALERS.index(event["outcome"])]
    elif case not in ("fixed", "random"):
        raise ValueError("Unsupported fixture case")
    preferred = cfg["debug_replay"][0]["joint_action"]
    if case != "random" and any(
        e["joint_action"] != preferred for e in cfg["debug_replay"]
    ):
        raise ValueError("Fixed case requires constant actions")
    policy = RandomLegalAgent if case == "random" else FixedAgent
    agents = {d: policy(preferred[d], allow_unapproved_fixture=True) for d in DEALERS}
    return cfg, agents


def setup_case(config, case):
    if config["execution_mode"] == "deterministic_fixture_replay":
        cfg, agents = fixture_case(config, case)
        env = (
            ForcedReplay()
            if case == "random"
            else MarketEnvironment(allow_unapproved_fixture=case == "swap")
        )
        return env, cfg, agents, True
    if case not in ("fixed", "random"):
        raise ValueError("Expected a fixed or random baseline")
    policy = FixedAgent if case == "fixed" else RandomLegalAgent
    return MarketEnvironment(), config, {d: policy() for d in DEALERS}, False


def source_hash():
    paths = [Path(__file__).resolve()]
    paths += [
        ROOT / "src/qd2" / p
        for p in (
            "agents/base.py",
            "agents/baselines.py",
            "runner.py",
            "env.py",
            "checkpoint.py",
            "scaffold.py",
            "seeds.py",
            "experiment_log.py",
        )
    ]
    return fingerprint(
        {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in paths}
    )


def revision():
    if (ROOT / ".git").exists():
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    return None


def check_debug(outputs):
    _, raw, total, _ = outputs[0]
    _, swap, other, _ = outputs[1]
    if total["market"] != other["market"]:
        raise ValueError("Swapping seats changed market totals")
    expected = json.loads(
        (ROOT / "fixtures/accounting_cases.json").read_text(encoding="utf-8")
    )["debug_replay_expectation"]
    for i, d in enumerate(DEALERS):
        rival = DEALERS[1 - i]
        if total["dealers"][d] != other["dealers"][rival]:
            raise ValueError("Swapped totals failed ownership check")
        for t, (row, mirror) in enumerate(zip(raw, swap, strict=True)):
            record = row["dealers"][d]
            if record != mirror["dealers"][rival]:
                raise ValueError("Swapped step failed ownership check")
            if not isclose(
                record["reward"], expected["rewards"][t][d], abs_tol=1e-10, rel_tol=0
            ):
                raise ValueError("Debug reward differs from the A3 hand ledger")
        for metric, key in [
            ("profit", "final_cash"),
            ("discounted_return", "discounted_return"),
        ]:
            if not isclose(
                total["dealers"][d][metric], expected[key][d], abs_tol=1e-10, rel_tol=0
            ):
                raise ValueError("Debug totals differ from the A3 hand ledger")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/debug.json")
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--output", type=Path, default=ROOT / "results/baseline_runs")
    parser.add_argument(
        "--attempt", default="01", help="New directory label for reruns"
    )
    args = parser.parse_args()
    if not args.attempt.isalnum():
        parser.error("Use an alphanumeric attempt ID")
    config = load_config(args.config)
    debug = config["execution_mode"] == "deterministic_fixture_replay"
    cases = ("fixed", "swap", "random") if debug else ("fixed", "random")
    source = source_hash()
    packages = {
        name: version(name)
        for name in (
            line.split("==")[0]
            for line in (ROOT / "requirements.txt").read_text().splitlines()
            if "==" in line
        )
    }
    outputs = []
    for case in cases:
        env, cfg, agents, fixture = setup_case(config, case)
        settings = dict(
            config=cfg,
            case=case,
            master_seed=args.seed,
            seed_namespace=NAMESPACE,
            policies={d: a.policy_settings() for d, a in agents.items()},
        )
        digest = fingerprint(settings)
        label = "fixture" if fixture else "smoke"
        run_id = f"{label}-{case}-{args.seed}-{digest[:12]}"
        start = perf_counter()
        ((rows, summary),) = run_episodes(
            env,
            agents,
            cfg,
            run_id=run_id,
            master_seed=args.seed,
            fixture=fixture,
        )
        elapsed = perf_counter() - start
        audit = env.audit_last_step()
        draws = audit["rng"]["draw_counts"]
        metadata = dict(
            run_id=run_id,
            mode=summary["mode"],
            schema="p1-b3-v1",
            source_sha256=source,
            revision=revision(),
            config_sha256=digest,
            settings=settings,
            python=platform.python_version(),
            dependencies=packages,
            platform=platform.platform(),
            rng=audit["rng"]["implementation"],
            environment_draws=sum(draws.values()),
            draw_counts=draws,
            updates=False,
            rollout_seconds=elapsed,
            status=f"{label}_complete",
            purpose="baseline_diagnostic",
            attempt=args.attempt,
            episodes=1,
            steps=len(rows),
        )
        outputs.append((run_id, rows, summary, metadata))
    if debug:
        check_debug(outputs)
        print("A3 ledger and seat swap passed.")
    for run_id, rows, summary, metadata in outputs:
        folder = args.output / args.attempt / run_id
        folder.mkdir(parents=True, exist_ok=False)
        for file, items in (
            ("raw.jsonl", rows),
            ("summary.jsonl", [summary]),
            ("metadata.json", [metadata]),
        ):
            data = "".join(
                json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in items
            )
            (folder / file).write_text(data, encoding="utf-8", newline="\n")
        print(
            run_id,
            len(rows),
            "steps | discounted returns",
            [round(summary["dealers"][d]["discounted_return"], 8) for d in DEALERS],
        )


if __name__ == "__main__":
    main()

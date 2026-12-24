"""Compare continuous and restarted A1 sampled and deterministic logs in separate SQLite files."""

import argparse
import csv
import tempfile
from pathlib import Path

from run_experiment import ROOT, run_episodes, setup_case, source_hash

from qd2.checkpoint import open_journal
from qd2.env import load_config
from qd2.seeds import fingerprint


def demo_source():
    return fingerprint([source_hash(), Path(__file__).read_text(encoding="utf-8")])


def rollout(
    db_path,
    case,
    *,
    resume=False,
    stop_after=None,
    seed=20261221,
    source=None,
    config=None,
    environment=None,
    every=2,
):
    if config is None:
        config = load_config(ROOT / "configs/debug.json")
    env, cfg, agents, fixture = setup_case(config, case)
    with open_journal(
        db_path,
        source=source or demo_source(),
        resume=resume,
        every=every,
        stop_after=stop_after,
    ) as journal:
        for _ in run_episodes(
            environment or env,
            agents,
            cfg,
            run_id=f"resume-{case}",
            master_seed=seed,
            episodes=2,
            fixture=fixture,
            journal=journal,
        ):
            pass
        return list(journal.history())


def compare(directory):
    evidence = []
    source = demo_source()
    for name in ("debug", "base"):
        config = load_config(ROOT / f"configs/{name}.json")
        h = config["public_config"]["horizon"]
        for case in ("fixed", "random"):
            options = dict(config=config, source=source, every=10)
            reference = rollout(directory / f"{name}-{case}.db", case, **options)
            stops = sorted({1, h // 2, h - 1, h, h + 1, 2 * h - 1})
            for stop in stops:
                path = directory / f"{name}-{case}-{stop}.db"
                first = rollout(path, case, stop_after=stop, **options)
                restarted = rollout(path, case, resume=True, **options)
                count = sum(summary is not None for _, summary in restarted)
                keys = [(r["episode"], r["step"]) for r, _ in restarted]
                if (
                    fingerprint(first) != fingerprint(reference[:stop])
                    or fingerprint(restarted) != fingerprint(reference)
                    or keys != [divmod(i, h) for i in range(2 * h)]
                    or any((s is not None) != r["terminal"] for r, s in restarted)
                    or count != 2
                ):
                    raise ValueError(f"Mismatch for {name} {case} after step {stop}")
                evidence.append(
                    dict(
                        mode=name,
                        policy=case,
                        seed=20261221,
                        horizon=h,
                        stop_after=stop,
                        raw_rows=len(restarted),
                        summary_rows=count,
                        identical=True,
                        source_sha256=source,
                        config_sha256=fingerprint(config),
                        continuous_sha256=fingerprint(reference),
                        resumed_sha256=fingerprint(restarted),
                        remaining_sha256=fingerprint(restarted[stop:]),
                    )
                )
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/validation/resume_comparison.csv"
    )
    parser.add_argument(
        "--db",
        type=Path,
        help="Keep one two-episode run instead of generating comparisons",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.json")
    parser.add_argument("--case", choices=("fixed", "random"), default="fixed")
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--every", type=int, default=10)
    args = parser.parse_args()
    if args.db is not None:
        cfg = load_config(args.config)
        if args.stop_after and args.stop_after > 2 * cfg["public_config"]["horizon"]:
            parser.error("Stop position exceeds the two-episode run")
        history = rollout(
            args.db,
            args.case,
            resume=args.resume,
            stop_after=args.stop_after,
            every=args.every,
            config=cfg,
            seed=args.seed,
        )
        print(
            len(history),
            "rows",
            sum(s is not None for _, s in history),
            "summaries",
            fingerprint(history),
        )
        raise SystemExit(0)
    if args.resume or args.stop_after is not None:
        parser.error("Use --db for a persistent run")
    with tempfile.TemporaryDirectory() as tmp:
        evidence = compare(Path(tmp))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(evidence[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(evidence)
    print(f"PASS | {len(evidence)} A1 restarts | 2 summaries each")

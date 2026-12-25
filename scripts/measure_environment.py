"""P2-A3 isolated-process simulator timing and separately instrumented memory."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tracemalloc
from copy import deepcopy
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.env import MarketEnvironment, load_config  # noqa: E402
from qd2.seeds import ENVIRONMENT, fingerprint, seed_bundle  # noqa: E402

DEALERS = ("dealer_0", "dealer_1")


def timing_config(source, horizon):
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Positive integer horizon required")
    config = deepcopy(load_config(source))
    if config["execution_mode"] != "stochastic_candidate":
        raise ValueError(
            "Timing requires a sampled config, not the forced debug replay"
        )
    original = fingerprint(config)
    config.update(
        config_id=f"p2-a3-timing-h{horizon}",
        status="performance_diagnostic_only",
        approved_for_integration=False,
        parameter_review={
            "scope": "Simulator timing only; not an experiment admission",
            "source_config_sha256": original,
        },
    )
    config["public_config"].update(horizon=horizon, approved_for_integration=False)
    return load_config(config)


def exercise(env, config, episodes, master_seed, episode_start, timed):
    horizon = config["public_config"]["horizon"]
    actions = dict.fromkeys(DEALERS, 4)
    step_seconds = reset_seconds = 0.0
    sums = dict.fromkeys(DEALERS, 0.0)
    count = 0
    wall_start = perf_counter()
    for episode in range(episode_start, episode_start + episodes):
        seeds = seed_bundle(
            master_seed,
            f"p2-a3-timing-h{horizon}",
            "frozen_evaluation",
            "environment",
            episode=episode,
        )
        start = perf_counter() if timed else 0
        env.reset(seeds, config)
        if timed:
            reset_seconds += perf_counter() - start
        for step in range(horizon):
            start = perf_counter() if timed else 0
            result = env.step(actions)
            if timed:
                step_seconds += perf_counter() - start
            # Caller-side validation/accumulation is outside step timing.
            if result["terminal"] is not (step == horizon - 1):
                raise ValueError("Unexpected episode length")
            for dealer in DEALERS:
                reward = result["rewards"][dealer]
                if not math.isfinite(reward):
                    raise ValueError("Nonfinite reward")
                sums[dealer] += reward
            count += 1
    loop_seconds = perf_counter() - wall_start
    audit = env.audit_last_step()
    if audit["rng"]["draw_counts"] != dict.fromkeys(ENVIRONMENT, horizon):
        raise ValueError("Wrong number of environment random draws")
    if any(audit["state_after"]["inventories"].values()):
        raise ValueError("Final liquidation did not close inventory")
    signature = fingerprint(
        {
            "steps": count,
            "reward_sums": sums,
            "final_state": audit["state_after"],
            "draw_counts_last_episode": audit["rng"]["draw_counts"],
        }
    )
    return {
        "step_seconds": step_seconds,
        "reset_seconds": reset_seconds,
        "loop_seconds": loop_seconds,
        "steps": count,
        "workload_signature": signature,
    }


def rss_peak_bytes():
    try:
        import resource
    except ImportError:
        return None  # Windows: traced Python peak still available; no fabricated RSS.
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(maximum)
    if sys.platform.startswith("linux"):
        return int(maximum * 1024)
    return None  # Units on other platforms are not assumed.


def measure_one(source, horizon, episodes, warmup_episodes, seed, memory=False):
    if any(type(v) is not int or v < 1 for v in (episodes, warmup_episodes)):
        raise ValueError("Positive episode and warm-up counts required")
    config = timing_config(source, horizon)
    if memory:
        tracemalloc.start()
    try:
        env = MarketEnvironment(allow_unapproved_fixture=True)
        exercise(env, config, warmup_episodes, seed, 0, False)
        baseline = 0
        if memory:
            baseline = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
        measured = exercise(env, config, episodes, seed, warmup_episodes, not memory)
        peak = tracemalloc.get_traced_memory()[1] if memory else None
        measured.update(
            config_sha256=fingerprint(config),
            python=platform.python_version(),
            traced_baseline_bytes=baseline if memory else None,
            traced_peak_bytes=peak,
            process_peak_rss_bytes=rss_peak_bytes(),
        )
        return measured
    finally:
        if memory:
            tracemalloc.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.json")
    parser.add_argument("--horizons", type=int, nargs="+", default=[10, 50, 100])
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--warmup-episodes", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--output", type=Path, default=ROOT / "results/performance")
    parser.add_argument("--source-revision", default="unrecorded")
    parser.add_argument("--cpu-model", default=platform.processor() or "unavailable")
    parser.add_argument("--physical-cores", type=int)
    parser.add_argument("--logical-cores", type=int, default=os.cpu_count())
    parser.add_argument("--ram-bytes", type=int)
    parser.add_argument(
        "--hardware-source", default="platform/os; unavailable values left null"
    )
    parser.add_argument(
        "--worker", choices=["timing", "memory"], help=argparse.SUPPRESS
    )
    parser.add_argument("--horizon", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (
        min(args.episodes, args.warmup_episodes, args.repeats, *args.horizons) < 1
        or args.seed < 0
        or len(set(args.horizons)) != len(args.horizons)
    ):
        parser.error("Positive counts, unique horizons and nonnegative seed required")
    if args.worker:
        print(
            json.dumps(
                measure_one(
                    args.config,
                    args.horizon,
                    args.episodes,
                    args.warmup_episodes,
                    args.seed,
                    args.worker == "memory",
                )
            )
        )
        return 0
    config = load_config(args.config)
    rows = []
    for horizon in args.horizons:
        for repeat in range(1, args.repeats + 1):
            results = {}
            for mode in ("timing", "memory"):
                cmd = [
                    sys.executable,
                    "-S",
                    str(Path(__file__).resolve()),
                    "--worker",
                    mode,
                    "--horizon",
                    str(horizon),
                    "--config",
                    str(args.config.resolve()),
                    "--episodes",
                    str(args.episodes),
                    "--warmup-episodes",
                    str(args.warmup_episodes),
                    "--seed",
                    str(args.seed),
                ]
                results[mode] = json.loads(
                    subprocess.run(
                        cmd, check=True, text=True, capture_output=True
                    ).stdout
                )
            timed, memory = results["timing"], results["memory"]
            if (
                timed["workload_signature"] != memory["workload_signature"]
                or timed["config_sha256"] != memory["config_sha256"]
            ):
                raise ValueError("Timing and memory workers ran different workloads")
            rows.append(
                {
                    "horizon": horizon,
                    "repeat": repeat,
                    "episodes": args.episodes,
                    "warmup_episodes": args.warmup_episodes,
                    "warmup_steps": horizon * args.warmup_episodes,
                    "measured_steps": timed["steps"],
                    "step_seconds": timed["step_seconds"],
                    "reset_seconds": timed["reset_seconds"],
                    "loop_seconds": timed["loop_seconds"],
                    "seconds_per_step": timed["step_seconds"] / timed["steps"],
                    "steps_per_second": timed["steps"] / timed["step_seconds"],
                    "process_peak_rss_bytes": timed["process_peak_rss_bytes"],
                    "python_traced_baseline_bytes": memory["traced_baseline_bytes"],
                    "python_traced_peak_bytes": memory["traced_peak_bytes"],
                    "master_seed": args.seed,
                    "config_sha256": timed["config_sha256"],
                    "source_revision": args.source_revision,
                    "python": timed["python"],
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "cpu_model": args.cpu_model,
                    "physical_cores": args.physical_cores,
                    "logical_cores": args.logical_cores,
                    "installed_ram_bytes": args.ram_bytes,
                    "hardware_source": args.hardware_source,
                    "workload_signature": timed["workload_signature"],
                }
            )
            print(
                f"H={horizon} repeat={repeat}: {timed['steps']} steps, {timed['step_seconds']:.6f}s in step(), RSS peak={timed['process_peak_rss_bytes']} bytes",
                flush=True,
            )
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "environment_timing.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    sources = (
        "scripts/measure_environment.py",
        "src/qd2/env.py",
        "src/qd2/seeds.py",
        "src/qd2/agents/base.py",
    )
    summary = {
        "task": "P2-A3",
        "source_revision": args.source_revision,
        "source_sha256": {
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources
        },
        "source_config_sha256": fingerprint(config),
        "source_config": config,
        "effective_configs": {str(h): timing_config(config, h) for h in args.horizons},
        "command": [
            "python",
            "-S",
            "scripts/measure_environment.py",
            *(argv if argv is not None else sys.argv[1:]),
        ],
        "timing_scope": "Untraced per-step wall time excludes reset, seed derivation, caller checks, learner/runner/fit/planning, external logging and checkpointing. Includes simulator's normal internal audit construction. Clock-call overhead is not subtracted.",
        "reset_scope": "Separate reset timing excludes seed derivation. Loop timing includes seed derivation and caller checks; imports and warm-up are excluded.",
        "memory_scope": "Fresh timing-worker process RSS high-water mark includes imports/warm-up; not a delta. Python peak measured in a separate tracemalloc worker after warm-up/reset_peak; tracer was enabled before environment creation. Not total native memory. Unsupported RSS platforms yield null.",
        "repeat_scope": "Three by default, identical seed workload in fresh serial processes; timing is local machine evidence, not a production-matrix forecast.",
        "rows": len(rows),
        "measured_steps_timing_workers": sum(r["measured_steps"] for r in rows),
        "measured_steps_memory_workers": sum(r["measured_steps"] for r in rows),
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    (args.output / "p2_a3_timing_metadata.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

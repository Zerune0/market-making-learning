"""P4-B3. Reproduce the diagnostic lock and cost forecast without launching experiments."""

import argparse
import csv
import hashlib
import io
import json
import math
from datetime import datetime
from pathlib import Path

import run_pilots as pilot
from sign_off_integration import interface_version

from qd2.benchmarks import simulator_projection
from qd2.pilots import PAIRINGS, STATIC, agents_for, plan
from qd2.seeds import fingerprint

ROOT = Path(__file__).resolve().parents[1]
PERF = ROOT / "results/performance"
INPUTS = PERF / "compute_budget_v1_inputs.json"
BUDGET = PERF / "compute_budget_v1.csv"


def read_config(name):
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


def check_configs(diagnostic, main):
    """Bind the diagnostic to the exact projection and policies the pilot runner uses."""
    base = read_config("base.json")
    projection = simulator_projection(base)
    schedule = list(plan(base))
    pilot.validate_plan(schedule)
    static = [r for r in schedule if r["scenario"] == STATIC]
    identity = interface_version()
    if (
        diagnostic["version"] != "p4-b3-static-v1"
        or diagnostic["status"] != "diagnostic_only"
        or diagnostic["approved_for_integration"] is not False
        or diagnostic["interface_sha256"] != identity
        or diagnostic["environment"] != projection
        or diagnostic["environment_sha256"] != fingerprint(projection)
        or diagnostic["plan"] != "configs/pilot_manifest.csv"
        or diagnostic["scenario"] != STATIC
        or diagnostic["matched_swaps_are_independent"] is not False
        or diagnostic["independent_runs_per_pairing"] != 3
        or len(static) != 12
    ):
        raise ValueError("Frozen diagnostic no longer matches the pilot projection")
    for row in static:
        if (
            row["environment_sha256"] != diagnostic["environment_sha256"]
            or row["training"] != diagnostic["training_episodes"]
            or row["frozen_evaluation"] != diagnostic["evaluation_episodes"]
            or any(
                a.policy_settings() != diagnostic["learners"][row[seat]]
                for seat, a in agents_for(row).items()
            )
        ):
            raise ValueError("Diagnostic budget or learner settings changed")

    draft = read_config("experiment_draft.json")
    if (
        main["version"] != "p4-b3-inventory-v1"
        or main["status"] != "provisional_not_runnable"
        or main["approved_for_integration"] is not False
        or any(
            main[k] is not None
            for k in ("training_episodes", "evaluation_episodes", "main_seed_manifest")
        )
        or main["environment"] != "configs/base.json"
        or main["environment_sha256"] != fingerprint(base)
        or main["interface_sha256"] != identity
        or any(
            main[k] != draft[k]
            for k in (
                "pairings",
                "independent_runs_per_cell",
                "mixed_model_seat",
                "primary_metric",
                "evaluation",
                "checkpoint",
            )
        )
        or main["exploration"]
        != read_config("learner_draft.json")["exploration"]["intensities"]
        or main["decay_fraction"] != 0.8
        or main["reference"]
        != {"Q": {"alpha": 0.1}, "Model": {"K_fit": 25, "kappa": 0.5, "zeta": 0.99}}
    ):
        raise ValueError("The provisional inventory design has drifted or been enabled")
    for settings in (diagnostic, main):
        if settings["evaluation"] != draft["evaluation"] or settings["tuning"] != {
            "candidates_including_default": {"Q": 1, "Model": 1},
            "outcome_selected_alternatives": {"Q": 0, "Model": 0},
        }:
            raise ValueError("Unequal tuning or invalid frozen evaluation")


def measurements(snapshot, main):
    """Require the archived B2 table and matching replays of all three policies."""
    replay = snapshot["replay"]
    source = snapshot["timing_csv"]
    if hashlib.sha256(source.encode()).hexdigest() != replay["timing_sha256"]:
        raise ValueError("Timing snapshot differs from throughput reference")
    script = Path(__file__).with_name("measure_inventory_concurrency.py")
    if (
        hashlib.sha256(script.read_text(encoding="utf-8").encode()).hexdigest()
        != replay["script_sha256"]
    ):
        raise ValueError("Throughput measurement script changed")
    rows = list(csv.DictReader(io.StringIO(source)))
    if (
        tuple(r["pairing"] for r in rows) != PAIRINGS
        or len({r["master_seed"] for r in rows}) != 3
        or len({r["run_id"] for r in rows}) != 3
    ):
        raise ValueError("Missing or duplicate pairing or seed")
    if {r["run_id"]: r["result_sha256"] for r in rows} != replay["results"]:
        raise ValueError("Replays do not match the original runs")
    limits = main["forecast"]
    for r in rows:
        if (
            r["kind"] != "length"
            or r["environment_sha256"] != main["environment_sha256"]
            or r["exploration"] != "high"
            or int(r["training"]) != limits["training_episodes"]
            or int(r["frozen_evaluation"]) != limits["evaluation_episodes"]
            or int(r["horizon"]) != 50
            or r["K_fit"] != ("" if r["pairing"] == "Q-Q" else "25")
        ):
            raise ValueError("Rebenchmark before changing the cost scenario")
        train, frozen, wall, full, journal, export, peak, size = (
            float(r[k])
            for k in (
                "training_s",
                "evaluation_s",
                "wall_s",
                "full_s",
                "journal_s",
                "export_s",
                "peak_mib",
                "output_bytes",
            )
        )
        if (
            not all(
                math.isfinite(x) and x > 0
                for x in (train, frozen, wall, full, journal, export, peak, size)
            )
            or not math.isclose(train + frozen, wall)
            or full < wall
            or journal + export > wall
        ):
            raise ValueError("Invalid measured times or resources")
    serial, parallel = (replay["seconds"][k] for k in ("1", "2"))
    if not all(
        math.isfinite(x) and x > 0 for x in (serial, parallel)
    ) or not math.isclose(serial / parallel, replay["speedup"]):
        raise ValueError("Invalid measured throughput")
    return rows, serial / parallel


def forecast(main, snapshot, hours=None):
    rows, speedup = measurements(snapshot, main)
    cfg = main["forecast"]
    if hours is None:
        hours = cfg["confirmed_B_hours"]
    start, end = (datetime.fromisoformat(cfg[k]) for k in ("window_start", "deadline"))
    window = (end - start).total_seconds() / 3600
    extra, reserve = cfg["analysis_seconds_per_cell"], cfg["reserve_fraction"]
    if (
        window <= 0
        or isinstance(hours, bool)
        or not math.isfinite(reserve)
        or reserve < 0.30
        or not math.isfinite(extra)
        or extra < 0
        or (hours is not None and (not math.isfinite(hours) or hours < 0))
    ):
        raise ValueError("Invalid allocation or reserve")
    n = main["independent_runs_per_cell"]
    workers = max(1.0, min(2.0, speedup))
    factor = (1 + reserve) / 3600
    # Keep analysis serial. Full time already includes journaling and export.
    worst = max(float(r["full_s"]) for r in rows)
    cells = len(rows) * len(main["exploration"])
    stress = cells * (n * worst + extra) * factor
    available = window if hours is None else min(window, hours)
    status = "fail" if stress > available else "uncertain" if hours is None else "pass"
    for r in rows:
        for level in main["exploration"]:
            seconds = n * float(r["full_s"])
            yield dict(
                pairing=r["pairing"],
                exploration=level,
                planned_runs=n,
                observed_run=r["run_id"],
                observed_seed=r["master_seed"],
                evidence="high_single_seed"
                if level == "high"
                else "high_proxy_for_low",
                training_episodes=r["training"],
                evaluation_episodes=r["frozen_evaluation"],
                K_fit=r["K_fit"],
                training_s=r["training_s"],
                evaluation_s=r["evaluation_s"],
                included_journal_s=r["journal_s"],
                included_export_s=r["export_s"],
                full_s=r["full_s"],
                worker_peak_mib=r["peak_mib"],
                primary_bytes=r["output_bytes"],
                analysis_s_per_cell=extra,
                reserve_fraction=reserve,
                measured_speedup=speedup,
                effective_workers=workers,
                concurrent_cell_h=(seconds / workers + extra) * factor,
                serial_cell_h=(seconds + extra) * factor,
                stress_matrix_h=stress,
                calendar_h=window,
                confirmed_B_h=hours,
                capacity_status=status,
                launch_authorized=False,
            )


def render(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-hours", type=float, help="What-if scenario only")
    parser.add_argument("--output", type=Path, help="Write a new scenario CSV")
    parser.add_argument("--check", action="store_true", help="Verify the published CSV")
    args = parser.parse_args()
    if args.check and (args.available_hours is not None or args.output):
        parser.error("--check uses the committed assumptions only")
    config = read_config("main_provisional.json")
    check_configs(read_config("diagnostic_frozen.json"), config)
    snapshot = json.loads(INPUTS.read_text(encoding="utf-8"))
    rows = list(forecast(config, snapshot, args.available_hours))
    content = render(rows)
    if args.check and content != BUDGET.read_text(encoding="utf-8"):
        raise ValueError("Forecast differs from the committed table")
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8", newline="") as output:
            output.write(content)
    print(
        f"Concurrent {sum(r['concurrent_cell_h'] for r in rows):.3f} h, "
        f"serial {sum(r['serial_cell_h'] for r in rows):.3f} h, "
        f"stress {rows[0]['stress_matrix_h']:.3f} h. "
        f"Capacity {rows[0]['capacity_status']}. Main runs remain disabled."
    )


if __name__ == "__main__":
    main()

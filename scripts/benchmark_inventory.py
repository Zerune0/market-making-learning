"""P4-B2 inventory timing, recovery, coverage and measured concurrency."""

import argparse
import json
import multiprocessing as mp
import os
import tempfile
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

import run_pilots as b1
from inventory_probes import BASE, ROOT, profile, verify_exports

from qd2.pilots import INVENTORY, PAIRINGS, PHASES, plan, write_json
from qd2.seeds import fingerprint

MATRIX = ROOT / "configs/inventory_pilot_matrix.csv"
LENGTHS = (10, 80)
INTERVALS = (25, 50)
LEVELS = ("low", "high")


def schedule(preflight=False):
    """Generate the B2 matrix or the four archived inventory traces."""
    for r in plan(BASE, preflight=preflight):
        if r["scenario"] != INVENTORY:
            continue
        if preflight:
            yield dict(r, K_fit="" if r["pairing"] == "Q-Q" else 25, kind="preflight")
            continue
        if r["swap_of"]:
            continue
        for train in LENGTHS:
            for level in LEVELS:
                for k in ("",) if r["pairing"] == "Q-Q" else INTERVALS:
                    name = f"p4b2-{r['batch']}-{r['pairing']}-{level}-t{train}-k{k or 'na'}"
                    yield dict(
                        r,
                        run_id=name,
                        scenario="inventory_timing",
                        training=train,
                        frozen_evaluation=8,
                        exploration=level,
                        K_fit=k,
                        kind="pilot",
                    )


def matrix():
    rows = [dict(r, master_seed=2026123100 + i) for i, r in enumerate(schedule())]
    if len({r["run_id"] for r in rows}) != 60:
        raise ValueError("Expected exactly 60 distinct inventory runs")
    return rows


def admission(quote):
    entry = b1.entry_record(quote, b1.AUDIT)
    entry["smoke_table_sha256"] = b1.checked_smoke_table(
        BASE, ROOT / "results/validation/pilot_entry_smoke.csv"
    )
    b1.validate_plan(list(plan(BASE)))
    return entry


def context():
    info = b1.provenance()
    info.pop("deterministic_swap_verified")
    info["source_sha256"] = fingerprint(
        [
            info["source_sha256"],
            MATRIX.read_text(encoding="utf-8"),
            *(
                Path(__file__).with_name(name).read_text(encoding="utf-8")
                for name in ("benchmark_inventory.py", "inventory_probes.py")
            ),
        ]
    )
    info["threads"] = {
        k: os.getenv(k)
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    }
    return info


def same_archive_value(actual, expected):
    """Allow only finite float round-off across platforms. Keep discrete fields exact."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_archive_value(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same_archive_value(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(expected, float):
        return (
            isfinite(actual)
            and isfinite(expected)
            and isclose(actual, expected, rel_tol=0, abs_tol=1e-12)
        )
    return actual == expected


def verify_archive(directory):
    with ZipFile(ROOT / "results/examples/p4_b1_preflight.zip") as archive:
        for name in ("raw.jsonl", "summary.jsonl", "policies.json"):
            actual = (directory / name).read_bytes()
            expected = archive.read(directory.name + "/" + name)
            if actual == expected:
                continue
            # Never apply the archive tolerance to same-machine replay or recovery.
            lines = actual.splitlines()
            saved = expected.splitlines()
            if len(lines) != len(saved):
                raise ValueError(f"Wrong P4-B1 record count in {directory.name}/{name}")
            for i, (a, b) in enumerate(zip(lines, saved, strict=True), 1):
                if not same_archive_value(json.loads(a), json.loads(b)):
                    raise ValueError(
                        f"P4-B1 mismatch in {directory.name}/{name} line {i}"
                    )


def timed_job(row, directory, source):
    start = perf_counter()
    timing = profile(row, directory / row["run_id"], source, recovery=False)["timing"]
    return os.getpid(), start, perf_counter(), timing["result_sha256"]


def trial(rows, workers, source, expected, root):
    """Warm the same worker pool before timing four complete jobs, including I/O."""
    ctx = mp.get_context("spawn")
    ready = ctx.Queue()
    with (
        tempfile.TemporaryDirectory(dir=root) as scratch,
        ctx.Pool(workers, initializer=ready.put, initargs=(True,)) as pool,
    ):
        for _ in range(workers):
            ready.get(timeout=60)
        jobs = [(r, Path(scratch), source) for r in rows]
        start = perf_counter()
        results = pool.starmap(timed_job, jobs, chunksize=1)
        seconds = perf_counter() - start
    ready.close()
    if [job[3] for job in results] != [expected[r["run_id"]] for r in rows]:
        raise ValueError("Concurrent and serial runs differ")
    if workers == 2 and not any(
        a[0] != b[0] and max(a[1], b[1]) < min(a[2], b[2])
        for a in results
        for b in results
    ):
        raise ValueError("No overlapping jobs")
    return seconds


def concurrency(rows, timings, root, source):
    sample = [
        r
        for r in rows
        if r["kind"] == "preflight"
        or (
            r["training"] == max(LENGTHS)
            and r["K_fit"] in ("", 25)
            and (r["exploration"] == "high" or r["pairing"] == "Model-Model")
        )
    ]
    if len(sample) != 4:
        raise ValueError("Expected a balanced four-job timing probe")
    expected = {t["run_id"]: t["result_sha256"] for t in timings}
    results = []
    for repeat in range(3 if rows[0]["kind"] == "preflight" else 1):
        order = (1, 2) if (repeat + rows[0]["batch"]) % 2 == 0 else (2, 1)
        times = {w: trial(sample, w, source, expected, root) for w in order}
        results.append(
            dict(
                kind=rows[0]["kind"],
                batch=rows[0]["batch"],
                repeat=repeat,
                jobs="|".join(r["run_id"] for r in sample),
                first_workers=order[0],
                serial_s=times[1],
                parallel_s=times[2],
                speedup=times[1] / times[2],
            )
        )
    return results


def validate(rows, runs):
    if len(rows) != len(runs):
        raise ValueError("Missing or duplicate results")
    if len({r["run_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate run ID")
    for row, run in zip(rows, runs, strict=True):
        t = run["timing"]
        if (
            any(t[k] != v for k, v in row.items())
            or not all(
                isfinite(t[key]) and t[key] > 0
                for key in (
                    "peak_mib",
                    "full_s",
                    "wall_s",
                    "training_s",
                    "evaluation_s",
                )
            )
            or t["full_s"] < t["wall_s"]
            or not isclose(t["wall_s"], t["training_s"] + t["evaluation_s"])
        ):
            raise ValueError("Invalid timing or wrong seed")
        if [
            (x["run_id"], x["phase"], x["completed"], x["status"])
            for x in run["restart"]
        ] != [(row["run_id"], p, row[p] * 50, "pass") for p in PHASES]:
            raise ValueError("Missing recovery proof")
        if [(x["phase"], x["history_sha256"]) for x in run["restart"]] != [
            (x["phase"], x["history_sha256"]) for x in run["phases"]
        ]:
            raise ValueError("History mismatch")
        if [
            (x["run_id"], x["phase"], x["seat"], x["periods"]) for x in run["coverage"]
        ] != [
            (row["run_id"], p, d, row[p] * 50)
            for p in PHASES
            for d in ("dealer_0", "dealer_1")
        ]:
            raise ValueError("Incomplete coverage")
        if sum(x["refits"] or 0 for x in run["coverage"]) != t["fits"]:
            raise ValueError("Fit counts disagree")


def budget(timings, trials):
    """Worst observed cost for each cell. The two K settings are alternative scenarios."""
    for t in trials:
        if not all(
            isfinite(t[k]) and t[k] > 0 for k in ("serial_s", "parallel_s", "speedup")
        ) or not isclose(t["speedup"], t["serial_s"] / t["parallel_s"]):
            raise ValueError("Invalid throughput measurement")
    effective = max(1, min(2, min(t["speedup"] for t in trials)))
    for length in LENGTHS:
        for interval in INTERVALS:
            for pairing in PAIRINGS:
                for level in LEVELS:
                    cell = [
                        t
                        for t in timings
                        if t["training"] == length
                        and t["pairing"] == pairing
                        and t["exploration"] == level
                        and t["K_fit"] in ("", interval)
                    ]
                    slow = max(cell, key=lambda t: t["full_s"])
                    cost = slow["full_s"]
                    yield dict(
                        scope="measured_length_only_do_not_scale_linearly",
                        training=length,
                        frozen_evaluation=8,
                        K_scenario=interval,
                        pairing=pairing,
                        exploration=level,
                        seeds=len(cell),
                        slowest=slow["run_id"],
                        max_measured_s=cost,
                        max_mib=max(t["peak_mib"] for t in cell),
                        max_bytes=max(t["output_bytes"] for t in cell),
                        effective_workers=effective,
                        estimated_hours_30_runs_with_reserve=(
                            (30 * cost / effective + 1800) * 1.30 / 3600
                        ),
                    )


def tables(root, rows, runs, trials):
    validate(rows, runs)
    timings = [r["timing"] for r in runs]
    prefix = "inventory_" + rows[0]["kind"] + "_"
    outputs = dict(
        timing=timings,
        restart=[s for r in runs for s in r["restart"]],
        coverage=[s for r in runs for s in r["coverage"]],
        phases=[
            dict(run_id=r["timing"]["run_id"], **p) for r in runs for p in r["phases"]
        ],
    )
    if trials:
        outputs["concurrency"] = trials
    if rows[0]["kind"] == "pilot":
        outputs["budget"] = list(budget(timings, trials))
    for name, records in outputs.items():
        b1.save_csv(root / (prefix + name + ".csv"), records)
    message = f"{len(rows)} {rows[0]['kind']} cases."
    if trials:
        message += f" Median speedup {median(t['speedup'] for t in trials):.3f}x"
    print(message, root)


def save(path, record):
    with path.open("x", encoding="utf-8") as f:
        write_json(f, record)


def measure(root, batch=None, quote=None):
    preflight = batch is None
    entry = None if preflight else admission(quote)
    rows = (
        list(schedule(True))
        if preflight
        else [r for r in matrix() if r["batch"] == batch]
    )
    info = context()
    if not preflight and not info["revision"]:
        raise ValueError("A Git revision is required")
    root.mkdir(parents=True, exist_ok=False)
    save(root / "settings.json", dict(context=info, entry=entry, plan=rows))
    source = info["source_sha256"]
    runs = []
    try:
        for row in rows:
            dest = root / row["run_id"]
            # A fresh process isolates the high-water RSS of each measured run.
            with mp.get_context("spawn").Pool(1) as pool:
                result = pool.apply(profile, (row, dest, source))
            verify_exports(dest, result)
            if preflight:
                verify_archive(dest)
            save(dest / "metrics.json", result)
            runs.append(result)
            print(row["run_id"], "pass", flush=True)
        trials = concurrency(rows, [r["timing"] for r in runs], root, source)
        tables(root, rows, runs, trials)
        save(
            root / "completed.json",
            dict(
                context=info,
                entry=entry,
                batch=batch,
                runs=runs,
                trials=trials,
            ),
        )
    except (Exception, KeyboardInterrupt) as exc:
        save(root / "failure.json", dict(completed=len(runs), error=repr(exc)))
        raise


def verify_batch(folder, batch):
    """Only combine a complete attempt whose metrics still match its files."""
    if (folder / "failure.json").exists():
        raise ValueError("Attempt marked failed")
    for run in batch["runs"]:
        dest = folder / run["timing"]["run_id"]
        if json.loads((dest / "metrics.json").read_text("utf-8")) != run:
            raise ValueError("Batch and per-run metrics differ")
        verify_exports(dest, run)


def combine(root, folders):
    batches = [
        json.loads((p / "completed.json").read_text(encoding="utf-8")) for p in folders
    ]
    if [b["batch"] for b in batches] != [0, 1, 2]:
        raise ValueError("Supply exactly batches 0, 1 and 2 in order")
    first = batches[0]
    if not first["entry"] or any(
        b["context"] != first["context"] or b["entry"] != first["entry"]
        for b in batches
    ):
        raise ValueError("Mixed source, machine, revision or entry evidence")
    trials = [t for b in batches for t in b["trials"]]
    if [(t["kind"], t["batch"]) for t in trials] != [("pilot", i) for i in range(3)]:
        raise ValueError("Missing paired throughput measurements")
    for b in batches:
        if len(b["runs"]) != 20 or any(
            r["timing"]["batch"] != b["batch"] for r in b["runs"]
        ):
            raise ValueError("Mixed or incomplete batch")
    runs = [r for b in batches for r in b["runs"]]
    validate(matrix(), runs)
    for folder, batch in zip(folders, batches, strict=True):
        verify_batch(folder, batch)
    root.mkdir(parents=True, exist_ok=False)
    tables(root, matrix(), runs, trials)
    save(
        root / "settings.json",
        dict(context=first["context"], entry=first["entry"], plan=matrix()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--batch", type=int, choices=range(3))
    mode.add_argument("--combine", nargs=3, type=Path, metavar=("B0", "B1", "B2"))
    parser.add_argument("--entry-pass")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    b1.validate_plan(matrix(), MATRIX)
    if args.check:
        print("60 planned inventory timings, 3 seeds per setting. No runs launched.")
    elif not args.output:
        parser.error("Supply a fresh --output directory")
    elif args.combine:
        combine(args.output, args.combine)
    else:
        measure(args.output, args.batch, args.entry_pass)


if __name__ == "__main__":
    main()

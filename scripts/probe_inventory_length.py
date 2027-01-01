"""Cost-only probes at the P2-B3 length, disjoint from both pilot schedules."""

import argparse
import multiprocessing as mp
from pathlib import Path

import benchmark_inventory as bench
from inventory_probes import profile, verify_exports

from qd2.pilots import PAIRINGS
from qd2.seeds import fingerprint


def length_plan():
    """One fresh stream per pairing at high exploration and the baseline cadence."""
    rows = []
    for r in bench.schedule(preflight=True):
        if r["swap_of"]:
            continue
        rows.append(
            dict(
                r,
                kind="length",
                scenario="inventory_length_probe",
                run_id="p4b2-length-" + r["pairing"],
                master_seed=2027010100 + len(rows),
                training=1000,
                frozen_evaluation=100,
            )
        )
    if tuple(r["pairing"] for r in rows) != PAIRINGS:
        raise ValueError("Expected all three original pairings")
    return rows


def measure(root):
    rows = length_plan()
    info = bench.context()
    if not info["revision"]:
        raise ValueError("Measure from a Git checkout")
    info["source_sha256"] = fingerprint(
        [info["source_sha256"], Path(__file__).read_text(encoding="utf-8")]
    )
    root.mkdir(parents=True, exist_ok=False)
    bench.save(root / "settings.json", dict(context=info, plan=rows))
    runs = []
    try:
        for row in rows:
            dest = root / row["run_id"]
            print(row["run_id"], "started", flush=True)
            with mp.get_context("spawn").Pool(1) as pool:
                run = pool.apply(profile, (row, dest, info["source_sha256"]))
            verify_exports(dest, run)
            bench.save(dest / "metrics.json", run)
            runs.append(run)
            print(row["run_id"], run["timing"]["full_s"], flush=True)
        bench.tables(root, rows, runs, [])
    except (Exception, KeyboardInterrupt) as exc:
        bench.save(root / "failure.json", dict(completed=len(runs), error=repr(exc)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    measure(parser.parse_args().output)

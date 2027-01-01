"""P4-C2 rehearsal of B's pilot plan, with separate seeds (not pilot data).

    python scripts/rehearse_pilots.py            # writes results/pilots/crehearsal1
    python scripts/rehearse_pilots.py --seed0 2027010100 --attempt crehearsal0
                                                 # the first seed set (see the memo)

B's formal pilot batches (P4-B1 #15, P4-B2 #50) were not yet delivered, so
the P4-C2 analysis is prepared on a rehearsal built exactly the way B's runner
builds a batch (``qd2.pilots.run_pair``), in B's folder layout and manifest,
but with its own run IDs and seeds so it can never be mistaken for B's batch:

- ``no_inventory_diagnostic``: B's P4-B1 market unchanged (Q-Q, Model-Q, its
  seat swap, Model-Model; 100 training and 50 frozen episodes; 3 seeds).
- ``inventory_smoke`` market with B's P4-B2 settings for the longest-trained
  cell available on main (80 training episodes, 8 frozen, high exploration,
  K_fit 25; Q-Q, Model-Q, Model-Model; 3 seeds). Other P4-B2 cells (low
  exploration, K_fit 50) need B's unmerged P4-B2 code.

Every run is validated by P4-C1's integrity checks, including a replay of the
frozen evaluation, before any interpretation.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_pilots import provenance, write_json  # noqa: E402

from qd2.pilots import INVENTORY, plan, run_pair  # noqa: E402

BASE = json.loads((ROOT / "configs/base.json").read_text(encoding="utf-8"))
OUT = ROOT / "results/pilots"
SEED0 = 2027010200  # B: 2026123000; A's P4-A2 rehearsal: 2027010100
INVENTORY_TRAINING, INVENTORY_EVAL = 80, 8  # one P4-B2 cell (t80)


def rehearsal_rows(seed0=SEED0):
    rows = []
    for row in plan(BASE):
        if row["scenario"] == INVENTORY and row["swap_of"]:
            continue  # P4-B2's inventory matrix has no seat swaps
        new = dict(row)
        new["run_id"] = row["run_id"].replace("p4b1-pilot-", "crehearsal-")
        new["swap_of"] = row["swap_of"].replace("p4b1-pilot-", "crehearsal-")
        new["master_seed"] = row["master_seed"] - 2026123000 + seed0
        if row["scenario"] == INVENTORY:
            new["training"], new["frozen_evaluation"] = (
                INVENTORY_TRAINING,
                INVENTORY_EVAL,
            )
        rows.append(new)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--attempt", default="crehearsal1")
    parser.add_argument(
        "--seed0", type=int, default=SEED0, help="first seed (B's pilot: 2026123000)"
    )
    parser.add_argument(
        "--only", action="append", help="run IDs containing this text (tests)"
    )
    args = parser.parse_args(argv)
    if args.seed0 == 2026123000:
        parser.error("2026123000 gives B's pilot seeds; a rehearsal needs its own")
    rows = [
        r
        for r in rehearsal_rows(args.seed0)
        if not args.only or any(text in r["run_id"] for text in args.only)
    ]
    folder = args.output / args.attempt
    folder.mkdir(parents=True, exist_ok=False)
    context = provenance()
    ledger = []
    for row in rows:
        dest = folder / row["run_id"]
        dest.mkdir()
        started = perf_counter()
        details = dict(context, kind="c_rehearsal_not_pilot_data")
        record = dict(row, status="running", attempt=args.attempt, error="")
        try:
            details.update(run_pair(BASE, row, dest, context["source_sha256"]))
            record["status"] = "complete"
        except Exception as exc:  # keep the failure, as B's runner does
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        record["seconds"] = round(perf_counter() - started, 6)
        with (dest / "metadata.json").open("x", encoding="utf-8") as file:
            write_json(file, dict(details, **record))
        ledger.append(record)
        print(row["run_id"], record["status"], record["error"], flush=True)
    with (folder / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ledger[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(ledger)
    return int(any(r["status"] != "complete" for r in ledger))


if __name__ == "__main__":
    sys.exit(main())

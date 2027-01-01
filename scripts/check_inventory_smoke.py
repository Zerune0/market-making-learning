"""Profile only the published P4-A1 correctness cases, never an inventory pilot."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import audit_pilot_entry as entry
import benchmark_inventory as cost
from inventory_probes import BASE, ROOT, profile, verify_exports
from run_pilots import save_csv

from qd2.pilots import policies
from qd2.seeds import fingerprint


def cases():
    spec = json.loads(entry.CASES.read_text("utf-8"))
    learners = entry.load_learners()
    for pairing in spec["pairings"]:
        seats = pairing["seats"]
        for start in spec["starts"]:
            market = entry.start_config(BASE, start)
            row = dict(
                kind="smoke_test",
                run_id=f"p4a1-smoke-{pairing['id']}-{start['id']}",
                pairing=pairing["id"],
                scenario=start["id"],
                dealer_0=seats[0],
                dealer_1=seats[1],
                master_seed=start["master_seed"],
                swap_of="",
                horizon=50,
                training=1,
                frozen_evaluation=1,
                exploration="high",
                decay_decisions=learners["Q"][1]["decay_decisions"],
                K_fit=25 if "Model" in seats else "",
                environment_sha256=fingerprint(market),
            )
            yield row, (market, spec["stop_after_steps"])


def verify_reference(row, market, dest):
    """Verify both phases against A's original uninstrumented learner factory."""
    learners = entry.load_learners()
    seats = [row["dealer_0"], row["dealer_1"]]
    args = dict(run_id=row["run_id"], master_seed=row["master_seed"])
    steps, agents = entry.play(learners, seats, market, args)
    frozen = policies(agents)
    evaluation, _ = entry.play(learners, seats, market, args, frozen=frozen)
    exported = [
        json.loads(s) for s in (dest / "raw.jsonl").read_text("utf-8").splitlines()
    ]
    if fingerprint(steps + evaluation) != fingerprint(exported) or fingerprint(
        frozen
    ) != fingerprint(json.loads((dest / "policies.json").read_text("utf-8"))):
        raise ValueError(f"Entry replay changed {row['run_id']}")


def measure(output):
    output.mkdir(parents=True, exist_ok=False)
    info = cost.context()
    info["smoke_source_sha256"] = fingerprint(
        [
            info["source_sha256"],
            *(
                f.read_text(encoding="utf-8")
                for f in (
                    Path(__file__),
                    entry.CASES,
                    Path(entry.__file__),
                    ROOT / "fixtures/integration_cases.json",
                    ROOT / "scripts/audit_integration.py",
                )
            ),
        ]
    )
    info["scope"] = "P4-A1 smoke replay only"
    cost.save(output / "context.json", info)
    timings, coverage, checks = [], [], []
    for row, smoke in cases():
        dest = output / row["run_id"]
        with mp.get_context("spawn").Pool(1) as pool:
            run = pool.apply(
                profile, (row, dest, info["smoke_source_sha256"]), dict(smoke=smoke)
            )
        verify_exports(dest, run)
        verify_reference(row, smoke[0], dest)
        cost.save(dest / "metrics.json", run)
        timings.append(run["timing"])
        coverage.extend(run["coverage"])
        checks.extend(run["restart"])
    save_csv(output / "inventory_smoke_timing.csv", timings)
    save_csv(output / "inventory_smoke_coverage.csv", coverage)
    save_csv(output / "inventory_smoke_restart.csv", checks)
    print(f"{len(timings)} A1 replays matched, {len(checks)} restart checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    measure(parser.parse_args().output)

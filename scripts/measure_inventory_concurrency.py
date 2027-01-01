"""Repeat B2's three length probes with one and two workers using their original streams."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def measure(checkout, output):
    # The measurement checkout contains the exact B2 runner and its saved timing table.
    sys.path.insert(0, str(checkout.resolve() / "scripts"))
    import benchmark_inventory as bench
    import probe_inventory_length as length

    folder = checkout / "results/performance"
    evidence = json.loads((folder / "inventory_length_evidence.json").read_text())
    path = folder / "inventory_length_timing.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != evidence["sha256"][path.name]:
        raise ValueError("Timing CSV differs from the B2 archive")
    rows = length.length_plan()
    if rows != evidence["plan"]:
        raise ValueError("Unexpected length schedule")
    info = bench.context()
    info["source_sha256"] = bench.fingerprint(
        [info["source_sha256"], Path(length.__file__).read_text(encoding="utf-8")]
    )
    if any(info[k] != v for k, v in evidence["context"].items() if k != "revision"):
        raise ValueError("Rebenchmark on this machine before comparing elapsed times")
    saved = bench.b1.read_csv(path)
    expected = {t["run_id"]: t["result_sha256"] for t in saved}
    for r, t in zip(rows, saved, strict=True):
        if any(str(v) != t[k] for k, v in r.items()):
            raise ValueError("Plan and timing record disagree")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        context=info,
        reference_revision=evidence["context"]["revision"],
        timing_sha256=digest,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        results=expected,
        seconds={},
    )
    for workers in (1, 2):
        elapsed = bench.trial(rows, workers, info["source_sha256"], expected, output)
        print(f"{workers} workers: {elapsed:.3f} s", flush=True)
        report["seconds"][str(workers)] = elapsed
        bench.save(output / f"workers_{workers}.json", report)
    report["speedup"] = report["seconds"]["1"] / report["seconds"]["2"]
    bench.save(output / "throughput.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.checkout, args.output)

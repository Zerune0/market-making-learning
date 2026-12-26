"""P2-C3: time the known-model oracle (cached vs uncached) and export debug tables.

Fit-free: transitions come from the true law in the config. Online fitting
(P3-C1) and estimated-model planning (P3-C2) add cost that is not measured here.

Grid: base law; inventory bounds +-2 (the study's 25 states), +-4 and +-6 (timing
only, scaled copies of the config); horizons 3, 10, 50, 100, 200; opponents
fixed id 4 and uniform over nine ids. Cached solves are repeated (median
reported); the uncached reference (qd2.planning.solve) runs once per cell.
Every state value, Q-value, policy and tie set is compared with it.

    python scripts/benchmark_planner.py
    python scripts/benchmark_planner.py --quick     # small grid, local file
"""

import argparse
import copy
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.oracle import Oracle, solve_cached  # noqa: E402
from qd2.planning import solve  # noqa: E402
from qd2.seeds import fingerprint  # noqa: E402

TOLERANCE = 1e-12
LOOKUPS = 100_000
FIELDS = (
    "opponent",
    "inventory_bound",
    "states",
    "horizon",
    "actions",
    "opponent_actions",
    "cache_entries",
    "cached_branch_rows",
    "repeats",
    "transition_seconds",
    "backward_seconds",
    "cached_solve_seconds",
    "uncached_solve_seconds",
    "speedup",
    "lookup_microseconds",
    "python_peak_bytes",
    "max_abs_q_diff",
    "max_abs_v_diff",
    "ties_identical",
    "policy_identical",
    "passed",
    "python",
    "platform",
    "machine",
    "processor",
    "logical_cores",
    "source_revision",
    "source_sha256",
    "base_config_sha256",
)


def git_revision():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return out.stdout.strip() + ("+uncommitted" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def scaled(envelope, bound, horizon):
    e = copy.deepcopy(envelope)
    e["public_config"]["inventory_bounds"] = [-bound, bound]
    e["public_config"]["horizon"] = horizon
    return e


def measure(envelope, opponent, repeats):
    if repeats < 1:
        raise ValueError("At least one repeat is required")
    samples = []
    for _ in range(repeats):
        result, timing = solve_cached(envelope, opponent)
        samples.append(timing)
    med = {
        k: statistics.median(t[k] for t in samples)
        for k in ("transition_seconds", "backward_seconds", "solve_seconds")
    }
    tracemalloc.start()
    try:
        solve_cached(envelope, opponent)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    oracle = Oracle(envelope, opponent)
    low, high = oracle.model.bounds
    span, H = high - low + 1, oracle.model.horizon
    # Traverse state pairs within each layer, including when H is a multiple of span.
    queries = [
        (low + n % span, low + (n // span) % span, 1 + (n // (span * span)) % H)
        for n in range(LOOKUPS)
    ]
    t0 = time.perf_counter()
    for i, j, h in queries:
        oracle.action(i, j, h)
    lookup = (time.perf_counter() - t0) / LOOKUPS * 1e6

    row = {
        "cache_entries": timing["cache_entries"],
        "cached_branch_rows": timing["cached_branch_rows"],
        "repeats": repeats,
        "transition_seconds": f"{med['transition_seconds']:.6f}",
        "backward_seconds": f"{med['backward_seconds']:.6f}",
        "cached_solve_seconds": f"{med['solve_seconds']:.6f}",
        "lookup_microseconds": f"{lookup:.3f}",
        "python_peak_bytes": peak,
    }
    t0 = time.perf_counter()
    ref = solve(envelope, opponent)
    uncached = time.perf_counter() - t0
    q_diff = max(
        abs(result["Q"][h][state][a] - ref["Q"][h][state][a])
        for h in ref["Q"]
        for state in ref["Q"][h]
        for a in range(9)
    )
    v_diff = max(
        abs(result["V"][h][state] - ref["V"][h][state])
        for h in ref["V"]
        for state in ref["V"][h]
    )
    same_policy = result["policy"] == ref["policy"]
    same_ties = result["ties"] == ref["ties"]
    row.update(
        uncached_solve_seconds=f"{uncached:.6f}",
        speedup=f"{uncached / med['solve_seconds']:.2f}",
        max_abs_q_diff=f"{q_diff:.3e}",
        max_abs_v_diff=f"{v_diff:.3e}",
        policy_identical=same_policy,
        ties_identical=same_ties,
        passed=q_diff <= TOLERANCE
        and v_diff <= TOLERANCE
        and same_policy
        and same_ties,
    )
    return row


def write_summary(path, rows, host):
    """Summarize the measured grid, including scaled timing-only cases."""
    lines = [
        "# Planner timing summary (generated by scripts/benchmark_planner.py)",
        "",
        f"Measured on {host['platform']}, {host['machine']}, "
        f"{host['logical_cores']} logical cores, Python {host['python']}. "
        f"Source revision `{host['source_revision']}`.",
        "",
        f"Compared all {len(rows)} cells with uncached solves. "
        f"{sum(r['passed'] for r in rows)} passed the 1e-12 absolute value tolerance "
        "and exact policy and tie checks.",
        "",
        "| Opponent | States | H | Transitions (s) | Cached solve (s) "
        "| Uncached solve (s) | Speed-up | Lookup (us) | Python peak (MB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        unc = r["uncached_solve_seconds"]
        unc = f"{float(unc):.4f}" if unc else "not run"
        lines.append(
            f"| {r['opponent']} | {r['states']} | {r['horizon']} "
            f"| {float(r['transition_seconds']):.4f} "
            f"| {float(r['cached_solve_seconds']):.4f} | {unc} "
            f"| {r['speedup'] or '-'} | {float(r['lookup_microseconds']):.2f} "
            f"| {r['python_peak_bytes'] / 1e6:.1f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--source-revision", default=None)
    args = parser.parse_args(argv)

    if args.repeats < 1:
        parser.error("--repeats must be positive")

    if args.quick:
        bounds, horizons, opponents = (2,), (3, 10), (4,)
        default_out = ROOT / "results/local/planner_timing_quick.csv"
    else:
        bounds, horizons, opponents = (2, 4, 6), (3, 10, 50, 100, 200), (4, "uniform")
        default_out = ROOT / "results/performance/planner_timing.csv"
    out = args.output if args.output else default_out
    if not out.is_absolute():
        out = ROOT / out

    summary = out.with_name(out.stem + "_summary.md")
    official = ROOT / "results/performance/planner_timing.csv"
    exports = {
        name: ROOT / f"results/validation/oracle_{name}_v1.json"
        for name in ("debug", "base")
    }

    def same_file(a, b):
        return a.resolve() == b.resolve() or (
            a.exists() and b.exists() and a.samefile(b)
        )

    official_summary = official.with_name("planner_timing_summary.md")
    protected = [official, official_summary, *exports.values()]
    if args.quick or not same_file(out, official):
        for target in (out, summary):
            if any(same_file(target, saved) for saved in protected):
                parser.error(
                    "Choose a local output path separate from published evidence"
                )

    base = json.loads((ROOT / "configs/base.json").read_text(encoding="utf-8"))
    sources = (
        "src/qd2/planning.py",
        "src/qd2/oracle.py",
        "scripts/benchmark_planner.py",
    )
    host = {
        "base_config_sha256": fingerprint(base),
        "source_sha256": fingerprint(
            {p: (ROOT / p).read_text(encoding="utf-8") for p in sources}
        ),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cores": os.cpu_count(),
        "source_revision": args.source_revision or git_revision(),
    }
    rows = []
    for opponent in opponents:
        for bound in bounds:
            for horizon in horizons:
                env = scaled(base, bound, horizon)
                row = measure(env, opponent, args.repeats)
                row.update(
                    opponent=opponent,
                    inventory_bound=bound,
                    states=(2 * bound + 1) ** 2,
                    horizon=horizon,
                    actions=9,
                    opponent_actions=9 if opponent == "uniform" else 1,
                    **host,
                )
                rows.append(row)
                print(
                    f"opp={opponent!s:<7} bound={bound} H={horizon:<3} "
                    f"cached {row['cached_solve_seconds']}s "
                    f"(transitions {row['transition_seconds']}s) "
                    f"uncached {row['uncached_solve_seconds'] or '-'}s "
                    f"diff {row['max_abs_q_diff'] or '-'} "
                    f"lookup {row['lookup_microseconds']}us"
                )

    failed = [r for r in rows if not r["passed"]]
    if failed and same_file(out, official):
        print(
            f"{len(failed)} comparisons failed. Keeping published artifacts unchanged."
        )
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows, {len(failed)} failed)")
    write_summary(summary, rows, host)
    print(f"wrote {summary}")

    if not args.quick and args.output is None:
        for name, path in exports.items():
            config = f"configs/{name}.json"
            envelope = json.loads((ROOT / config).read_text(encoding="utf-8"))
            Oracle(envelope, opponent=4, config_path=config).export(path)
            print(f"wrote {path.relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

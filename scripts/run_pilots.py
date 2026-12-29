"""Check P4-B1, run isolated development checks, or release one approved batch."""

import argparse
import csv
import json
import platform
import re
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_experiment import check_debug, revision, setup_case  # noqa: E402

from qd2.env import load_config  # noqa: E402
from qd2.pilots import agents_for, paired_deltas, plan, run_pair, write_json  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402
from qd2.seeds import fingerprint  # noqa: E402

MANIFEST = ROOT / "configs/pilot_manifest.csv"
AUDIT = ROOT / "docs/validation/pilot_entry_audit.md"


def verify_replay():
    outputs = []
    for case in ("fixed", "swap"):
        env, cfg, agents, fixture = setup_case(
            load_config(ROOT / "configs/debug.json"), case
        )
        ((rows, summary),) = run_episodes(
            env, agents, cfg, run_id="p4b1-" + case, master_seed=0, fixture=fixture
        )
        outputs.append((case, rows, summary, None))
    check_debug(outputs)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def pending(row):
    return dict(
        row, status="pending_entry", attempt="", output="", seconds="", error=""
    )


def validate_plan(rows, path=MANIFEST):
    expected = [{k: str(v) for k, v in row.items()} for row in rows]
    if read_csv(path) != expected:
        raise ValueError("Manifest differs from the declared schedule or environment")


def entry_record(quote, audit):
    """The operator must identify A's explicit decision in the actual report."""
    if not quote or not audit.is_file():
        raise ValueError("P4-A1 entry PASS required before running a pilot batch")
    report = audit.read_text(encoding="utf-8")
    if re.search(
        r"(?im)^\s*(?:overall|(?:pilot )?entry|p4-b1|p4-a1)\b[^\n]*\b"
        r"(?:block(?:ed)?|fail(?:ed)?|hold|pending|no[- ]go|not (?:approved|ready))\b",
        re.sub(r"[*#`|_]", " ", report),
    ):
        raise ValueError("Conflicting or negative entry decision")
    decision = re.sub(r"[*#`|_]", " ", quote).strip()
    if quote not in report.splitlines() or not re.fullmatch(
        r"(?:overall|(?:pilot )?entry|p4-b1|p4-a1)(?:\s+(?:decision|status|verdict))?"
        r"[\s:=-]+(?:pass|approved|go)\.?",
        decision,
        re.I,
    ):
        raise ValueError("Expected A's exact affirmative entry decision line")
    return dict(decision=quote, report_sha256=fingerprint(report), report=report)


def provenance():
    files = [
        *ROOT.glob("src/qd2/**/*.py"),
        Path(__file__),
        ROOT / "scripts/run_experiment.py",
    ]
    return dict(
        revision=revision(),
        source_sha256=fingerprint(
            {
                p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
                for p in files
            }
        ),
        python=platform.python_version(),
        platform=platform.platform(),
        machine_id=fingerprint(platform.node())[:12],
        dependencies={
            versioned.split("==")[0]: version(versioned.split("==")[0])
            for versioned in (ROOT / "requirements.txt").read_text().splitlines()
            if "==" in versioned
        },
        deterministic_swap_verified=True,
    )


def execute(
    base, output, attempt, *, batch=None, with_model=False, quote=None, audit=AUDIT
):
    """Maintain an append-only attempt history. Run sequentially with one writer."""
    preflight = batch is None
    entry = None
    if preflight:
        rows = list(plan(base, preflight=True, q_only=not with_model))
    else:
        entry = entry_record(quote, audit)
        rows = list(plan(base))
        validate_plan(rows)
        try:
            agents_for(next(r for r in rows if r["pairing"] == "Model-Q"))
        except ImportError as exc:
            raise ValueError("P3-C2 model agent is unavailable") from exc
    verify_replay()
    if not attempt.isalnum():
        raise ValueError("Use an alphanumeric attempt ID")
    context = provenance()
    if not preflight and context["revision"] is None:
        raise ValueError("Pilot execution requires a Git revision")
    folder = output / attempt
    index = (folder if preflight else output) / "manifest.csv"
    ledger = read_csv(index) if index.exists() else [pending(r) for r in rows]
    by_id = {r["run_id"]: r for r in ledger}
    if set(by_id) != {r["run_id"] for r in rows} or any(
        str(by_id[r["run_id"]][k]) != str(v) for r in rows for k, v in r.items()
    ):
        raise ValueError("Attempt history does not match the plan")
    folder.mkdir(parents=True, exist_ok=False)
    if entry:
        with (folder / "entry.json").open("x", encoding="utf-8") as file:
            write_json(file, entry)
    failures = 0
    for row in rows:
        run_id = row["run_id"]
        previous = by_id[run_id]
        if not preflight and row["batch"] != batch:
            continue
        if previous["status"] == "complete":
            continue
        dest = folder / run_id
        dest.mkdir()
        if previous["status"] == "pending_entry":
            ledger.remove(previous)
        record = dict(
            pending(row),
            status="running",
            attempt=attempt,
            output=dest.relative_to(index.parent).as_posix(),
        )
        by_id[run_id] = record
        ledger.append(record)
        save_csv(index, ledger)
        started = perf_counter()
        details = dict(
            context,
            kind="preflight" if preflight else "pilot",
            entry_sha256=fingerprint(entry) if entry else None,
        )
        try:
            details.update(run_pair(base, row, dest, context["source_sha256"]))
            if row["swap_of"]:
                original = by_id[row["swap_of"]]
                if original["status"] != "complete":
                    raise ValueError("Original mixed run incomplete")
                prior = index.parent / original["output"]
                info = json.loads((prior / "metadata.json").read_text(encoding="utf-8"))
                if info["source_sha256"] != context["source_sha256"]:
                    raise ValueError("Cannot compare seats across code versions")
                details["swap_minus_original_per_period"] = paired_deltas(
                    prior, dest, row
                )
            record["status"] = "complete"
        except (Exception, KeyboardInterrupt) as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            failures += 1
            if isinstance(exc, KeyboardInterrupt):
                raise
        finally:
            record["seconds"] = round(perf_counter() - started, 6)
            with (dest / "metadata.json").open("x", encoding="utf-8") as file:
                write_json(file, dict(details, **record))
            save_csv(index, ledger)
            print(run_id, record["status"], record["error"], flush=True)
    print(index)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--batch", type=int, choices=range(3))
    parser.add_argument(
        "--with-model", action="store_true", help="Include P3-C2 in preflight"
    )
    parser.add_argument("--attempt")
    parser.add_argument(
        "--entry-pass", help="Exact overall PASS line from A's entry audit"
    )
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    base = load_config(ROOT / "configs/base.json")
    if args.check:
        validate_plan(list(plan(base)))
        verify_replay()
        print(
            "Verified 18 independent pilots, 6 matched swaps and A3 replay. No pilots run."
        )
        return 0
    if not args.attempt:
        parser.error("Supply a fresh --attempt label")
    if args.preflight:
        output = args.output or ROOT / "results/preflight"
        return execute(base, output, args.attempt, with_model=args.with_model)
    output = args.output or ROOT / "results/pilots"
    return execute(
        base,
        output,
        args.attempt,
        batch=args.batch,
        quote=args.entry_pass,
        audit=args.audit,
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))

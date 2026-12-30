"""P4-B1 admission, common streams, persisted evidence and attempt history."""

import json
import sqlite3
import sys
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_pilots as cli  # noqa: E402

from qd2.agents.base import DEALERS  # noqa: E402
from qd2.benchmarks import simulator_projection  # noqa: E402
from qd2.checkpoint import open_journal  # noqa: E402
from qd2.env import MarketEnvironment, load_config  # noqa: E402
from qd2.pilots import PHASES, STATIC, agents_for, plan  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402
from qd2.seeds import fingerprint  # noqa: E402

BASE = load_config(ROOT / "configs/base.json")


def test_plan_and_seed_separation(tmp_path):
    rows = list(plan(BASE))
    cli.verify_replay()
    cli.validate_plan(rows)
    independent = {r["run_id"]: r for r in rows if not r["swap_of"]}
    seeds = {r["master_seed"] for r in independent.values()}
    assert len(seeds) == len(independent) == 18
    assert len({r["run_id"] for r in rows}) == 24
    assert seeds.isdisjoint(r["master_seed"] for r in plan(BASE, preflight=True))
    for row in rows:
        assert row["training"] * row["horizon"] == 100
        assert row["frozen_evaluation"] * row["horizon"] == 50
        if row["swap_of"]:
            original = independent[row["swap_of"]]
            assert row["master_seed"] == original["master_seed"]
            assert row["dealer_0"] == original["dealer_1"]
            assert row["dealer_1"] == original["dealer_0"]
            assert row["pairing"] == "Model-Q"
    path = tmp_path / "changed.csv"
    cli.save_csv(path, rows[:-1] + [rows[0]])
    with pytest.raises(ValueError, match="Manifest"):
        cli.validate_plan(rows, path)


def test_only_exact_static_projection_is_admitted():
    cfg = simulator_projection(BASE)
    row = next(plan(BASE, preflight=True))

    def run(**kwargs):
        return list(
            run_episodes(
                MarketEnvironment(allow_unapproved_fixture=True),
                agents_for(row),
                cfg,
                run_id="test",
                master_seed=1,
                **kwargs,
            )
        )

    with pytest.raises(ValueError, match="approved settings"):
        run()
    for key in ("fee", "inventory_penalty", "liquidation_cost", "horizon"):
        original = deepcopy(cfg["public_config"])
        cfg["public_config"][key] += 1
        with pytest.raises(ValueError, match="static projection"):
            run(static_source=BASE)
        cfg["public_config"] = original
    with pytest.raises(ValueError, match="static projection"):
        run(static_source=BASE, fixture=True)
    assert len(run(static_source=BASE)[0][0]) == 1


def test_entry_decision_required_before_any_pilot(tmp_path):
    path = tmp_path / "audit.md"
    quote = "**Overall decision**: PASS"
    for report in [
        None,
        "Q-Q PASS",
        "Overall decision: BLOCK",
        quote + "\nEntry: HOLD",
    ]:
        if report:
            path.write_text(report, encoding="utf-8")
        with pytest.raises(ValueError, match="entry|PASS"):
            cli.execute(BASE, tmp_path, "a", batch=0, quote=quote, audit=path)
        assert not (tmp_path / "a").exists()
    path.write_text(quote, encoding="utf-8")
    assert cli.entry_record(quote, path)["report_sha256"] == fingerprint(quote)
    with pytest.raises(ValueError, match="entry"):
        cli.entry_record("", path)


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_preflight_and_persisted_state(tmp_path):
    with_model = True
    assert cli.execute(BASE, tmp_path, "a", with_model=with_model) == 0
    folder = tmp_path / "a"
    manifest = cli.read_csv(folder / "manifest.csv")
    assert len(manifest) == 8
    report = cli.read_csv(folder / "diagnostics.csv")
    indexed = {(r["run_id"], r["phase"], r["seat"]): r for r in report}
    assert len(report) == len(indexed) == 32
    for record in manifest:
        assert record["status"] == "complete"
        directory = folder / record["output"]
        raw = read_lines(directory / "raw.jsonl")
        summaries = read_lines(directory / "summary.jsonl")
        (metadata,) = read_lines(directory / "metadata.json")
        (settings,) = read_lines(directory / "settings.json")
        (policies,) = read_lines(directory / "policies.json")
        assert metadata["kind"] == "preflight" and metadata["frozen_verified"]
        assert metadata["settings_sha256"] == fingerprint(settings)
        assert {r["run_id"] for r in raw} == {record["run_id"]}
        assert settings["stream_id"] == (record["swap_of"] or record["run_id"])
        if record["swap_of"]:
            assert set(metadata["swap_minus_original_per_period"]) == set(PHASES)
        for phase in PHASES:
            steps = [r for r in raw if r["mode"] == phase]
            totals = [r for r in summaries if r["mode"] == phase]
            assert len(steps) == int(record[phase]) * int(record["horizon"])
            assert len(totals) == int(record[phase])
            with closing(sqlite3.connect(directory / f"{phase}.sqlite")) as db:
                restart = json.loads(
                    db.execute("select body from restart").fetchone()[0]
                )
                assert restart["completed"] == len(steps)
                assert [
                    json.loads(r)
                    for (r,) in db.execute("select raw from history order by seq")
                ] == steps
                if phase == "frozen_evaluation":
                    assert restart["identity"]["settings"][
                        "frozen_hash"
                    ] == fingerprint(policies)
            for d in DEALERS:
                diag = indexed[record["run_id"], phase, d]
                assert diag["learner"] == record[d]
                for side in ("bid", "ask"):
                    quotes = [r["feedback"]["realized_quotes"][d] for r in steps]
                    for k in (1, 2, 3):
                        assert int(diag[f"{side}_offset_{k}"]) == sum(
                            q[f"{side}_price"] is not None and q[f"{side}_offset"] == k
                            for q in quotes
                        )
                if phase == "training" and record[d] == "Model":
                    history = policies[d]["fills"]["history"]
                    assert int(diag["refits"]) == len(history)
                    for k, label in [(0, "accepted"), (2, "reused"), (3, "prior")]:
                        assert int(diag[label]) == sum(
                            f["fallback_rung"] == k for f in history
                        )
                    assert (diag["no_accepted_fit"] == "True") == (
                        int(diag["accepted"]) == 0
                    )
                else:
                    assert not diag["refits"]
                if record["swap_of"]:
                    assert (
                        float(diag["swap_delta_fill"])
                        == metadata["swap_minus_original_per_period"][phase][record[d]][
                            "fill"
                        ]
                    )
            for r in steps:
                for d in DEALERS:
                    item = r["dealers"][d]
                    if record["scenario"] == STATIC:
                        assert item["state"] == [0, 0, 1] and item["next_state"] == [
                            0,
                            0,
                            0,
                        ]
                        assert item["reward"] == pytest.approx(
                            item["profit"], abs=1e-10, rel=0
                        )
                        assert item["penalty"] == item["liquidation"] == 0
                    if phase == "frozen_evaluation":
                        assert item["epsilon"] == 0 and not item["exploration_flag"]
        if record["scenario"] != STATIC:
            assert len(raw) == 100 and settings["environment"] == BASE
    with pytest.raises(FileExistsError):
        cli.execute(BASE, tmp_path, "a", with_model=with_model)


def test_swap_reverses_policy_streams_and_binds_checkpoint(tmp_path):
    row = next(plan(BASE, preflight=True, q_only=True))
    cfg = simulator_projection(BASE)

    def run(run_id, swap_of=None, journal=None):
        return list(
            run_episodes(
                MarketEnvironment(allow_unapproved_fixture=True),
                agents_for(row),
                cfg,
                run_id=run_id,
                master_seed=11,
                episodes=8,
                static_source=BASE,
                swap_of=swap_of,
                journal=journal,
            )
        )

    original = run("a")
    path = tmp_path / "swap.sqlite"
    with open_journal(path, source="test") as journal:
        swapped = run("b", "a", journal)
    for (rows, _), (mirrors, _) in zip(original, swapped, strict=True):
        a, b = rows[0], mirrors[0]
        assert a["run_id"] != b["run_id"]
        assert a["feedback"]["order_side"] == b["feedback"]["order_side"]
        for d, rival in zip(DEALERS, DEALERS[::-1], strict=True):
            assert (
                a["dealers"][d]["exploration_flag"]
                == b["dealers"][rival]["exploration_flag"]
            )
    for d, rival in zip(DEALERS, DEALERS[::-1], strict=True):
        assert (
            original[0][0][0]["dealers"][d]["action_id"]
            == swapped[0][0][0]["dealers"][rival]["action_id"]
        )
    with open_journal(path, source="test", resume=True) as journal:
        with pytest.raises(ValueError, match="Incompatible"):
            run("b", "other", journal)


def test_failure_and_retry_ledger_without_starting_pilots(tmp_path, monkeypatch):
    # Mock every execution. Only the ledger and admission code run here.
    path = tmp_path / "audit.md"
    path.write_text("Overall: PASS", encoding="utf-8")
    calls = []

    def simulated_run(base, row, directory, source):
        calls.append(row["run_id"])
        if len(calls) == 1:
            raise RuntimeError("planted failure")
        return {}

    monkeypatch.setattr(cli, "checked_smoke_table", lambda *args: "fixture")
    monkeypatch.setattr(cli, "agents_for", lambda row: {})
    monkeypatch.setattr(cli, "run_pair", simulated_run)
    monkeypatch.setattr(cli, "paired_deltas", lambda *args: {})
    monkeypatch.setattr(cli, "revision", lambda: "test")

    def attempt(label):
        return cli.execute(
            BASE, tmp_path, label, batch=0, quote="Overall: PASS", audit=path
        )

    assert attempt("first") == 1 and len(calls) == 8
    assert attempt("second") == 0 and calls[8:] == calls[:1]
    records = cli.read_csv(tmp_path / "manifest.csv")
    assert sum(r["status"] == "complete" for r in records) == 8
    assert sum(r["status"] == "pending_entry" for r in records) == 16
    failed, retry = [r for r in records if r["run_id"] == calls[0]]
    assert "planted failure" in failed["error"] and failed["status"] == "failed"
    assert retry["master_seed"] == failed["master_seed"]
    assert retry["output"] != failed["output"]


def test_smoke_evidence_must_match_the_code_and_run_set(tmp_path):
    from sign_off_integration import interface_version

    rows = cli.read_csv(ROOT / "results/validation/pilot_entry_smoke.csv")
    path = tmp_path / "smoke.csv"
    # Test the validator on a copy. Neither the report nor A's table is edited.
    version = interface_version()
    for row in rows:
        row["interface_sha256"] = version
    cli.save_csv(path, rows)
    assert cli.checked_smoke_table(BASE, path) == fingerprint(rows)
    for key, value in [
        ("status", "fail"),
        ("config_sha256", "stale"),
        ("interface_sha256", "stale"),
    ]:
        cli.save_csv(path, [{**rows[0], key: value}, *rows[1:]])
        with pytest.raises(ValueError, match="stale"):
            cli.checked_smoke_table(BASE, path)
    cli.save_csv(path, [r for r in rows if r["check"] != "pilot_logs"])
    with pytest.raises(ValueError, match="Incomplete"):
        cli.checked_smoke_table(BASE, path)

"""P4-B2. Keep real pilot seeds reserved. Only replay P4-B1 development cases."""

import math
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_inventory as cli  # noqa: E402
import inventory_probes as probes  # noqa: E402

from qd2.pilots import plan, run_pair  # noqa: E402

PREFLIGHT = list(cli.schedule(True))


def test_matrix():
    rows = cli.matrix()
    cli.b1.validate_plan(rows, cli.MATRIX)
    assert len(rows) == len({r["master_seed"] for r in rows}) == 60
    assert Counter(r["batch"] for r in rows) == {0: 20, 1: 20, 2: 20}
    cells = Counter(
        (r["training"], r["exploration"], r["pairing"], r["K_fit"]) for r in rows
    )
    assert len(cells) == 20 and set(cells.values()) == {3}
    reserved = {r["master_seed"] for r in [*plan(probes.BASE), *PREFLIGHT]}
    for r in rows:
        assert r["master_seed"] not in reserved and r["frozen_evaluation"] == 8
        assert r["K_fit"] in (("",) if r["pairing"] == "Q-Q" else (25, 50))
        if r["pairing"] == "Model-Q":
            assert r[f"dealer_{r['batch'] % 2}"] == "Model"
        for d, a in probes.agents_for(r).items():
            assert a.decay == 40 * r["training"]
            assert (a.start, a.end) == (
                (0.1, 0.01) if r["exploration"] == "low" else (0.3, 0.05)
            )
            if r[d] == "Model":
                assert a.K_fit == r["K_fit"]


def test_admission_precedes_output(tmp_path, monkeypatch):
    path = tmp_path / "audit.md"
    path.write_text("**Overall decision:** HOLD")
    monkeypatch.setattr(cli.b1, "AUDIT", path)
    with pytest.raises(ValueError, match="negative"):
        cli.measure(tmp_path / "blocked", 0, "**Overall decision:** PASS")
    assert not (tmp_path / "blocked").exists()


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    path = tmp_path_factory.mktemp("preflight")
    return path, [probes.profile(r, path / r["run_id"], "test") for r in PREFLIGHT]


def test_unmodified_b1_outputs_and_restart(replay):
    root, runs = replay
    cli.validate(PREFLIGHT, runs)
    for row, run in zip(PREFLIGHT, runs, strict=True):
        other = root / ("reference-" + row["run_id"])
        other.mkdir()
        run_pair(
            probes.BASE,
            {k: v for k, v in row.items() if k not in ("K_fit", "kind")},
            other,
            "test",
        )
        for name in ("raw.jsonl", "summary.jsonl", "policies.json"):
            assert (root / row["run_id"] / name).read_bytes() == (
                other / name
            ).read_bytes()
        for rec in run["restart"]:
            assert (rec["cut"], rec["completed"], rec["rng_streams"]) == (37, 50, 10)
            assert rec["state_restore_s"] > 0 and rec["journal_load_s"] > 0
        for p in run["phases"]:
            assert p["wall_s"] == pytest.approx(
                sum(p[k + "_s"] for k in probes.TIMERS) + p["remaining_s"]
            )
            assert p["remaining_s"] >= 0 and min(p["journal_s"], p["export_s"]) > 0
        assert run["phases"][1]["q_update_s"] == run["phases"][1]["fits"] == 0
        models = row["pairing"].count("Model")
        assert run["timing"]["fits"] == 2 * models
        assert run["timing"]["planner_calls"] == 4 * models


def test_coverage_and_held_out_scores(replay):
    _, runs = replay
    for run in runs:
        for c in run["coverage"]:
            assert c["conditional_id_coverage"] == pytest.approx(1 / 9)
            if c["phase"] == "training":
                assert c["brier"] == c["eval_steps_unseen_in_train"] == ""
                if c["learner"] == "Model":
                    assert 0 <= c["refit_tv_mean"] == c["refit_tv_last"] <= 1
            else:
                assert 0 <= c["eval_steps_unseen_in_train"] <= 50
                assert c["refit_tv_mean"] == ""
                if c["learner"] == "Model":
                    assert 0 <= c["brier"] <= 2 and c["log_loss"] >= 0
                    assert c["brier"] == pytest.approx(
                        (c["brier_first"] + c["brier_last"]) / 2
                    )
                else:
                    assert c["brier"] == ""


def test_reject_lost_duplicate_and_corrupt_records(replay):
    _, runs = replay
    for changed in (runs[:-1], [runs[0], *runs[:-1]]):
        with pytest.raises(ValueError):
            cli.validate(PREFLIGHT, changed)
    for name, key, value in (
        ("restart", "history_sha256", "bad"),
        ("coverage", "periods", 45),
        ("restart", "status", "failed"),
    ):
        changed = deepcopy(runs)
        changed[0][name][0][key] = value
        with pytest.raises(ValueError):
            cli.validate(PREFLIGHT, changed)


def test_detect_cache_corruption_at_restore(tmp_path, monkeypatch):
    original = probes.ModelBasedAgent.restore

    def corrupt(self, saved):
        original(self, saved)
        self.V[1, 0, 0] += 1

    monkeypatch.setattr(probes.ModelBasedAgent, "restore", corrupt)
    with pytest.raises(ValueError, match="planner cache"):
        probes.profile(PREFLIGHT[1], tmp_path / "case", "test")


def test_forecast_uses_maximum_and_reserve():
    # Synthetic costs only. The slowest replicate is deliberately in the middle.
    rows = [
        dict(r, full_s=[2, 7, 4][r["batch"]], peak_mib=80, output_bytes=100)
        for r in cli.matrix()
    ]
    trials = [dict(serial_s=x, parallel_s=1, speedup=x) for x in [2, 1.25, 1.7]]
    scenarios = list(cli.budget(rows, trials))
    assert len(scenarios) == 24
    for cell in scenarios:
        assert cell["seeds"] == 3 and cell["max_measured_s"] == 7
        assert cell["effective_workers"] == 1.25
        assert math.isclose(
            cell["estimated_hours_30_runs_with_reserve"],
            (30 * 7 / 1.25 + 1800) * 1.3 / 3600,
        )
    trials[0]["speedup"] = float("nan")
    with pytest.raises(ValueError, match="throughput"):
        list(cli.budget(rows, trials))


def test_preflight_cannot_be_combined_as_pilot(tmp_path):
    cli.save(tmp_path / "completed.json", {"batch": None})
    with pytest.raises(ValueError, match="batches"):
        cli.combine(tmp_path / "pool", [tmp_path] * 3)
    assert not (tmp_path / "pool").exists()


@pytest.mark.parametrize(
    "damage",
    [
        "duplicate",
        "missing",
        "summary",
        "wrong_phase",
        "exploration",
        "reward",
        "policy",
    ],
)
def test_exports_must_match_both_histories(replay, tmp_path, damage):
    import json
    import shutil

    root, runs = replay
    run = runs[1]
    for name in ("raw.jsonl", "summary.jsonl", "policies.json"):
        shutil.copyfile(root / run["timing"]["run_id"] / name, tmp_path / name)
    probes.verify_exports(tmp_path, run)
    raw = tmp_path / "raw.jsonl"
    lines = raw.read_text().splitlines()
    if damage == "duplicate":
        lines.append(lines[-1])
    elif damage == "missing":
        lines.pop()
    elif damage == "summary":
        (tmp_path / "summary.jsonl").write_text("{}\n")
    elif damage == "policy":
        (tmp_path / "policies.json").write_text("{}\n")
    else:
        row = json.loads(lines[-1])
        if damage == "wrong_phase":
            row["mode"] = "training"
        elif damage == "exploration":
            row["dealers"]["dealer_0"]["exploration_flag"] = True
        else:
            row["dealers"]["dealer_0"]["reward"] += 0.1
        lines[-1] = json.dumps(row, sort_keys=True, separators=(",", ":"))
    raw.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        probes.verify_exports(tmp_path, run)


def test_broken_attempt_is_never_aggregated(tmp_path):
    cli.save(tmp_path / "failure.json", dict(error="interrupted"))
    with pytest.raises(ValueError, match="marked failed"):
        cli.verify_batch(tmp_path, dict(runs=[]))


def test_a1_seeds_stay_separate_and_match_reference(tmp_path):
    import check_inventory_smoke as smoke

    cases = list(smoke.cases())
    assert len({r["run_id"] for r, _ in cases}) == len(cases) == 16
    assert {r["master_seed"] for r, _ in cases}.isdisjoint(
        r["master_seed"] for r in [*PREFLIGHT, *plan(probes.BASE), *cli.matrix()]
    )
    row, config = next(
        (r, c)
        for r, c in cases
        if r["scenario"] == "opposite" and r["pairing"] == "Model-Q"
    )
    assert row["kind"] == "smoke_test"
    dest = tmp_path / "opposite"
    result = probes.profile(row, dest, "test", smoke=config)
    probes.verify_exports(dest, result)
    smoke.verify_reference(row, config[0], dest)
    assert [(x["phase"], x["cut"]) for x in result["restart"]] == [
        (phase, cut) for phase in probes.PHASES for cut in (1, 13, 37)
    ]
    with pytest.raises(ValueError, match="smoke"):
        probes.profile(PREFLIGHT[0], tmp_path / "bad", "test", smoke=config)


def test_full_length_probe_is_separate_from_pilot_seeds():
    import probe_inventory_length as length

    rows = length.length_plan()
    reserved = [*PREFLIGHT, *plan(probes.BASE), *cli.matrix()]
    assert len(rows) == len({r["master_seed"] for r in rows}) == 3
    assert {r["pairing"] for r in rows} == set(cli.PAIRINGS)
    for key in ("master_seed", "run_id"):
        assert {r[key] for r in rows}.isdisjoint(r[key] for r in reserved)
    for r in rows:
        assert (r["training"], r["frozen_evaluation"], r["horizon"]) == (1000, 100, 50)
        assert r["kind"] == "length" and not r["swap_of"]
        assert r["K_fit"] == ("" if r["pairing"] == "Q-Q" else 25)


def test_archive_float_tolerance_is_absolute_and_structural():
    check = cli.same_archive_value
    assert check({"x": [0.1]}, {"x": [0.1 + 5e-15]})
    for a, b in [
        (0.1, 0.1 + 2e-12),
        (1e6, 1e6 + 1e-8),
        (1, True),
        (0, 0.0),
        (1, 2),
        ([1], [1, 1]),
        ([1, 2], [2, 1]),
        ({"x": 2}, {"y": 2}),
        (math.inf, math.inf),
        (math.nan, math.nan),
        ("Q", "Model"),
    ]:
        assert not check(a, b)


def test_preflight_rejects_edits_but_accepts_platform_roundoff(tmp_path, replay):
    import json
    import shutil

    root, _ = replay
    dest = tmp_path / PREFLIGHT[0]["run_id"]
    dest.mkdir()
    for filename in ("raw.jsonl", "summary.jsonl", "policies.json"):
        shutil.copyfile(root / dest.name / filename, dest / filename)
    path = dest / "raw.jsonl"
    lines = path.read_text().splitlines()
    row = json.loads(lines[0])
    row["dealers"]["dealer_0"]["reward"] += 5e-15
    path.write_text("\n".join([json.dumps(row), *lines[1:]]) + "\n")
    cli.verify_archive(dest)
    row["dealers"]["dealer_0"]["reward"] += 1e-8
    path.write_text("\n".join([json.dumps(row), *lines[1:]]) + "\n")
    with pytest.raises(ValueError, match="line 1"):
        cli.verify_archive(dest)
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="record count"):
        cli.verify_archive(dest)


def test_published_length_probes_cover_both_phases_and_recoveries():
    import hashlib
    import json

    import probe_inventory_length as length

    folder = ROOT / "results/performance"
    evidence = json.loads((folder / "inventory_length_evidence.json").read_text())
    assert evidence["plan"] == length.length_plan()
    assert evidence["verified"]["journals"] == 12

    def table(name):
        path = folder / f"inventory_length_{name}.csv"
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == evidence["sha256"][path.name]
        )
        return cli.b1.read_csv(path)

    times, phases = table("timing"), table("phases")
    recovery, coverage = table("restart"), table("coverage")
    assert len(times) == 3 and len(phases) == len(recovery) == 6 and len(coverage) == 12
    for row, t in zip(evidence["plan"], times, strict=True):
        assert all(t[k] == str(v) for k, v in row.items())
        assert float(t["full_s"]) >= float(t["wall_s"]) > 0
        assert float(t["peak_mib"]) > 0
        for phase in probes.PHASES:
            total = row[phase] * row["horizon"]

            def matches(items):
                return [
                    item
                    for item in items
                    if item["run_id"] == row["run_id"] and item["phase"] == phase
                ]

            (r,) = matches(recovery)
            (m,) = matches(phases)
            assert r["status"] == "pass" and int(r["completed"]) == total
            assert int(r["cut"]) == total - 13 and int(r["rng_streams"]) == 10
            assert r["history_sha256"] == m["history_sha256"]
            assert {(c["seat"], int(c["periods"])) for c in matches(coverage)} == {
                (d, total) for d in probes.DEALERS
            }

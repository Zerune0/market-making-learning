import csv
import json
import sys
from math import fsum
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_b as budget  # noqa: E402


def load(name):
    with (ROOT / "results/performance" / name).open(
        encoding="utf-8", newline=""
    ) as stream:
        return list(csv.DictReader(stream))


def measured():
    rows = load("b_component_timing.csv")
    assert len(rows) == 39
    assert {int(r["repeat"]) for r in rows} == {1, 2, 3}
    assert len({r["source_sha256"] for r in rows}) == 1
    for row in rows:
        for field in ("seconds_per_unit", "peak_mib_per_process", "wall_s"):
            row[field] = float(row[field])
        for field in ("workers", "episodes", "units", "bytes_written"):
            row[field] = int(row[field] or 0)
        assert row["wall_s"] > 0 and row["peak_mib_per_process"] > 0
        assert row["wall_s"] == pytest.approx(row["seconds_per_unit"] * row["units"])
        assert len(row["source_sha256"]) == 64
        assert row["draft_sha256"] == budget.fingerprint(budget.DRAFT)
        assert row["base_sha256"] == budget.fingerprint(budget.BASE)
    for kind in ("pool_durable", "pool_reference"):
        assert {
            (r["workers"], r["episodes"]) for r in rows if r["component"] == kind
        } == {(1, 100), (2, 100)}
    for kind in ("refit", "replan"):
        observed = [r["units"] for r in rows if r["component"] == kind]
        assert observed == [100, 100, 100]
    return budget.components(rows)


def test_rebuild_archived_budget():
    c = measured()
    assert 1 <= c["effective_workers"] <= 2
    actual = load("compute_budget_v0.csv")
    expected = budget.forecast(c, 1000, 100)
    assert len(actual) == len(expected) == 6
    assert sum(int(row["planned_runs"]) for row in actual) == 180
    assert len({(r["pairing"], r["exploration"]) for r in actual}) == 6
    assert budget.DRAFT["training_episodes"] is None
    assert budget.DRAFT["evaluation_episodes"] is None
    assert budget.DRAFT["approved_for_integration"] is False
    for row, target in zip(actual, expected, strict=True):
        for k, v in target.items():
            if isinstance(v, float):
                assert float(row[k]) == pytest.approx(v, rel=1e-12)
            else:
                assert row[k] == ("" if v is None else str(v))
        assert row["confirmed_machine_hours"] == ""
        assert row["status"] == "uncertain"
    assert fsum(r["estimated_reserved_h_per_cell"] for r in expected) == pytest.approx(
        expected[0]["estimated_matrix_h_including_reserve"]
    )


def test_forecast_does_not_double_count_market_or_split_serial_analysis():
    c = measured()
    c.update(fixed_s=1, env_s=0.8, json_s=1.2, durable_s=1.5, effective_workers=2)
    rows = budget.forecast(c, 2, 1, available=0.01)
    for row in rows:
        m = row["model_dealers"]
        assert row["model_refreshes_per_run"] == 4 * m
        assert row["estimated_training_s_per_run"] == pytest.approx(
            2 + row["estimated_q_s_per_run"] + row["estimated_model_s_per_run"]
        )
        assert row["estimated_eval_s_per_run"] == pytest.approx(
            1 + 100 * budget.LOOKUP + m * c["plan_s"]
        )
        assert row["estimated_io_s_per_run"] == pytest.approx(
            3 * (0.5 + budget.SNAPSHOT_EXTRA)
        )
        cost = sum(
            row[f"estimated_{part}_s_per_run"] for part in ("training", "eval", "io")
        )
        assert row["estimated_reserved_h_per_cell"] == pytest.approx(
            (30 * cost / 2 + budget.ANALYSIS) * 1.3 / 3600
        )
        assert row["status"] == "fail_scenario"
    with pytest.raises(ValueError):
        budget.forecast(c, 0, 1)
    with pytest.raises(ValueError):
        budget.forecast(c, 1, 1, available=float("nan"))


def test_benchmark_exercises_reference_and_durable_logging():
    ref = budget.batch("reference", 2)
    assert ref["fits"] == ref["plans"] == 8
    assert ref["act_update_s"] > ref["plan_s"] + ref["fit_s"] > 0
    assert (
        budget.batch("durable", 1)["bytes_written"]
        > budget.batch("json", 1)["bytes_written"]
        > 0
    )


def handoffs():
    path = ROOT / "results/performance/b_handoff_timing.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_pinned_component_measurements_and_units():
    data = handoffs()
    for source in data.values():
        assert len(source["revision"]) == 40 and len(source["sha256"]) == 64
        assert all(r["source_revision"] and r["platform"] for r in source["rows"])
    a3 = data["A3"]["rows"]
    assert sum(int(r["measured_steps"]) for r in a3) == 30000
    for r in a3:
        assert float(r["step_seconds"]) / int(r["measured_steps"]) == pytest.approx(
            float(r["seconds_per_step"])
        )
    c = budget.handoff_costs(data)
    assert c["measured_a3_loop_s_per_ep"] == pytest.approx(0.27815304097021 / 200)
    assert c["measured_c3_mac_fixed_cached_s"] == pytest.approx(0.010288)
    assert c["measured_c3_windows_uniform_uncached_s"] == pytest.approx(3.599134)


@pytest.mark.parametrize(
    ("source", "field", "bad"),
    [
        ("A3", "measured_steps", "100"),
        ("A3", "seconds_per_step", "nan"),
        ("C3_original", "uncached_solve_seconds", ""),
        ("C3_review", "base_config_sha256", "wrong"),
        ("C3_review", "max_abs_v_diff", "0.5"),
        ("C3_review", "ties_identical", "False"),
    ],
)
def test_reject_unverified_handoff(source, field, bad):
    data = handoffs()
    data[source]["rows"][0][field] = bad
    with pytest.raises(ValueError):
        budget.handoff_costs(data)


def test_matrix_totals_reserve_and_oracle_substitution():
    c = measured()
    rows = budget.forecast(c, 1000, 100, available=96)
    first = rows[0]
    assert first["status"] == "uncertain"
    assert "machine allocation" not in first["missing"]
    raw = fsum(r["estimated_wall_h_per_cell"] for r in rows)
    assert first["estimated_matrix_h_before_reserve"] == pytest.approx(raw)
    assert first["estimated_rerun_reserve_h"] == pytest.approx(0.30 * raw)
    assert first["estimated_matrix_h_including_reserve"] == pytest.approx(1.30 * raw)
    for opp in ("fixed", "uniform"):
        # 180 model dealers in total. Two plans per training episode,
        # then a single initial plan for all frozen episodes per dealer.
        delta = first[f"measured_c3_mac_{opp}_cached_s"] - c["plan_s"]
        extra_h = 180 * 2001 * delta / c["effective_workers"] / 3600
        assert first[f"diagnostic_matrix_h_c3_{opp}_with_reserve"] == pytest.approx(
            1.30 * (raw + extra_h)
        )
    assert (
        budget.forecast(c, 200000, 20000, available=200)[0]["status"] == "fail_scenario"
    )
    for count in (True, 1.2, -1):
        with pytest.raises(ValueError):
            budget.forecast(c, count, 100)

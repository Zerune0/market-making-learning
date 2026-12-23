import csv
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
        } == {(1, 40), (2, 40)}
    return budget.components(rows)


def test_rebuild_archived_budget():
    c = measured()
    assert 1 <= c["effective_workers"] <= 2
    actual = load("compute_budget_v0.csv")
    expected = budget.forecast(c, 1000, 100)
    assert len(actual) == len(expected) == 6
    assert sum(int(row["planned_runs"]) for row in actual) == 180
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

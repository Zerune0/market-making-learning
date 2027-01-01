"""P4-B3 frozen diagnostic, timing evidence and launch controls."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import forecast_inventory as budget  # noqa: E402


@pytest.fixture
def main():
    return budget.read_config("main_provisional.json")


@pytest.fixture
def evidence():
    return json.loads(budget.INPUTS.read_text(encoding="utf-8"))


def diagnostic():
    return budget.read_config("diagnostic_frozen.json")


def test_frozen_projection_and_draft(main):
    static = diagnostic()
    budget.check_configs(static, main)
    assert static["environment"]["public_config"]["horizon"] == 1
    assert (static["training_episodes"], static["evaluation_episodes"]) == (100, 50)
    assert main["forecast"]["confirmed_B_hours"] == 24
    assert main["training_episodes"] is main["evaluation_episodes"] is None


@pytest.mark.parametrize(
    "path,value",
    [
        (("environment", "public_config", "inventory_penalty"), 1),
        (("learners", "Q", "alpha"), 0.2),
        (("learners", "Model", "K_fit"), 50),
        (("matched_swaps_are_independent",), True),
        (("tuning", "outcome_selected_alternatives", "Model"), 1),
    ],
)
def test_reject_diagnostic_changes(main, path, value):
    static = diagnostic()
    node = static
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError):
        budget.check_configs(static, main)


@pytest.mark.parametrize(
    "key,value",
    [
        ("training_episodes", 1000),
        ("main_seed_manifest", "seeds.csv"),
        ("approved_for_integration", True),
        ("interface_sha256", "stale"),
        ("independent_runs_per_cell", 10),
    ],
)
def test_draft_cannot_be_enabled_or_trimmed(main, key, value):
    main[key] = value
    with pytest.raises(ValueError):
        budget.check_configs(diagnostic(), main)


def test_budget_reproduces_all_six_cells(main, evidence):
    cells = list(budget.forecast(main, evidence))
    assert budget.render(cells) == budget.BUDGET.read_text(encoding="utf-8")
    assert len(cells) == 6
    assert sum(row["planned_runs"] for row in cells) == 180
    assert {row["calendar_h"] for row in cells} == {96}
    assert {row["capacity_status"] for row in cells} == {"pass"}
    assert {row["launch_authorized"] for row in cells} == {False}
    assert len({row["observed_seed"] for row in cells}) == 3
    t = evidence["replay"]["seconds"]
    ratio = min(2, max(1, t["1"] / t["2"]))
    slowest = max(float(row["full_s"]) for row in cells)
    for row in cells:
        assert (row["evidence"] == "high_proxy_for_low") == (
            row["exploration"] == "low"
        )
        run = 30 * float(row["full_s"])
        assert row["serial_cell_h"] == pytest.approx((run + 1800) * 1.3 / 3600)
        assert row["concurrent_cell_h"] == pytest.approx(
            (run / ratio + 1800) * 1.3 / 3600
        )
        assert row["stress_matrix_h"] == pytest.approx(
            (180 * slowest + 6 * 1800) * 1.3 / 3600
        )


def test_capacity_only_uses_confirmed_hours_within_window(main, evidence):
    def status():
        return next(budget.forecast(main, evidence))["capacity_status"]

    cfg = main["forecast"]
    cfg["confirmed_B_hours"] = None
    assert status() == "uncertain"
    cfg["confirmed_B_hours"] = 0
    assert status() == "fail"
    cfg["confirmed_B_hours"] = next(budget.forecast(main, evidence))["stress_matrix_h"]
    assert status() == "pass"
    cfg["analysis_seconds_per_cell"] = 16 * 3600
    cfg["confirmed_B_hours"] = 200
    assert status() == "fail"


@pytest.mark.parametrize(
    "key,value",
    [
        ("confirmed_B_hours", -1),
        ("confirmed_B_hours", float("inf")),
        ("reserve_fraction", 0.29),
        ("analysis_seconds_per_cell", float("nan")),
        ("training_episodes", 999),
    ],
)
def test_invalid_assumptions(main, evidence, key, value):
    main["forecast"][key] = value
    with pytest.raises(ValueError):
        next(budget.forecast(main, evidence))


def test_evidence_must_match_replay(main, evidence):
    evidence["timing_csv"] += "\n"
    with pytest.raises(ValueError, match="Timing snapshot"):
        budget.measurements(evidence, main)
    evidence["replay"]["timing_sha256"] = hashlib.sha256(
        evidence["timing_csv"].encode()
    ).hexdigest()
    evidence["replay"]["results"].popitem()
    with pytest.raises(ValueError, match="Replays"):
        budget.measurements(evidence, main)


@pytest.mark.parametrize("elapsed", [0, -1, float("nan"), float("inf")])
def test_invalid_throughput(main, evidence, elapsed):
    evidence["replay"]["seconds"]["2"] = elapsed
    with pytest.raises(ValueError, match="throughput"):
        budget.measurements(evidence, main)


@pytest.mark.parametrize("speed,workers", [(0.7, 1), (1.5, 1.5), (3, 2)])
def test_concurrency_never_assumes_more_than_two_workers(
    main, evidence, speed, workers
):
    replay = evidence["replay"]
    replay["seconds"]["2"] = replay["seconds"]["1"] / speed
    replay["speedup"] = speed
    assert next(budget.forecast(main, evidence))["effective_workers"] == pytest.approx(
        workers
    )

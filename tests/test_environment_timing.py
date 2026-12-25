import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "a3_timing", ROOT / "scripts/measure_environment.py"
)
TIMING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TIMING)
BASE = TIMING.load_config(ROOT / "configs/base.json")


def test_timing_variants_only_change_horizon_and_review_metadata():
    original = copy.deepcopy(BASE)
    derived = TIMING.timing_config(BASE, 10)
    assert BASE == original
    assert derived["approved_for_integration"] is False
    assert derived["public_config"]["approved_for_integration"] is False
    for name in ("simulator_private", "initial_state"):
        assert derived[name] == BASE[name]
    assert {
        k: v
        for k, v in derived["public_config"].items()
        if k not in ("horizon", "approved_for_integration")
    } == {
        k: v
        for k, v in BASE["public_config"].items()
        if k not in ("horizon", "approved_for_integration")
    }
    assert derived["public_config"]["horizon"] == 10


def test_timed_and_traced_runs_execute_same_workload():
    timed = TIMING.measure_one(BASE, 3, 2, 1, 17)
    traced = TIMING.measure_one(BASE, 3, 2, 1, 17, memory=True)
    assert timed["steps"] == traced["steps"] == 6
    assert timed["workload_signature"] == traced["workload_signature"]
    assert timed["config_sha256"] == traced["config_sha256"]
    assert 0 < timed["step_seconds"] < timed["loop_seconds"]
    assert 0 < timed["reset_seconds"] < timed["loop_seconds"]
    assert traced["step_seconds"] == 0  # traced wall time never reported as speed
    assert traced["traced_peak_bytes"] >= traced["traced_baseline_bytes"] > 0
    assert timed["traced_peak_bytes"] is None
    assert (
        timed["process_peak_rss_bytes"] is None or timed["process_peak_rss_bytes"] > 0
    )


@pytest.mark.parametrize("h", [0, -1, True, 1.5])
def test_invalid_horizon_rejected(h):
    with pytest.raises(ValueError):
        TIMING.timing_config(BASE, h)


def test_forced_debug_is_not_a_stochastic_timing_substitute():
    with pytest.raises(ValueError, match="sampled config"):
        TIMING.timing_config(ROOT / "configs/debug.json", 3)

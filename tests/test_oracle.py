"""P2-C3 checks for the oracle interface, cached solver and timing evidence."""

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.agents.base import DEALERS  # noqa: E402
from qd2.agents.baselines import FixedAgent  # noqa: E402
from qd2.env import MarketEnvironment  # noqa: E402
from qd2.oracle import LABEL, ORACLE_VERSION, Oracle, solve_cached  # noqa: E402
from qd2.planning import solve  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402

DEBUG = ROOT / "configs/debug.json"
BASE = ROOT / "configs/base.json"


@pytest.fixture(scope="module")
def debug_oracle():
    return Oracle.from_config(DEBUG, opponent=4)


def test_b_can_request_value_and_action(debug_oracle):
    o = debug_oracle
    assert o.label == LABEL == "extra_information_diagnostic"
    assert abs(o.value(0, 0, 3) - 0.829516) < 1e-6  # P2-C1 demo value
    assert o.action(0, 0, 3) == 8  # quote 3/3 when flat with 3 steps left
    q = o.q_values(0, 0, 3)
    assert len(q) == 9 and max(q) == o.value(0, 0, 3)
    assert o.optimal_actions(2, 0, 3) == [1, 4, 7]  # bid disabled: aliases tie
    obs = {"q_self_inventory": -1, "q_opponent_inventory": 0, "time_remaining": 3}
    assert o.action_for(obs) == o.action(-1, 0, 3) == 5


@pytest.mark.parametrize("bad", [(3, 0, 1), (0, -3, 1), (0, 0, 0), (0, 0, 4)])
def test_out_of_range_requests_fail(debug_oracle, bad):
    with pytest.raises(ValueError):
        debug_oracle.value(*bad)


@pytest.mark.parametrize("path", [DEBUG, BASE])
@pytest.mark.parametrize("opponent", [4, "uniform", [1 / 9] * 9])
def test_cached_agrees_with_uncached_reference(path, opponent):
    envelope = json.loads(path.read_text())
    cached, timings = solve_cached(envelope, opponent)
    ref = solve(envelope, opponent)
    for h in ref["Q"]:
        for s in ref["Q"][h]:
            for a in range(9):
                assert abs(cached["Q"][h][s][a] - ref["Q"][h][s][a]) <= 1e-12
            assert cached["ties"][h][s] == ref["ties"][h][s]
            assert cached["policy"][h][s] == ref["policy"][h][s]
    # Time-invariant opponent: 25 states x 9 ids x {last step, earlier}.
    assert timings["cache_entries"] == 25 * 9 * 2


def test_time_varying_opponent_keys_on_time():
    envelope = json.loads(DEBUG.read_text())

    def opponent(q_opp, q_self, h):  # widen quotes on the last step
        return [1.0 if a == (8 if h == 1 else 0) else 0.0 for a in range(9)]

    cached, timings = solve_cached(envelope, opponent)
    ref = solve(envelope, opponent)
    assert timings["cache_entries"] == 25 * 9 * 3  # one block per time layer
    for h in ref["Q"]:
        for s in ref["Q"][h]:
            assert (
                max(abs(x - y) for x, y in zip(cached["Q"][h][s], ref["Q"][h][s]))
                <= 1e-12
            )


def test_oracle_agent_runs_in_b_runner():
    envelope = json.loads(BASE.read_text())
    oracle = Oracle(envelope, opponent=4)
    agents = {"dealer_0": oracle.as_agent(), "dealer_1": FixedAgent(4)}
    episodes = list(
        run_episodes(
            MarketEnvironment(),
            agents,
            envelope,
            run_id="p2c3-oracle-agent",
            master_seed=20261226,
            episodes=2,
            frozen=dict.fromkeys(DEALERS),
        )
    )
    assert len(episodes) == 2
    settings = agents["dealer_0"].policy_settings()
    assert settings["label"] == LABEL and settings["version"] == ORACLE_VERSION


@pytest.mark.parametrize("name", ["debug", "base"])
def test_versioned_exports_reproduce(tmp_path, name):
    saved = ROOT / f"results/validation/oracle_{name}_v1.json"
    fresh = tmp_path / saved.name
    Oracle.from_config(f"configs/{name}.json", opponent=4).export(fresh)
    a, b = json.loads(saved.read_text()), json.loads(fresh.read_text())
    assert a["version"] == ORACLE_VERSION and a["label"] == LABEL
    assert a["config_sha256"] == b["config_sha256"]
    assert a["states"] == b["states"]
    H = a["horizon"]
    assert len(a["states"]) == 25 * H


def test_timing_evidence_records_dimensions_and_agreement():
    with (ROOT / "results/performance/planner_timing.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 30
    for r in rows:
        bound = int(r["inventory_bound"])
        assert int(r["states"]) == (2 * bound + 1) ** 2
        assert int(r["cache_entries"]) == int(r["states"]) * 9 * 2
        assert r["passed"] == "True"
        assert float(r["cached_solve_seconds"]) > 0
        assert r["python"] and r["platform"] and r["source_revision"]
        if r["max_abs_q_diff"]:
            assert float(r["max_abs_q_diff"]) <= 1e-12
            assert r["policy_identical"] == "True"
    checked = [r for r in rows if r["max_abs_q_diff"]]
    assert len(checked) >= 24

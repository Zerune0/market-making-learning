"""P2-C3 checks for the oracle interface, cached solver and timing evidence."""

import csv
import importlib.util
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.agents.base import DEALERS  # noqa: E402
from qd2.agents.baselines import FixedAgent  # noqa: E402
from qd2.env import MarketEnvironment  # noqa: E402
from qd2.oracle import LABEL, ORACLE_VERSION, Oracle, build_transitions, solve_cached  # noqa: E402
from qd2.planning import KnownModel, solve  # noqa: E402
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

    def opponent(q_opp, q_self, h):  # distinct IDs even across nonterminal layers
        return [1.0 if a == (8, 4, 0)[h - 1] else 0.0 for a in range(9)]

    cached, timings = solve_cached(envelope, opponent)
    ref = solve(envelope, opponent)
    assert cached["policy"] == ref["policy"]
    assert cached["ties"] == ref["ties"]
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
    Oracle(
        json.loads((ROOT / f"configs/{name}.json").read_text()),
        opponent=4,
        config_path=f"configs/{name}.json",
    ).export(fresh)
    a, b = json.loads(saved.read_text()), json.loads(fresh.read_text())
    assert a["version"] == ORACLE_VERSION and a["label"] == LABEL
    a["config_path"] = a["config_path"].replace("\\", "/")
    assert a == b
    H = a["horizon"]
    assert len(a["states"]) == 25 * H


def test_timing_evidence_records_dimensions_and_agreement():
    with (ROOT / "results/performance/planner_timing.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    cells = {
        (r["opponent"], int(r["inventory_bound"]), int(r["horizon"])) for r in rows
    }
    assert len(rows) == 30
    assert cells == set(product(("4", "uniform"), (2, 4, 6), (3, 10, 50, 100, 200)))
    for r in rows:
        bound = int(r["inventory_bound"])
        assert int(r["states"]) == (2 * bound + 1) ** 2
        assert int(r["actions"]) == 9
        assert int(r["opponent_actions"]) == (1 if r["opponent"] == "4" else 9)
        assert int(r["cache_entries"]) == int(r["states"]) * 9 * 2
        assert int(r["cached_branch_rows"]) >= int(r["cache_entries"])
        assert r["passed"] == r["policy_identical"] == r["ties_identical"] == "True"
        for key in (
            "transition_seconds",
            "backward_seconds",
            "cached_solve_seconds",
            "uncached_solve_seconds",
            "lookup_microseconds",
            "python_peak_bytes",
            "speedup",
            "repeats",
        ):
            assert float(r[key]) > 0
        assert r["python"] and r["platform"] and r["source_revision"]
        assert len(r["source_sha256"]) == len(r["base_config_sha256"]) == 64
        assert 0 <= float(r["max_abs_q_diff"]) <= 1e-12
        assert 0 <= float(r["max_abs_v_diff"]) <= 1e-12


@pytest.mark.parametrize(
    "state", [(0.5, 0, 1), (0, True, 1), (0, 0, 2.1), (0, 0, False)]
)
def test_noninteger_state_rejected(debug_oracle, state):
    with pytest.raises(ValueError, match="integers"):
        debug_oracle.action(*state)


@pytest.mark.parametrize(
    "invalid",
    [
        True,
        3.5,
        "000000001",
        lambda *_: [1.0],
        lambda *_: [1.0] + [0.0] * 9,
        lambda *_: [1.0, 1e-10] + [0.0] * 7,
        lambda *_: [float("nan")] + [0.0] * 8,
    ],
)
def test_malformed_opponent_rejected(invalid):
    cfg = json.loads(DEBUG.read_text())
    for solver in (solve, solve_cached):
        with pytest.raises(ValueError):
            solver(cfg, invalid)


def test_distribution_metadata_stays_bound_to_solved_policy():
    probs = [1.0] + [0.0] * 8
    oracle = Oracle.from_config(DEBUG, opponent=probs)
    probs.reverse()
    assert oracle.metadata()["opponent"] == [1.0] + [0.0] * 8
    oracle.metadata()["opponent"].clear()
    assert len(oracle.metadata()["opponent"]) == 9


def test_runner_cannot_silently_reuse_a_different_fee():
    env = json.loads(BASE.read_text())
    oracle = Oracle(env)
    env["public_config"]["fee"] += 0.01
    agents = {"dealer_0": oracle.as_agent(), "dealer_1": FixedAgent(4)}
    with pytest.raises(ValueError, match="Public settings"):
        next(
            run_episodes(
                MarketEnvironment(),
                agents,
                env,
                run_id="changed-fee",
                master_seed=42,
                frozen=dict.fromkeys(DEALERS),
            )
        )


def test_callable_checkpoint_settings_distinguish_different_policies():
    a = Oracle.from_config(BASE, opponent=lambda *_: [1.0] + [0.0] * 8)
    b = Oracle.from_config(BASE, opponent=lambda *_: [0.0] * 8 + [1.0])
    assert a.result["policy"] != b.result["policy"]
    assert a.as_agent().policy_settings() != b.as_agent().policy_settings()


def test_a3_export_matches_cached_transition_mass_and_reward():
    # Group A's individual event/price branches by *post-execution* inventories.
    # The terminal rewards already include liquidation, with zero continuation.
    groups = defaultdict(list)
    with (ROOT / "results/validation/inventory_transitions.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        for row in csv.DictReader(f):
            groups[row["config"], row["case_id"]].append(row)
    assert len(groups) == 28 and sum(map(len, groups.values())) == 328
    caches = {}
    for (name, case), rows in groups.items():
        row = rows[0]
        rival = int(row["action_1"])
        if (name, rival) not in caches:
            config = json.loads((ROOT / f"configs/{name}.json").read_text())
            caches[name, rival], _ = build_transitions(KnownModel(config), rival)
        key = (
            int(row["q_0"]),
            int(row["q_1"]),
            int(row["action_0"]),
            int(row["time_remaining"]) == 1,
        )
        expected = defaultdict(lambda: [0.0, 0.0])
        for branch in rows:
            state = tuple(
                int(branch[f"inventory_after_execution_{i}"]) for i in range(2)
            )
            prob = float(branch["probability"])
            expected[state][0] += prob
            expected[state][1] += prob * float(branch["reward_0"])
        actual = {s: (p, r) for s, p, r in caches[name, rival][key]}
        assert set(actual) == set(expected), (name, case)
        for s, values in expected.items():
            assert actual[s] == pytest.approx(values, rel=0, abs=1e-12), (name, case, s)


def test_a3_independent_short_horizon_values():
    oracles = {
        name: Oracle.from_config(ROOT / f"configs/{name}.json", opponent=4)
        for name in ("debug", "base")
    }
    with (ROOT / "results/validation/inventory_oracle_comparison.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 900
    for r in rows:
        assert int(r["opponent_id"]) == 4
        state = tuple(int(r[k]) for k in ("q_self", "q_opp", "time_remaining"))
        actual = oracles[r["config"]].q_values(*state)[int(r["action_id"])]
        assert actual == pytest.approx(float(r["independent_value"]), abs=1e-12, rel=0)


@pytest.fixture
def benchmark():
    spec = importlib.util.spec_from_file_location(
        "benchmark_planner", ROOT / "scripts/benchmark_planner.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quick_csv_outside_repository_and_protected_outputs(benchmark, tmp_path):
    out = tmp_path / "quick.csv"
    benchmark.LOOKUPS = 100
    assert benchmark.main(["--quick", "--output", str(out), "--repeats", "1"]) == 0
    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and all(r["passed"] == "True" for r in rows)
    assert out.with_name("quick_summary.md").is_file()
    for args in (
        ["--repeats", "0"],
        ["--output", "results/performance/planner_timing.csv"],
        ["--output", "results/validation/oracle_debug_v1.json"],
    ):
        with pytest.raises(SystemExit) as exc:
            benchmark.main(["--quick", *args])
        assert exc.value.code == 2


def test_policy_mismatch_is_detected_even_when_ties_match(benchmark, monkeypatch):
    def corrupt_policy(cfg, opponent):
        result = solve(cfg, opponent)
        result["policy"][1][(0, 0)] = -1
        return result

    monkeypatch.setattr(benchmark, "solve", corrupt_policy)
    benchmark.LOOKUPS = 100
    row = benchmark.measure(json.loads(DEBUG.read_text()), 4, 1)
    assert row["ties_identical"]
    assert not row["policy_identical"] and not row["passed"]


def test_failed_grid_preserves_published_artifacts(benchmark, monkeypatch, tmp_path):
    # Exercise the full publication path against a disposable repository.
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    for relative in (
        "configs/base.json",
        "configs/debug.json",
        "src/qd2/planning.py",
        "src/qd2/oracle.py",
        "scripts/benchmark_planner.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / relative).read_bytes())
    saved = [
        tmp_path / "results" / relative
        for relative in (
            "performance/planner_timing.csv",
            "performance/planner_timing_summary.md",
            "validation/oracle_debug_v1.json",
            "validation/oracle_base_v1.json",
        )
    ]
    for path in saved:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep")

    def fail_last_cell(config, opponent, repeats):
        public = config["public_config"]
        failed = (
            opponent == "uniform"
            and public["inventory_bounds"] == [-6, 6]
            and public["horizon"] == 200
        )
        return {
            "cached_solve_seconds": "0.1",
            "transition_seconds": "0.05",
            "uncached_solve_seconds": "0.2",
            "max_abs_q_diff": "1" if failed else "0",
            "lookup_microseconds": "0.5",
            "passed": not failed,
        }

    monkeypatch.setattr(benchmark, "measure", fail_last_cell)
    assert benchmark.main(["--source-revision", "test"]) == 1
    assert all(path.read_bytes() == b"keep" for path in saved)

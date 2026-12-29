"""P2-C1 checks for the known-model finite-horizon planner (src/qd2/planning.py)."""

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.env import enumerate_transitions  # noqa: E402
from qd2.planning import (  # noqa: E402
    KnownModel,
    load_config,
    marginal_transitions,
    normalize_opponent,
    side_mask,
    solve,
)

DEBUG = ROOT / "configs/debug.json"
BASE = ROOT / "configs/base.json"
DEMO = ROOT / "scripts/demo_known_model_planner.py"


def load_module(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


demo = load_module("demo_known_model_planner", "scripts/demo_known_model_planner.py")


@pytest.fixture(scope="module")
def debug_solution():
    return solve(load_config(DEBUG), 4)


def test_horizon_one_is_expected_final_reward_with_one_liquidation(debug_solution):
    model = debug_solution["model"]
    opp = normalize_opponent(4)
    for (i, j), q_row in debug_solution["Q"][1].items():
        for a, value in enumerate(q_row):
            rows = marginal_transitions(model, i, j, 1, a, opp)
            expected = sum(pr for _, pr in rows.values())  # V_0 = 0, no bootstrap
            assert math.isclose(value, expected, abs_tol=1e-12)
    # Hand calculation, debug law, both dealers quote 2/2 at (0, 0):
    # w = exp(0 - 0.5 * 2); P(ego wins | arrival, side) = w / (1 + 2w).
    w = math.exp(-1.0)
    p_win = 0.8 * 0.5 * w / (1 + 2 * w)
    reward = 2 - 0.05 - 0.1 * 1**2 - 0.2 * 1  # spread - fee - penalty - liquidation
    hand = 2 * p_win * reward  # ego sells to a buyer or buys from a seller
    assert math.isclose(debug_solution["Q"][1][(0, 0)][4], hand, abs_tol=1e-12)
    assert math.isclose(hand, 0.279763, abs_tol=1e-6)


def test_horizon_two_hand_calculation(debug_solution):
    V1 = debug_solution["V"][1]
    w = math.exp(-1.0)
    p_win = 0.8 * 0.5 * w / (1 + 2 * w)  # each of the four trade branches
    p_none = 1 - 4 * p_win
    r_trade = 2 - 0.05 - 0.1  # no liquidation before the last decision
    hand = 2 * p_win * r_trade + 0.95 * (
        p_win * (V1[(-1, 0)] + V1[(1, 0)] + V1[(0, -1)] + V1[(0, 1)])
        + p_none * V1[(0, 0)]
    )
    assert math.isclose(debug_solution["Q"][2][(0, 0)][4], hand, abs_tol=1e-12)


@pytest.mark.parametrize("path", [DEBUG, BASE])
def test_probability_rows_normalize_and_limits_hold(path):
    model = KnownModel(load_config(path))
    low, high = model.bounds
    for h in sorted({1, 2, model.horizon}):
        for i in model.inventories():
            for j in model.inventories():
                for a in range(9):
                    for b in range(9):
                        joint = {"dealer_0": a, "dealer_1": b}
                        rows = model.branches({"dealer_0": i, "dealer_1": j}, h, joint)
                        mass = math.fsum(r["probability"] for r in rows)
                        assert math.isclose(mass, 1.0, abs_tol=1e-12)
                        for r in rows:
                            for q in r["inventory_after_execution"].values():
                                assert low <= q <= high
                    marg = marginal_transitions(
                        model, i, j, h, a, normalize_opponent("uniform")
                    )
                    total = math.fsum(p for p, _ in marg.values())
                    assert math.isclose(total, 1.0, abs_tol=1e-12)


def test_selected_actions_respect_limits_and_aliases(debug_solution):
    model = debug_solution["model"]
    for h, table in debug_solution["ties"].items():
        for (i, j), ties in table.items():
            mask = side_mask(i, model.bounds)
            for a in ties:
                rows = marginal_transitions(model, i, j, h, a, normalize_opponent(4))
                assert all(model.bounds[0] <= k[0] <= model.bounds[1] for k in rows)
            if not mask["bid"]:  # bid disabled: ids differing only in bid tie
                assert all((a % 3) == (ties[0] % 3) for a in ties)
                assert len(ties) % 3 == 0
            if not mask["ask"]:
                assert all((a // 3) == (ties[0] // 3) for a in ties)
                assert len(ties) % 3 == 0


@pytest.mark.parametrize("path", [DEBUG, BASE])
def test_matches_a_simulator_transition_law(path):
    model = KnownModel(load_config(path))
    assert demo.check_against_simulator(path, model) < 1e-12


@pytest.mark.parametrize(
    "table,path",
    [("debug", DEBUG), ("sampled", BASE)],
)
def test_matches_a_saved_transition_tables(table, path):
    saved = json.loads(
        (ROOT / f"results/examples/p2_a1/{table}/transition_table.json").read_text()
    )
    model = KnownModel(load_config(path))
    for case in saved["cases"]:
        before, joint = case["before"], case["joint_action"]
        mine = demo.aggregate(
            model.branches(before["inventories"], before["time_remaining"], joint)
        )
        theirs = demo.aggregate(case["branches"])
        assert mine.keys() == theirs.keys(), case["case"]
        for k in mine:
            assert max(abs(x - y) for x, y in zip(mine[k], theirs[k])) < 1e-12
        # The live simulator still agrees with the saved table.
        live = demo.aggregate(enumerate_transitions(path, before, joint))
        assert live.keys() == theirs.keys()


@pytest.mark.parametrize("path", [DEBUG, BASE])
def test_agrees_with_c2_reference_planner(path):
    C = load_module("c_reference_p2c1", "docs/design/planner_reference.py")
    envelope = load_config(path)
    private = envelope["simulator_private"]
    fill = {
        "fill_intercept": private["fill_intercept"]
        - math.log(private["outside_weight"]),
        "fill_sensitivity": private["fill_sensitivity"],
        "arrival_probability": private["arrival_probability"],
        "buy_share": private["customer_buy_probability"],
    }
    _, Q_ref, _, _ = C.plan(envelope["public_config"], fill)  # uniform rival
    mine = solve(envelope, "uniform")
    H = envelope["public_config"]["horizon"]
    worst = max(
        abs(mine["Q"][h][(i, j)][a] - Q_ref[h, i + 2, j + 2, a])
        for h in range(1, H + 1)
        for i in range(-2, 3)
        for j in range(-2, 3)
        for a in range(9)
    )
    assert worst < 1e-12


def test_finite_horizon_boundary_and_layers(debug_solution):
    H = debug_solution["model"].horizon
    assert set(debug_solution["V"]) == set(range(H + 1))
    assert all(v == 0.0 for v in debug_solution["V"][0].values())


def test_opponent_validation():
    with pytest.raises(ValueError):
        normalize_opponent(9)
    bad = normalize_opponent([0.5] * 9)  # nine entries, but they sum to 4.5
    with pytest.raises(ValueError):
        marginal_transitions(KnownModel(load_config(DEBUG)), 0, 0, 1, 0, bad)


BENCHMARK_MODULES = {"planning", "oracle"}


def _imported_modules(tree):
    """Every module name an AST imports, including ``from . import x`` names."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module or ""
            yield from ((node.module or "") + "." + a.name for a in node.names)
        elif (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", getattr(node.func, "id", None))
            in ("import_module", "__import__")
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            yield str(node.args[0].value)


def test_learning_agents_do_not_import_the_oracle():
    # Only the benchmark modules may read the true law (planning.py, oracle.py).
    # Checks imports (static, relative, importlib), not words, so a config key
    # such as "oracle_only_diagnostics" may be named.
    for path in (ROOT / "src/qd2").rglob("*.py"):
        if path.name in ("planning.py", "oracle.py"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for name in _imported_modules(tree):
            parts = set(name.replace("..", ".").split("."))
            assert not parts & BENCHMARK_MODULES, f"{path} imports {name}"


def test_import_guard_detects_benchmark_imports():
    # The guard must catch each way of importing the benchmark modules.
    for source in (
        "from ..planning import solve",
        "from .. import oracle",
        "import qd2.oracle",
        "from qd2.planning import KnownModel",
        "importlib.import_module('qd2.oracle')",
    ):
        names = set(_imported_modules(ast.parse(source)))
        assert any(set(n.split(".")) & BENCHMARK_MODULES for n in names), source


def test_saved_oracle_values_reproduce(tmp_path):
    out = tmp_path / "oracle_values.csv"
    subprocess.run(
        [sys.executable, str(DEMO), "--output", str(out)],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    saved = ROOT / "results/validation/oracle_values.csv"
    assert out.read_bytes() == saved.read_bytes()

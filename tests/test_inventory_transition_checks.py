import copy
import csv
import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "a3_transition_checks", ROOT / "scripts/check_inventory_transitions.py"
)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)
BASE = CHECK.load_config(ROOT / "configs/base.json")
DEBUG = CHECK.load_config(ROOT / "configs/debug.json")


@pytest.mark.parametrize("name,config", [("base", BASE), ("debug", DEBUG)])
def test_complete_fixture_set_matches_decimal_ledger_simulator_and_c(name, config):
    before = copy.deepcopy(config)
    rows = [
        r for case in CHECK.scenarios() for r in CHECK.export_case(config, name, case)
    ]
    assert config == before
    assert len(CHECK.scenarios()) == 14
    for case in CHECK.scenarios():
        selected = [r for r in rows if r["case_id"] == case["case_id"]]
        assert sum(r["probability"] for r in selected) == pytest.approx(1, abs=1e-12)
        assert any(not r["opportunity_occurred"] for r in selected)
        assert any(r["outcome"] == "no_trade" for r in selected)
        for r in selected:
            for d in range(2):
                assert -2 <= r[f"inventory_after_execution_{d}"] <= 2
                assert r[f"inventory_after_step_{d}"] == (
                    0 if r["terminal"] else r[f"inventory_after_execution_{d}"]
                )
            assert r["max_probability_abs_error"] <= 1e-12
            assert r["max_ledger_abs_error"] <= 1e-10


def select_case(name):
    return next(c for c in CHECK.scenarios() if c["case_id"] == name)


def test_terminal_opposite_no_arrival_price_move_by_hand():
    rows = CHECK.export_case(BASE, "base", select_case("terminal_opposite"))
    r = next(
        r for r in rows if not r["opportunity_occurred"] and r["price_increment"] == -1
    )
    assert r["probability"] == pytest.approx(0.05)
    assert r["inventory_after_execution_0"] == 2
    assert r["inventory_after_execution_1"] == -2
    assert r["inventory_after_step_0"] == r["inventory_after_step_1"] == 0
    assert r["reward_0"] == pytest.approx(-2.8)
    assert r["reward_1"] == pytest.approx(1.2)
    assert r["cash_after_step_0"] == pytest.approx(204.6)
    assert r["cash_after_step_1"] == pytest.approx(-201.4)
    assert r["liquidation_adjustment_0"] == r["liquidation_adjustment_1"] == -0.4
    assert r["fee_0"] == r["fee_1"] == 0


@pytest.mark.parametrize("side,cash,q", [("buy", 108.95, -1), ("sell", -91.05, 1)])
def test_nonterminal_trade_cash_fee_penalty_by_hand(side, cash, q):
    rows = CHECK.export_case(BASE, "base", select_case("neutral"))
    r = next(
        r
        for r in rows
        if r["order_side"] == side
        and r["outcome"] == "dealer_0"
        and r["price_increment"] == 0
    )
    assert r["cash_after_execution_0"] == pytest.approx(cash)
    assert r["inventory_after_execution_0"] == q
    assert r["fee_0"] == 0.05 and r["fee_1"] == 0
    assert r["reward_0"] == pytest.approx(1.85)
    assert r["liquidation_adjustment_0"] == 0


def test_both_disabled_side_has_only_outside_mass():
    for name, side in (("both_upper", "sell"), ("both_lower", "buy")):
        rows = CHECK.export_case(BASE, "base", select_case(name))
        relevant = [r for r in rows if r["order_side"] == side]
        assert all(r["outcome"] == "no_trade" for r in relevant)
        assert sum(r["probability"] for r in relevant) == pytest.approx(0.4)


def test_reference_does_not_use_c_recursion_or_simulator_reward(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Called comparison implementation from reference")

    monkeypatch.setattr(CHECK, "c_solve", forbidden)
    monkeypatch.setattr(CHECK, "KnownModel", forbidden)
    monkeypatch.setattr(CHECK, "enumerate_transitions", forbidden)
    reference = CHECK.short_horizon_reference(BASE)
    w = math.exp(-2)
    expected = 0.8 * w / (1 + 2 * w) * (2 - 0.05 - 0.1 - 0.2)
    assert reference[1, 0, 0, 4] == pytest.approx(expected, abs=1e-12)
    assert reference[2, 0, 0, 4] == pytest.approx(0.270431581972, abs=1e-12)
    assert len(reference) == 450


def test_probability_discrepancy_is_not_signed_off(monkeypatch):
    original = CHECK.KnownModel.branches

    def broken(self, *args):
        rows = original(self, *args)
        rows[0]["probability"] += 0.01
        return rows

    monkeypatch.setattr(CHECK.KnownModel, "branches", broken)
    with pytest.raises(ValueError, match="probability mass"):
        CHECK.export_case(BASE, "base", select_case("neutral"))


def test_reward_discrepancy_is_not_signed_off(monkeypatch):
    original = CHECK.MarketEnvironment.step_forced

    def broken(self, *args):
        result = original(self, *args)
        result["rewards"]["dealer_0"] += 0.01
        return result

    monkeypatch.setattr(CHECK.MarketEnvironment, "step_forced", broken)
    with pytest.raises(ValueError, match="reward"):
        CHECK.export_case(BASE, "base", select_case("terminal_opposite"))


def test_supplied_c2_targets_match_and_duplicate_rows_are_rejected(tmp_path):
    path = ROOT / CHECK.C2_REFERENCE
    oracle, c2 = CHECK.reconcile_oracles({"base": BASE, "debug": DEBUG}, path)
    assert len(oracle) == 900 and len(c2) == 185
    assert all(r["passed"] for r in oracle)
    assert all(r["a_passed"] for r in c2)
    with path.open() as stream:
        source = list(csv.DictReader(stream))
    source[-1] = source[-2]
    changed = tmp_path / "duplicate.csv"
    CHECK.write_csv(changed, source)
    with pytest.raises(ValueError, match="duplicate C2"):
        CHECK.reconcile_oracles({"base": BASE, "debug": DEBUG}, changed)

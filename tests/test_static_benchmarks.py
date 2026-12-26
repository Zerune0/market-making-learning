"""Independent arithmetic, deviation and simulator tests for P2-A2."""

import copy
import csv
import importlib.util
import json
import math
from dataclasses import replace
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from qd2.benchmarks import (
    ACTIONS,
    CATEGORIES,
    StaticGame,
    classify_payoffs,
    outcomes,
    payoff_table,
    simulator_projection,
)
from qd2.env import MarketEnvironment, load_config

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "static_cli", ROOT / "scripts/static_benchmarks.py"
)
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)
BASE = load_config(ROOT / "configs/base.json")
DEBUG = load_config(ROOT / "configs/debug.json")


def test_all_81_payoffs_against_independent_decimal_side_formula():
    """No simulator/benchmark probability helper is used for expected payoffs."""
    with localcontext() as ctx:
        ctx.prec = 45
        for config in (BASE, DEBUG):
            game = StaticGame.from_config(config)
            arrival = Decimal(str(game.arrival))
            buy = Decimal(str(game.customer_buy))
            fee = Decimal(str(game.fee))
            alpha, beta = Decimal(str(game.intercept)), Decimal(str(game.sensitivity))
            for row in payoff_table(game):
                pairs = [divmod(row[f"action_{d}"], 3) for d in range(2)]
                expected = [Decimal(0), Decimal(0)]
                for coordinate, side_mass in ((0, 1 - buy), (1, buy)):
                    distances = [
                        Decimal(str(game.offsets[p[coordinate]])) for p in pairs
                    ]
                    weights = [(alpha - beta * x).exp() for x in distances]
                    for d in range(2):
                        expected[d] += (
                            arrival
                            * side_mass
                            * (distances[d] - fee)
                            * weights[d]
                            / (1 + sum(weights))
                        )
                for d in range(2):
                    assert row[f"profit_{d}"] == pytest.approx(
                        float(expected[d]), abs=1e-13, rel=0
                    )


def test_base_nash_and_joint_maximum_are_distinct_and_all_deviations_checked():
    rows = payoff_table(StaticGame.from_config(BASE))
    table = {(r["action_0"], r["action_1"]): r for r in rows}
    classified = classify_payoffs(rows)
    nash = [r for r in classified if r["pure_nash"]]
    joint = [r for r in classified if r["joint_profit_maximum"]]
    assert [(r["action_0"], r["action_1"]) for r in nash] == [(0, 0)]
    assert [(r["action_0"], r["action_1"]) for r in joint] == [(4, 4)]
    assert nash[0]["profit_0"] == pytest.approx(0.161075583788985, abs=1e-13)
    assert joint[0]["joint_profit"] == pytest.approx(0.3323017742279064, abs=1e-13)
    assert joint[0]["max_unilateral_gain_0"] == pytest.approx(
        0.019842750887693, abs=1e-13
    )
    for r in classified:
        a, b = r["action_0"], r["action_1"]
        gains_0 = [table[k, b]["profit_0"] - r["profit_0"] for k in ACTIONS]
        gains_1 = [table[a, k]["profit_1"] - r["profit_1"] for k in ACTIONS]
        assert r["max_unilateral_gain_0"] == pytest.approx(max(gains_0), abs=1e-14)
        assert r["max_unilateral_gain_1"] == pytest.approx(max(gains_1), abs=1e-14)
        assert r["pure_nash"] == (all(g <= 1e-12 for g in gains_0 + gains_1))
    deviations = CLI.deviations(rows, classified)
    assert len(deviations) == 18
    assert all(r["gain"] <= 1e-12 for r in deviations)


def test_debug_law_and_label_swap_symmetry():
    for config in (BASE, DEBUG):
        game = StaticGame.from_config(config)
        table = {(r["action_0"], r["action_1"]): r for r in payoff_table(game)}
        for (a, b), row in table.items():
            assert row["profit_0"] == pytest.approx(table[b, a]["profit_1"], abs=1e-14)
            assert sum(row[c] for c in CATEGORIES) == pytest.approx(1, abs=1e-14)
            assert row["no_arrival"] == pytest.approx(0.2)
    r = classify_payoffs(payoff_table(StaticGame.from_config(DEBUG)))
    assert [(x["action_0"], x["action_1"]) for x in r if x["pure_nash"]] == [(8, 8)]
    assert [(x["action_0"], x["action_1"]) for x in r if x["joint_profit_maximum"]] == [
        (8, 8)
    ]


def test_no_pure_nash_is_not_replaced_by_a_joint_optimum():
    # Three-action cyclic zero-sum game replicated over nine IDs: no pure Nash.
    rows = []
    for a in ACTIONS:
        for b in ACTIONS:
            difference = (a - b) % 3
            profit = 0 if difference == 0 else (1 if difference == 1 else -1)
            rows.append(dict(action_0=a, action_1=b, profit_0=profit, profit_1=-profit))
    classified = classify_payoffs(rows)
    assert not any(r["pure_nash"] for r in classified)
    assert all(r["joint_profit_maximum"] for r in classified)
    assert CLI.deviations(rows, classified) == []
    assert all(
        max(r["max_unilateral_gain_0"], r["max_unilateral_gain_1"]) >= 1
        for r in classified
    )


def test_zero_arrival_ties_and_customer_side_coordinates():
    game = StaticGame.from_config(BASE)
    tied = classify_payoffs(payoff_table(replace(game, arrival=0)))
    assert len(tied) == 81 and all(
        r["pure_nash"] and r["joint_profit_maximum"] for r in tied
    )
    assert tied[0]["best_response_ids_0"] == "0;1;2;3;4;5;6;7;8"
    # With customer buys only, bid changes are aliases, but ask changes are not.
    only_buy = replace(game, customer_buy=1)
    assert [e for e in outcomes(only_buy, 0, 8) if e["probability"] > 0] == [
        e for e in outcomes(only_buy, 3, 8) if e["probability"] > 0
    ]
    assert outcomes(only_buy, 0, 8) != outcomes(only_buy, 1, 8)
    only_sell = replace(game, customer_buy=0)
    # Zero-probability buy branches retain quote-dependent payoffs: compare means.
    rows = {(r["action_0"], r["action_1"]): r for r in payoff_table(only_sell)}
    assert rows[0, 8]["profit_0"] == rows[1, 8]["profit_0"]
    assert rows[0, 8]["profit_0"] != rows[3, 8]["profit_0"]


def test_fee_counted_once_and_negative_profit_supported():
    game = StaticGame.from_config(BASE)
    free = outcomes(replace(game, fee=0), 0, 8)
    costly = outcomes(replace(game, fee=4), 0, 8)
    for before, after in zip(free, costly):
        assert before["probability"] == after["probability"]
        for d in range(2):
            expected_fee = 4 if after["category"].endswith(f"dealer_{d}") else 0
            assert before["profits"][d] - after["profits"][d] == expected_fee
    assert all(
        r["profit_0"] <= 0 and r["profit_1"] <= 0
        for r in payoff_table(replace(game, fee=4))
    )


@pytest.mark.parametrize("config", [BASE, DEBUG], ids=["base", "debug"])
def test_projection_is_explicit_diagnostic_and_matches_real_simulator(config):
    original = copy.deepcopy(config)
    game = StaticGame.from_config(config)
    projection = simulator_projection(config)
    assert config == original
    assert projection["approved_for_integration"] is False
    assert projection["public_config"]["approved_for_integration"] is False
    assert projection["status"] == "diagnostic_only"
    assert "debug_replay" not in projection
    assert projection["public_config"]["horizon"] == 1
    assert projection["simulator_private"]["price_increments"] == [0]
    assert StaticGame.from_config(projection) == game
    with pytest.raises(ValueError, match="Unapproved"):
        MarketEnvironment().reset(
            dict.fromkeys(("arrival", "side", "allocation", "price"), 0), projection
        )
    report = CLI.exact_simulator_check(config, game)
    assert report["passed"] and report["joint_actions_checked"] == 81


def test_monte_carlo_uses_real_reward_and_reports_reproducible_uncertainty(monkeypatch):
    actual_step = MarketEnvironment.step
    calls = []

    def watched_step(self, actions):
        result = actual_step(self, actions)
        calls.append(result)
        return result

    monkeypatch.setattr(MarketEnvironment, "step", watched_step)
    game = StaticGame.from_config(BASE)
    rows = CLI.monte_carlo(BASE, game, (2, 6), 64, 1234, 12)
    assert len(calls) == 64
    assert rows == CLI.monte_carlo(BASE, game, (2, 6), 64, 1234, 12)
    assert len(rows) == 12
    for row in rows:
        metric = row["metric"]
        if metric.startswith("profit_"):
            d = int(metric[-1])
            observed = sum(r["rewards"][f"dealer_{d}"] for r in calls[:64]) / 64
            assert row["observed"] == observed
        assert row["ci_95_low"] <= row["observed"] <= row["ci_95_high"]
        assert row["expected_standard_error"] >= 0
        assert row["simultaneous_error_bound"] >= 0
    assert sum(r["event_count"] for r in rows if r["metric"] in CATEGORIES) == 64


def test_sampling_zero_probability_and_zero_variance():
    config = copy.deepcopy(BASE)
    config["simulator_private"]["arrival_probability"] = 0
    rows = CLI.monte_carlo(config, StaticGame.from_config(config), (0, 8), 8, 0, 12)
    assert all(r["passed"] and r["expected_standard_error"] == 0 for r in rows)
    assert all(r["observed"] == r["expected"] for r in rows)
    assert CLI.wilson_interval(0, 8)[0] == 0
    assert CLI.wilson_interval(8, 8)[1] == 1


@pytest.mark.parametrize("action", [-1, 9, True, 1.5])
def test_illegal_actions_rejected(action):
    with pytest.raises(ValueError, match="action ID"):
        outcomes(StaticGame.from_config(BASE), action, 0)


@pytest.mark.parametrize(
    "change",
    [
        dict(arrival=-1),
        dict(customer_buy=2),
        dict(sensitivity=0),
        dict(fee=-1),
        dict(intercept=math.inf),
        dict(offsets=(1, 1, 2)),
    ],
)
def test_bad_parameters_rejected(change):
    with pytest.raises(ValueError):
        replace(StaticGame.from_config(BASE), **change)


def test_payoff_classifier_rejects_missing_duplicate_and_nonfinite_rows():
    rows = payoff_table(StaticGame.from_config(BASE))
    for bad in (
        rows[:-1],
        rows + [rows[0]],
        [rows[0] | {"profit_1": math.nan}, *rows[1:]],
    ):
        with pytest.raises(ValueError):
            classify_payoffs(bad)
    with pytest.raises(ValueError):
        classify_payoffs(rows, tolerance=-1)


def test_cli_writes_complete_tables_and_preserves_failed_checks(tmp_path, monkeypatch):
    # A failed sampling check remains in the CSV and causes a nonzero exit.
    original = CLI.monte_carlo

    def failing(*args, **kwargs):
        rows = original(*args, **kwargs)
        rows[0]["passed"] = False
        return rows

    monkeypatch.setattr(CLI, "monte_carlo", failing)
    result = CLI.main(
        [
            "--configs",
            str(ROOT / "configs/base.json"),
            "--samples",
            "2",
            "--output",
            str(tmp_path),
        ]
    )
    assert result == 1
    for filename, size in (
        ("static_payoffs.csv", 81),
        ("equilibrium_candidates.csv", 81),
        ("probability_checks.csv", 72),
        ("unilateral_deviations.csv", 18),
    ):
        with (tmp_path / filename).open() as stream:
            assert len(list(csv.DictReader(stream))) == size
    summary = json.loads((tmp_path / "p2_a2_static_summary.json").read_text())
    assert summary["passed"] is False
    assert summary["total_simulator_trials"] == 12

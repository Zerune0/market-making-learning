"""P3-A2: the audit must accept correct learners and notice planted faults."""

import copy
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import audit_integration as audit  # noqa: E402

from qd2.agents.base import DEALERS  # noqa: E402
from qd2.env import load_config  # noqa: E402

FIXTURE = json.loads(audit.CASES.read_text(encoding="utf-8"))
SCENARIOS = audit.p3a1.load_fixture()
BASE = load_config(ROOT / FIXTURE["base_config"])
PUBLIC = BASE["public_config"]
RUN = {
    "run_id": "p3a2-test",
    "master_seed": 5,
    "episodes": 2,
    "opponent_action_id": 0,
}


def learner(name):
    try:
        return audit.load_learner(FIXTURE, name)
    except audit.Unavailable as error:
        pytest.skip(str(error))


def one_case(name, loaded, scenario="opposite_limits"):
    chosen = next(s for s in SCENARIOS["scenarios"] if s["id"] == scenario)
    return audit.audit_case(SCENARIOS, BASE, name, loaded, chosen, "random_legal", 1)[0]


def status(rows):
    return {row["check"]: row["status"] for row in rows}


@pytest.mark.parametrize("scenario", ["opposite_limits", "last_step"])
@pytest.mark.parametrize("name", ["q", "model"])
def test_learners_agree_with_the_independent_calculations(name, scenario):
    results = status(one_case(name, learner(name), scenario))
    assert set(results.values()) == {"pass"}


def test_reward_check_uses_one_liquidation_and_own_fill_only():
    feedback = {
        "shared_state": {
            "inventories": {"dealer_0": 1, "dealer_1": 0},
            "time_remaining": 1,
            "reference_price": 100,
        },
        "joint_action": {"dealer_0": 2, "dealer_1": 0},
        "order_side": "sell",
        "outcome": "dealer_0",
    }
    # Bid offset 1, fee 0.05, inventory 2 after the buy, price up by one.
    edge = 1 - PUBLIC["fee"]
    held = 2 - 4 * PUBLIC["inventory_penalty"] - 2 * PUBLIC["liquidation_cost"]
    assert audit.recomputed_reward(feedback, "dealer_0", 101, PUBLIC) == pytest.approx(
        edge + held
    )
    assert audit.recomputed_reward(feedback, "dealer_1", 101, PUBLIC) == 0
    feedback["shared_state"]["time_remaining"] = 2
    assert audit.recomputed_reward(feedback, "dealer_0", 101, PUBLIC) == pytest.approx(
        edge + held + 2 * PUBLIC["liquidation_cost"]
    )


@pytest.mark.parametrize("fault", ["rival_reward", "extra_liquidation", "bootstrap"])
def test_wrong_q_updates_are_detected_although_the_run_completes(fault):
    cls, arguments, source = learner("q")

    class Faulty(cls):
        def update(self, observation, action_id, result):
            result = copy.deepcopy(result)
            rewards = result["rewards"]
            if fault == "rival_reward":
                rewards.update(zip(DEALERS, [rewards[d] for d in reversed(DEALERS)]))
            elif fault == "extra_liquidation" and result["terminal"]:
                rewards[self.dealer_id] -= 0.2
            elif fault == "bootstrap" and not result["terminal"]:
                rewards[self.dealer_id] += 0.01
            super().update(observation, action_id, result)

    # This test file imports the environment, which P3-A1's object search rejects.
    Faulty.__module__ = cls.__module__
    results = status(one_case("q", (Faulty, arguments, source)))
    assert results["q_update"] == "fail"
    assert results["packet"] == results["reward"] == "pass"


def test_wrong_packets_and_rewards_are_detected():
    rows, _ = audit.play(*learner("q")[:2], BASE, RUN)
    dealer = DEALERS[0]

    def payloads():
        result = []
        for row in rows:
            fb = row["feedback"]
            last = row["terminal"]
            result.append(
                (
                    audit.expected_observation(fb, dealer),
                    fb["joint_action"][dealer],
                    {
                        "feedback": copy.deepcopy(fb),
                        "terminal": last,
                        "truncated": False,
                        "termination_reason": "horizon" if last else None,
                        "rewards": {d: row["dealers"][d]["reward"] for d in DEALERS},
                    },
                )
            )
        return result

    assert audit.check_packets(payloads(), rows, dealer)[1] == 0
    assert audit.check_rewards(payloads(), rows, PUBLIC)[1] < 1e-10
    damaged = payloads()
    damaged[-1][2]["terminal"] = False
    damaged[3][0]["q_opponent_inventory"] += 1
    damaged[4][2]["feedback"]["joint_action"][DEALERS[1]] = 7
    assert audit.check_packets(damaged, rows, dealer)[1] == 3
    damaged[7][2]["rewards"][dealer] += 0.5
    assert audit.check_rewards(damaged, rows, PUBLIC)[1] == pytest.approx(0.5)


def test_model_count_checks_detect_missing_nonfills_and_rival_actions():
    rows, agent = audit.play(*learner("model")[:2], BASE, RUN)
    dealer = DEALERS[0]
    assert audit.check_observation_counts(agent, rows, dealer)[1] == 0
    assert audit.check_opponent_counts(agent, rows, dealer)[1] < 1e-10
    agent.fills.cells = {k: n for k, n in agent.fills.cells.items() if k[1] is not None}
    assert audit.check_observation_counts(agent, rows, dealer)[1] > 0
    agent.opponent.N /= agent.zeta  # Skip one episode's decay.
    assert audit.check_opponent_counts(agent, rows, dealer)[1] > 0


def test_known_planner_matches_the_environment_and_a_changed_law_does_not(monkeypatch):
    compared, worst = audit.audit_known_planner(BASE, horizons=(1,))
    assert compared > 25 * 81 and worst < 1e-12
    original = audit.KnownModel

    def changed(config):
        model = original(config)
        model.liquidation += 0.1
        return model

    monkeypatch.setattr(audit, "KnownModel", changed)
    assert audit.audit_known_planner(BASE, horizons=(1,))[1] == pytest.approx(0.2)


def test_q_learner_passes_every_saved_case():
    for case in FIXTURE["cases"]:
        assert audit.run_finding(FIXTURE, BASE, case, "q")[1] == 0


def test_committed_table_covers_both_learners_and_assigns_every_failure():
    path = ROOT / "results/validation/integration_results.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert tuple(rows[0]) == audit.FIELDS
    assert {r["learner"] for r in rows} >= {"q", "model"}
    cases = {c["id"] for c in FIXTURE["cases"]}
    for row in rows:
        assert row["status"] in ("pass", "fail", "not_applicable")
        assert (row["status"] == "fail") == bool(row["finding"]) == bool(row["owner"])
        assert not row["finding"] or row["finding"] in cases


def test_frequency_repeats_the_saved_case_over_seeds():
    cases = {c["id"]: c for c in FIXTURE["cases"]}
    resume = {
        **cases["F1"],
        "frequency": [{"seeds": 2, "episodes": 1, "stops": [1, 7]}],
    }
    assert audit.frequency(resume, "q", workers=1) == [
        (2, "stop after step 1", 0),
        (2, "stop after step 7", 0),
    ]
    first_plan = {**cases["F4"], "frequency": [{"seeds": 3, "episodes": 1}]}
    assert audit.frequency(first_plan, "model", workers=1) == [(3, "all seeds", 0)]


def test_command_reports_a_missing_learner(monkeypatch, capsys):
    def missing(*_):
        raise audit.Unavailable("not on this branch")

    monkeypatch.setattr(audit, "load_learner", missing)
    assert audit.main(["--case", "F1"]) == 2
    assert "Cannot run" in capsys.readouterr().out

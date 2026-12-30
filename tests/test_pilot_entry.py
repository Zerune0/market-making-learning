"""P4-A1: the entry audit accepts the real learners and notices planted faults."""

import copy
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import audit_pilot_entry as entry  # noqa: E402

from qd2.agents.base import DEALERS  # noqa: E402
from qd2.benchmarks import simulator_projection  # noqa: E402
from qd2.env import load_config  # noqa: E402

CASES = json.loads(entry.CASES.read_text(encoding="utf-8"))
BASE = load_config(ROOT / CASES["base_config"])
LEARNERS = entry.load_learners()
PACKETS = entry.p3a1.load_fixture()["learner_packets"]
VERSIONS = {"interface_sha256", "config_sha256"}
PILOT_CHECKS = {"pilot_plan", "pilot_logs"}  # Need B's pilot runner.


@pytest.fixture(scope="module")
def result():
    return entry.run_audit(CASES, BASE, LEARNERS)


def test_all_pairings_pass_and_the_saved_table_matches(result):
    records, counts, _ = result
    assert {r["status"] for r in records} == {"pass"}
    assert set(counts) == {"Q-Q", "Model-Q", "Q-Model", "Model-Model"}
    assert all(n > 0 for total in counts.values() for n in total.values())
    path = ROOT / "results/validation/pilot_entry_smoke.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert {r["kind"] for r in saved} == {"smoke_test"}
    assert {r["status"] for r in saved} == {"pass"}

    def comparable(rows):
        return [
            {k: str(v) for k, v in r.items() if k not in VERSIONS}
            for r in rows
            if r["check"] not in PILOT_CHECKS
        ]

    assert comparable(saved) == comparable(records)


def changed(rows, damage):
    rows = copy.deepcopy(rows)
    damage(rows)
    return entry.replay_ledger(rows, BASE)[1]


def test_ledger_detects_wrong_cash_masks_and_liquidation(result):
    rows = result[2]["Model-Model", "neutral"]
    assert changed(rows, lambda r: None) < 1e-10
    fill = next(i for i, r in enumerate(rows) if r["feedback"]["outcome"] in DEALERS)

    def price(r):
        r[fill]["feedback"]["execution_price"] += 1

    def liquidation(r):
        r[-1]["dealers"][DEALERS[1]]["profit"] -= 0.4

    def reward(r):
        r[5]["dealers"][DEALERS[0]]["reward"] += 0.01

    def mask(r):
        r[3]["feedback"]["action_masks"][DEALERS[0]]["bid"] = False

    def inventory(r):
        r[fill]["dealers"][DEALERS[0]]["q_after_execution"] += 1

    for damage in (price, liquidation, reward, mask, inventory):
        assert changed(rows, damage) > 0.001


def one_run(learners, seats=("Model", "Q"), stops=()):
    checks, _ = entry.smoke_run(
        learners, PACKETS, BASE, CASES["starts"][3], seats, "p4a1-test", 5, stops
    )
    return {name for name, (_, worst) in checks.items() if worst > entry.TOLERANCE}


def faulty(name, make):
    cls, arguments, source = LEARNERS[name]
    fault = make(cls)
    fault.__module__ = cls.__module__
    return {**LEARNERS, name: (fault, arguments, source)}


def test_learner_faults_are_assigned_to_the_right_check():
    def double_liquidation(cls):
        class Faulty(cls):
            def update(self, observation, action_id, result):
                result = copy.deepcopy(result)
                if result["terminal"]:
                    result["rewards"][self.dealer_id] -= 0.2
                super().update(observation, action_id, result)

        return Faulty

    def miscounts_the_rival(cls):
        class Faulty(cls):
            def update(self, observation, action_id, result):
                super().update(observation, action_id, result)
                if self.mode == "training":
                    self.opponent.N = self.opponent.N * 1.01

        return Faulty

    def replans_on_restore(cls):
        class Faulty(cls):
            def restore(self, state):
                super().restore(state)
                self._plan()

        return Faulty

    assert one_run(LEARNERS, stops=(1,)) == set()
    assert one_run(faulty("Q", double_liquidation)) == {"q_learning"}
    assert one_run(faulty("Model", miscounts_the_rival)) == {"model_learning"}
    late = one_run(
        faulty("Model", replans_on_restore), ("Model", "Model"), stops=(1, 2, 3, 5, 13)
    )
    assert late == {"resume"}


def test_no_inventory_config_cannot_pass_as_the_inventory_market():
    assert entry.check_no_inventory(BASE, LEARNERS)[1] == 0
    static = simulator_projection(BASE)
    assert static["config_id"].endswith("static-no-inventory")


def test_wrong_hand_value_and_missing_step_type_fail(result):
    runs = result[2]
    cases = copy.deepcopy(CASES["inspected"])
    assert entry.check_inspected(cases, runs)[1] < 1e-10
    cases[0]["rewards"][1] = 1.0
    assert entry.check_inspected(cases, runs)[1] == pytest.approx(0.1)
    neutral = runs["Q-Q", "neutral"][:3]
    assert entry.transition_types(neutral)["terminal_with_inventory"] == 0


def test_pilot_logs_are_checked_against_their_scenario(tmp_path, result):
    rows = copy.deepcopy(result[2]["Q-Q", "neutral"])
    folder = tmp_path / "run"
    folder.mkdir()
    plan = {
        "run_id": "run",
        "scenario": "inventory_smoke",
        "training": 1,
        "frozen_evaluation": 0,
        "horizon": 50,
    }

    def audit(scenario="inventory_smoke"):
        settings = {"environment": BASE, "plan": {**plan, "scenario": scenario}}
        (folder / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        text = "\n".join(json.dumps(r) for r in rows)
        (folder / "raw.jsonl").write_text(text, encoding="utf-8")
        ((_, compared, worst),) = entry.check_pilot_logs(tmp_path, BASE)
        assert compared == 100
        return worst

    assert audit() < 1e-10
    assert audit("no_inventory_diagnostic") == float("inf")
    rows[4]["dealers"][DEALERS[0]]["reward"] += 0.5
    assert audit() == pytest.approx(0.5)
    with pytest.raises(ValueError, match="No raw.jsonl"):
        entry.check_pilot_logs(folder, BASE)


def test_every_check_has_an_owner(result):
    assert {r["check"] for r in result[0]} | PILOT_CHECKS == set(entry.OWNER)

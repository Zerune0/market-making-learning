"""P3-A3: the former failures stay fixed, and the sign-off notices if they return."""

import copy
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import sign_off_integration as signoff  # noqa: E402

from qd2.agents.base import DEALERS  # noqa: E402
from qd2.env import load_config  # noqa: E402

audit = signoff.audit
FINDINGS = json.loads(audit.CASES.read_text(encoding="utf-8"))
FIXTURE = json.loads(signoff.CASES.read_text(encoding="utf-8"))
BASE = load_config(ROOT / FIXTURE["base_config"])
LEARNERS = {name: audit.load_learner(FINDINGS, name) for name in ("q", "model")}
VERSIONS = {"learner_source_sha256", "interface_sha256", "config_sha256"}


def failed(name, faulty):
    """Checks that fail when one learner is replaced by a faulty subclass."""
    cls, arguments, source = LEARNERS[name]
    faulty.__module__ = cls.__module__
    learners = {**LEARNERS, name: (faulty, arguments, source)}
    rows = signoff.sign_off(FINDINGS, FIXTURE, BASE, learners)
    return {(r["check"], r["learner"]) for r in rows if r["status"] == "fail"}


def test_every_check_passes_and_the_saved_table_matches():
    rows = signoff.sign_off(FINDINGS, FIXTURE, BASE)
    assert {r["status"] for r in rows} == {"pass"}
    assert {r["check"] for r in rows} >= {c["id"] for c in FINDINGS["cases"]}
    path = ROOT / "results/validation/integration_signoff.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    # The version columns record what was signed off, so later edits may change them.
    assert [{k: v for k, v in r.items() if k not in VERSIONS} for r in saved] == [
        {k: str(v) for k, v in r.items() if k not in VERSIONS} for r in rows
    ]


def test_hand_ledger_is_consistent_with_its_own_cash_and_rewards():
    case = FIXTURE["trajectory"]
    public = BASE["public_config"]
    for role in signoff.ROLES:
        steps = [s["expected"][role] for s in case["steps"]]
        rewards = [s["reward"] for s in steps]
        # Starting wealth is zero, so final cash is reward plus the penalties.
        assert sum(rewards) + sum(s["penalty"] for s in steps) == pytest.approx(
            case["final_cash"][role]
        )
        assert sum(
            public["gamma"] ** t * r for t, r in enumerate(rewards)
        ) == pytest.approx(case["discounted_return"][role])
        assert [s["liquidation"] for s in steps[:-1]] == [0, 0, 0]


def old_resume(cls):
    class Faulty(cls):
        def restore(self, state):
            super().restore(state)
            self._plan()

    return Faulty


def old_public_config(cls):
    class Faulty(cls):
        def _validated(self, model):
            return super()._validated(
                {**model, "public_config": copy.deepcopy(self.public_config)}
            )

    return Faulty


def old_failed_restore(cls):
    class Faulty(cls):
        def restore(self, state):
            try:
                super().restore(state)
            except ValueError:
                self.decisions = state["model"]["decisions"]
                raise

    return Faulty


def old_first_plan(cls):
    class Faulty(cls):
        def _plan(self):
            # As at 234cbe9: no plan in reset, only when one is first needed.
            return super()._plan() if self._ready else None

        def q_values(self, observation):
            self._plan()
            return super().q_values(observation)

        def _update_record(self, *arguments):
            return super()._update_record(*arguments) if self._plan_inputs else {}

    return Faulty


def old_update_log(cls):
    class Faulty(cls):
        def update(self, observation, action_id, result):
            super().update(observation, action_id, result)
            self.last_update = None

    return Faulty


@pytest.mark.parametrize(
    "finding,fault",
    [
        ("F1", old_resume),
        ("F2", old_public_config),
        ("F3", old_failed_restore),
        ("F5", old_update_log),
    ],
)
def test_each_former_fault_is_detected_if_it_returns(finding, fault):
    found = failed("model", fault(LEARNERS["model"][0]))
    assert (finding, "model") in found
    assert not any(learner == "q" for _, learner in found)


def test_a_first_plan_built_after_data_is_detected():
    cls, arguments, _ = LEARNERS["model"]
    faulty = old_first_plan(cls)
    faulty.__module__ = cls.__module__
    case = next(c for c in FINDINGS["cases"] if c["id"] == "F4")
    assert audit.case_first_plan(faulty, arguments, BASE, case)[1] == 1


@pytest.mark.parametrize("fault", ["second_liquidation", "late_reward", "rival_reward"])
def test_wrong_reward_treatment_changes_the_hand_checked_q_values(fault):
    cls = LEARNERS["q"][0]

    class Faulty(cls):
        previous = 0.0

        def update(self, observation, action_id, result):
            result = copy.deepcopy(result)
            rewards, me = result["rewards"], self.dealer_id
            if fault == "second_liquidation" and result["terminal"]:
                rewards[me] -= 0.2
            elif fault == "late_reward":
                rewards[me], self.previous = self.previous, rewards[me]
            elif fault == "rival_reward":
                rewards.update(zip(DEALERS, [rewards[d] for d in reversed(DEALERS)]))
            super().update(observation, action_id, result)

    assert ("learned_values", "q") in failed("q", Faulty)


def test_wrong_discount_or_liquidation_changes_the_first_plan():
    cls, arguments, _ = LEARNERS["model"]
    for field, value in (("gamma", 0.9), ("liquidation_cost", 0.4)):
        other = copy.deepcopy(BASE)
        other["public_config"][field] = value
        oracle = signoff.prior_oracle(BASE, FIXTURE)
        assert (
            signoff.check_first_plan(cls, arguments, other, FIXTURE, oracle)[1] > 0.01
        )


def test_seeing_the_rivals_current_id_is_detected(monkeypatch):
    cls, arguments, _ = LEARNERS["q"]
    shown = []
    original = signoff.SwitchingRival.act

    def leaking(self, observation):
        shown.append(original(self, observation))
        return shown[-1]

    class Peeking(cls):
        def act(self, observation):
            super().act(observation)
            return 8 if shown and shown[-1] == 8 else 0

    monkeypatch.setattr(signoff.SwitchingRival, "act", leaking)
    assert signoff.check_simultaneous(Peeking, arguments, BASE, FIXTURE)[1] > 0


def test_command_reports_failure(tmp_path, monkeypatch, capsys):
    output = tmp_path / "signoff.csv"
    assert signoff.main(["--output", str(output)]) == 0
    assert "14 checks, 0 failed" in capsys.readouterr().out
    monkeypatch.setattr(signoff, "check_ledger", lambda *_: (1, 0.5))
    assert signoff.main(["--output", str(output)]) == 1
    assert "max difference 0.5" in output.read_text(encoding="utf-8")

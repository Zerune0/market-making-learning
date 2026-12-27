"""P3-A1: fixed opponents, saved scenarios and the learner information boundary."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import check_agent_integration as check  # noqa: E402

from qd2.agents.base import DEALERS  # noqa: E402
from qd2.agents.baselines import AgentRuntime, FixedAgent  # noqa: E402
from qd2.env import MarketEnvironment, enumerate_transitions, load_config  # noqa: E402
from qd2.oracle import Oracle  # noqa: E402
from qd2.seeds import seed_bundle  # noqa: E402

FIXTURE = check.load_fixture()
BASE = load_config(ROOT / FIXTURE["base_config"])
SCENARIOS = {s["id"]: s for s in FIXTURE["scenarios"]}
PLANNER = ROOT / "docs/design/planner_reference.py"


def run(factory, scenario="neutral", opponent="fixed_wide", seat=0, **options):
    return check.run_case(
        FIXTURE, BASE, factory, SCENARIOS[scenario], opponent, seat, **options
    )


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("opponent", FIXTURE["opponents"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_two_different_agents_run_every_case(scenario, opponent, seat):
    planner = check.load_agent(f"{PLANNER}:PlannerAgent")
    for factory, options in (
        (FixedAgent, {}),
        (planner, {"assume_greedy": True}),
    ):
        rows, summaries, _ = run(factory, scenario, opponent, seat, **options)
        assert len(rows) == SCENARIOS[scenario]["initial_state"]["time_remaining"]
        assert rows[-1]["terminal"] and len(summaries) == 1


def test_scenarios_change_only_start_state_and_horizon():
    for scenario in SCENARIOS.values():
        config = check.scenario_config(BASE, scenario, 0)
        assert config["simulator_private"] == BASE["simulator_private"]
        changed = {
            k
            for k, v in config["public_config"].items()
            if v != BASE["public_config"][k]
        }
        assert changed == ({"horizon"} if scenario["id"] == "last_step" else set())


@pytest.mark.parametrize("scenario", ["no_arrival", "outside_rejection"])
def test_saved_event_holds_for_every_joint_action(scenario):
    case = SCENARIOS[scenario]
    config = check.scenario_config(BASE, case, 0)
    seeds = seed_bundle(
        case["master_seed"], case["run_id"], "training", "environment", episode=0
    )
    env = MarketEnvironment()
    for a in range(9):
        for b in range(9):
            env.reset(seeds, config)
            feedback = env.step(dict(zip(DEALERS, (a, b))))["feedback"]
            for key, value in case["expected"]["first_event"].items():
                assert feedback[key] == value


def test_boundaries_are_exercised_and_random_opponent_varies():
    for scenario, q in (("both_at_upper_limit", 2), ("both_at_lower_limit", -2)):
        rows, _, _ = run(FixedAgent, scenario, "random_legal")
        feedback = rows[0]["feedback"]
        assert set(feedback["shared_state"]["inventories"].values()) == {q}
        side = "bid_price" if q == 2 else "ask_price"
        assert all(v[side] is None for v in feedback["realized_quotes"].values())
        assert len({r["feedback"]["joint_action"]["dealer_1"] for r in rows}) > 3


@pytest.mark.parametrize("damage", ["trade", "mask", "policy"])
def test_row_checks_reject_boundary_and_policy_violations(damage):
    rows, _, _ = run(FixedAgent, "both_at_upper_limit")
    row = deepcopy(rows[0])
    feedback = row["feedback"]
    if damage == "trade":
        feedback.update(order_side="sell", outcome="dealer_1")
    elif damage == "mask":
        feedback["action_masks"]["dealer_1"]["bid"] = True
    else:
        feedback["joint_action"]["dealer_1"] = 0
    with pytest.raises(ValueError):
        check.check_rows([row], "dealer_1", FIXTURE["opponents"]["fixed_wide"])


class ProbingAgent(FixedAgent):
    """Deliberately look for diagnostic names in everything it is given."""

    def __init__(self):
        super().__init__()
        self.found, self.calls = [], set()

    def probe(self, call, packet, names):
        self.calls.add(call)
        paths = check.field_paths(packet)
        self.found += [(call, p) for p in paths if p.rpartition(".")[2] in names]

    def reset(self, **arguments):
        self.probe("reset", arguments, self.secrets)
        super().reset(**arguments)

    def act(self, observation):
        current = {"joint_action", "realized_quotes", "order_side", "outcome"}
        self.probe("act", observation, self.secrets | current)
        with pytest.raises(KeyError):
            observation["joint_action"]
        with pytest.raises(KeyError):
            self.public_config["fill_sensitivity"]
        return super().act(observation)

    def update(self, observation, action_id, result):
        self.probe("update", result, self.secrets)
        super().update(observation, action_id, result)


def test_probing_agent_finds_no_truth_rival_quote_or_oracle_value():
    ProbingAgent.secrets = (
        set(BASE["simulator_private"])
        | check.DIAGNOSTIC_KEYS
        | {"q_values", "oracle_value", "oracle_action_id", "rng", "cash"}
        | {"arrival", "side", "allocation", "price", "master_seed"}
    )
    learner = ProbingAgent()
    # This test module imports the environment and the oracle, so the object audit
    # correctly refuses the agent, but only after every packet has been probed.
    with pytest.raises(check.InformationLeak, match="qd2.oracle"):
        run(lambda: learner)
    assert learner.calls == {"reset", "act", "update"} and learner.found == []


@pytest.mark.parametrize(
    ("call", "name", "path"),
    [
        ("reset", "public_config", "fill_sensitivity"),
        ("act", "observation", "joint_action"),
        ("act", "observation", "oracle_value"),
        ("update", "result", "audit_only"),
    ],
)
def test_injected_fields_are_rejected_before_the_agent_sees_them(call, name, path):
    class Untouched:
        def __getattr__(self, attribute):
            raise AssertionError("The leaked packet reached the agent")

    audited = check.AuditedAgent(Untouched(), FIXTURE["learner_packets"])
    packets = {
        "public_config": deepcopy(BASE["public_config"]),
        "observation": check.expected_first_observation(SCENARIOS["neutral"], 0),
        "result": {},
    }
    packets[name][path] = 1
    with pytest.raises(check.InformationLeak, match=path):
        if call == "reset":
            audited.reset(
                dealer_id="dealer_0",
                public_config=packets["public_config"],
                seed_bundle={},
                mode="training",
                checkpoint=None,
            )
        elif call == "act":
            audited.act(packets["observation"])
        else:
            audited.update(packets["observation"], 0, packets["result"])


def test_agents_holding_diagnostics_are_rejected():
    oracle = Oracle(BASE, opponent=8)
    with pytest.raises(check.InformationLeak, match="qd2.oracle"):
        run(oracle.as_agent)

    def holding(value):
        agent = AgentRuntime()
        agent.notes = value
        return check.held_diagnostics(agent)

    assert holding({"estimates": [0.5, 1.2]}) == []
    assert holding([{"simulator_private": {}}])
    assert holding(MarketEnvironment())
    assert holding(oracle.value)
    assert holding(lambda: oracle)


def test_agent_module_importing_the_environment_is_rejected(tmp_path):
    source = tmp_path / "peeking_agent.py"
    source.write_text(
        "from qd2.agents.baselines import FixedAgent\n"
        "from qd2.env import load_config\n"
        "class Peek(FixedAgent):\n    pass\n",
        encoding="utf-8",
    )
    with pytest.raises(check.InformationLeak, match="load_config comes from qd2.env"):
        run(check.load_agent(f"{source}:Peek"))


def test_true_law_is_seat_symmetric_so_one_oracle_serves_both_seats():
    for q0, q1, a0, a1 in [(0, 0, 0, 8), (2, -2, 3, 7), (-2, 1, 5, 2)]:
        laws = []
        for seat in (0, 1):
            learner, rival = check.seats(seat)
            state = {
                "reference_price": 100,
                "cash": dict.fromkeys(DEALERS, 0),
                "inventories": {learner: q0, rival: q1},
                "time_remaining": 2,
            }
            law = {}
            for row in enumerate_transitions(BASE, state, {learner: a0, rival: a1}):
                after = row["inventory_after_execution"]
                key = (after[learner], after[rival])
                mass, reward = law.get(key, (0, 0))
                p = row["probability"]
                law[key] = (mass + p, reward + p * row["rewards"][learner])
            laws.append(law)
        assert laws[0].keys() == laws[1].keys()
        for key, values in laws[0].items():
            assert values == pytest.approx(laws[1][key], abs=1e-12)


def test_oracle_must_match_the_run_config_and_opponent():
    last = check.scenario_config(BASE, SCENARIOS["last_step"], 1)
    config = check.oracle_config(BASE, last)
    oracle = Oracle(config, opponent=8)
    check.check_oracle(oracle, config, 8)
    with pytest.raises(ValueError, match="another opponent"):
        check.check_oracle(oracle, config, 0)
    with pytest.raises(ValueError, match="different configuration"):
        check.check_oracle(oracle, BASE, 8)
    changed = deepcopy(config)
    changed["simulator_private"]["fill_sensitivity"] = 2.0
    with pytest.raises(ValueError, match="different configuration"):
        check.check_oracle(oracle, changed, 8)


def test_cli_exports_raw_rows_and_separate_oracle_reference(tmp_path):
    out = tmp_path / "run"
    arguments = ["--agent", "qd2.agents.baselines:FixedAgent", "--output", str(out)]
    arguments += ["--scenario", "last_step", "--scenario", "neutral", "--episodes", "2"]
    assert check.main(arguments) == 0

    def lines(name):
        return [json.loads(x) for x in (out / name).read_text().splitlines()]

    raw, oracle = lines("raw_transitions.jsonl"), lines("oracle_reference.jsonl")
    assert len(raw) == len(oracle) == (1 + 50) * 2 * 3 * 2
    assert not any("oracle" in path for r in raw for path in check.field_paths(r))
    for row in oracle:
        assert row["action_gap"] >= 0
        assert (row["action_id"] in row["optimal_ids"]) == (row["action_gap"] < 1e-12)
    summary = lines("summary.jsonl")
    assert len(summary) == 24 and all("oracle" in s for s in summary)
    metadata = json.loads((out / "metadata.json").read_text())
    assert metadata["completed_cases"] == 12 and metadata["failures"] == []
    solved = metadata["oracles"]
    assert {(o["horizon"], o["opponent"]) for o in solved} == {
        (h, opponent) for h in (1, 50) for opponent in (0, 8, "uniform")
    }
    # At the full horizon the oracle must be the one for the accepted base config.
    assert all(
        (o["config_sha256"] == metadata["base_config_sha256"]) == (o["horizon"] == 50)
        for o in solved
    )
    with pytest.raises(SystemExit):  # Never overwrite an earlier export.
        check.main(arguments)


def test_cli_reports_an_agent_without_exploration_metadata(tmp_path, capsys):
    arguments = ["--agent", f"{PLANNER}:PlannerAgent", "--scenario", "last_step"]
    assert check.main([*arguments, "--output", str(tmp_path / "a")]) == 1
    assert "last_exploration" in capsys.readouterr().out
    assert (
        check.main([*arguments, "--assume-greedy", "--output", str(tmp_path / "b")])
        == 0
    )

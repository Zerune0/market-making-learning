import copy
import importlib.util
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from random import Random

import pytest

from qd2.agents.base import DEALERS
from qd2.agents.baselines import FixedAgent, RandomLegalAgent
from qd2.env import MarketEnvironment, enumerate_transitions, load_config
from qd2.seeds import ENVIRONMENT, seed_bundle

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    p: load_config(ROOT / p) for p in ("configs/debug.json", "configs/base.json")
}
FIXTURES = json.loads((ROOT / "fixtures/accounting_cases.json").read_text())
SEEDS = {k: i + 101 for i, k in enumerate(ENVIRONMENT)}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


C = module("c_for_environment", "docs/design/planner_reference.py")
DEMO = module("environment_demo", "scripts/demo_environment.py")


def assert_packet(actual, expected):
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for k in expected:
            assert_packet(actual[k], expected[k])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected, strict=True):
            assert_packet(a, e)
    elif type(expected) is float:
        assert actual == pytest.approx(expected, rel=0, abs=1e-10)
    else:
        assert actual == expected
        if type(expected) in (int, bool):
            assert type(actual) is type(expected)


@pytest.mark.parametrize("case", FIXTURES["cases"], ids=lambda c: c["id"])
def test_all_literal_a3_cases_in_real_environment(case):
    env = MarketEnvironment(allow_unapproved_fixture=True)
    config = CONFIGS[case["config"]]
    before = env.reset_fixture(seed=SEEDS, config=config, state=case["before"])
    result = env.step_forced(case["joint_action"], case["event"])
    audit = env.audit_last_step()
    assert result["terminal"] is case["expected"]["terminal"]
    for d in DEALERS:
        for field, expected in case["expected"][d].items():
            actual = audit["ledger"][d][field]
            if field.startswith("inventory_after"):
                assert actual == expected and type(actual) is int
            else:
                assert actual == pytest.approx(expected, rel=0, abs=1e-10)
        assert result["rewards"][d] == pytest.approx(
            case["expected"][d]["reward"], rel=0, abs=1e-10
        )
        agent = FixedAgent(case["joint_action"][d], allow_unapproved_fixture=True)
        agent.reset(
            dealer_id=d,
            public_config=config["public_config"],
            seed_bundle=seed_bundle(20, "a3-case", "fixture", d),
            mode="training",
        )
        assert agent.act(before[d]) == case["joint_action"][d]
        agent.update(before[d], case["joint_action"][d], result)
    assert audit["rng"]["draw_counts"] == dict.fromkeys(ENVIRONMENT, 0)


def test_a2_packet_shape_fields_and_reward_ownership():
    packet = json.loads((ROOT / "docs/examples/step_example.json").read_text())
    for example in packet["examples"]:
        # A2's literal H=3 example permits a +1 price move; do not alter A3 debug.
        config = copy.deepcopy(CONFIGS["configs/base.json"])
        config["public_config"] = packet["public_config"]
        config["approved_for_integration"] = packet["public_config"][
            "approved_for_integration"
        ]
        config["simulator_private"]["fill_sensitivity"] = 0.5
        first = example["before"]["dealer_0"]
        state = dict(
            reference_price=first["reference_price"],
            time_remaining=first["time_remaining"],
            cash=example["audit_only"]["cash_before"],
            inventories={d: example["before"][d]["q_self_inventory"] for d in DEALERS},
        )
        env = MarketEnvironment(allow_unapproved_fixture=True)
        assert (
            env.reset_fixture(seed=SEEDS, config=config, state=state)
            == example["before"]
        )
        feedback = example["after"]["feedback"]
        event = {
            k: feedback[k] for k in ("opportunity_occurred", "order_side", "outcome")
        }
        event["price_increment"] = example["audit_only"]["price_move"]
        assert_packet(env.step_forced(example["joint_action"], event), example["after"])


def test_debug_episode_both_ledgers_terminal_once_and_lifecycle():
    env = MarketEnvironment(allow_unapproved_fixture=True)
    with pytest.raises(RuntimeError):
        env.step({"dealer_0": 0, "dealer_1": 8})
    config = CONFIGS["configs/debug.json"]
    env.reset(SEEDS, config)
    with pytest.raises(RuntimeError):
        env.audit_last_step()
    rows, meta = DEMO.rollout(config, allow_unapproved_fixture=True)
    expected = FIXTURES["debug_replay_expectation"]
    assert meta["discounted_return"] == pytest.approx(
        expected["discounted_return"], rel=0, abs=1e-10
    )
    assert meta["final_state"]["cash"] == pytest.approx(
        expected["final_cash"], rel=0, abs=1e-10
    )
    for row, rewards in zip(rows, expected["rewards"], strict=True):
        assert row["result"]["rewards"] == pytest.approx(rewards, rel=0, abs=1e-10)
    for event in config["debug_replay"]:
        result = env.step(event["joint_action"])
    assert result["terminal"] and result["termination_reason"] == "horizon"
    assert all(env.legal_actions(o) == () for o in result["observations"].values())
    assert env.audit_last_step()["state_after"]["inventories"] == dict.fromkeys(
        DEALERS, 0
    )
    with pytest.raises(RuntimeError):
        env.step({"dealer_0": 0, "dealer_1": 8})


@pytest.mark.parametrize("path", CONFIGS)
def test_all_inventory_and_joint_action_probabilities_against_c(path):
    config = CONFIGS[path]
    p, truth = config["public_config"], config["simulator_private"]
    fill = {
        k: truth[k]
        for k in ("arrival_probability", "fill_intercept", "fill_sensitivity")
    }
    fill["buy_share"] = truth["customer_buy_probability"]
    categories = {
        ("buy", "dealer_0"): "sell1",
        ("buy", "dealer_1"): "sell2",
        ("sell", "dealer_0"): "buy1",
        ("sell", "dealer_1"): "buy2",
    }
    for q0, q1, a0, a1 in itertools.product(
        range(-2, 3), range(-2, 3), range(9), range(9)
    ):
        state = {
            "inventories": dict(zip(DEALERS, (q0, q1))),
            "cash": dict.fromkeys(DEALERS, 0),
            "reference_price": 100,
            "time_remaining": 2,
        }
        rows = enumerate_transitions(config, state, dict(zip(DEALERS, (a0, a1))))
        actual = dict.fromkeys(C.OUTCOMES, 0.0)
        for row in rows:
            event = row["event"]
            category = categories.get((event["order_side"], event["outcome"]), "none")
            actual[category] += row["probability"]
            assert all(-2 <= q <= 2 for q in row["inventory_after_execution"].values())
            assert (
                sum(
                    row["inventory_after_execution"][d] != state["inventories"][d]
                    for d in DEALERS
                )
                <= 1
            )
            for d, q, action in zip(DEALERS, (q0, q1), (a0, a1)):
                reward = C.realized_reward(
                    q,
                    action,
                    row["inventory_after_execution"][d],
                    2,
                    p,
                    event["price_increment"],
                )
                assert row["rewards"][d] == pytest.approx(reward, rel=0, abs=1e-10)
        assert math.fsum(r["probability"] for r in rows) == pytest.approx(
            1, rel=0, abs=1e-12
        )
        assert actual == pytest.approx(
            C.outcome_probs(q0, q1, a0, a1, p, fill), rel=0, abs=1e-12
        )


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"dealer_0": 0},
        {"dealer_0": True, "dealer_1": 8},
        {"dealer_0": 0.5, "dealer_1": 8},
        {"dealer_0": 0, "dealer_1": 9},
    ],
)
def test_invalid_actions_consume_no_randomness_and_do_not_mutate(bad):
    env, control = (MarketEnvironment(allow_unapproved_fixture=True) for _ in range(2))
    for e in (env, control):
        e.reset(SEEDS, CONFIGS["configs/base.json"])
    with pytest.raises(ValueError):
        env.step(bad)
    assert env.step(dict(zip(DEALERS, (0, 8)))) == control.step(
        dict(zip(DEALERS, (0, 8)))
    )
    assert env.audit_last_step() == control.audit_last_step()


def test_bad_forced_event_mask_and_no_arrival_categories():
    env = MarketEnvironment(allow_unapproved_fixture=True)
    case = copy.deepcopy(FIXTURES["cases"][0])
    case["before"]["inventories"]["dealer_0"] = 2
    env.reset_fixture(seed=SEEDS, config=CONFIGS[case["config"]], state=case["before"])
    for event in (
        case["event"],
        case["event"] | {"outcome": list(DEALERS)},
        case["event"]
        | {"opportunity_occurred": False, "outcome": "no_trade", "order_side": None},
        case["event"] | {"price_increment": float("nan")},
    ):
        with pytest.raises(ValueError):
            env.step_forced(case["joint_action"], event)
    event = {
        "opportunity_occurred": False,
        "order_side": None,
        "outcome": None,
        "price_increment": 0,
    }
    result = env.step_forced(case["joint_action"], event)
    assert result["feedback"]["outcome"] is None
    assert env.audit_last_step()["rng"]["draw_counts"] == dict.fromkeys(ENVIRONMENT, 0)


def test_strict_config_and_seed_validation_and_approval_gate():
    with pytest.raises(ValueError):
        MarketEnvironment(allow_unapproved_fixture="false")
    for config in CONFIGS.values():
        unapproved = copy.deepcopy(config)
        unapproved["approved_for_integration"] = unapproved["public_config"][
            "approved_for_integration"
        ] = False
        with pytest.raises(ValueError, match="Unapproved"):
            MarketEnvironment().reset(SEEDS, unapproved)
    for keys, value in (
        (["public_config", "horizon"], True),
        (["public_config", "gamma"], float("nan")),
        (["simulator_private", "arrival_probability"], 1.1),
        (["initial_state", "inventories", "dealer_0"], 3),
    ):
        config = copy.deepcopy(CONFIGS["configs/base.json"])
        owner = config
        for key in keys[:-1]:
            owner = owner[key]
        owner[keys[-1]] = value
        with pytest.raises(ValueError):
            load_config(config)
    for bad in (
        {},
        SEEDS | {"extra": 1},
        SEEDS | {"arrival": True},
        SEEDS | {"price": -1},
    ):
        with pytest.raises(ValueError):
            MarketEnvironment(allow_unapproved_fixture=True).reset(
                bad, CONFIGS["configs/base.json"]
            )


def test_invalid_observation_is_not_silently_accepted():
    env = MarketEnvironment(allow_unapproved_fixture=True)
    original = env.reset(SEEDS, CONFIGS["configs/base.json"])["dealer_0"]
    for changed in (
        {"side_mask": None},
        {"legal_action_ids": None},
        {"q_self_inventory": False},
        {"time_remaining": 1},
        {"legal_action_ids": [True]},
    ):
        with pytest.raises(ValueError):
            env.legal_actions(original | changed)
    assert env.legal_actions(original) == tuple(range(9))


def test_four_streams_replay_and_state_isolation():
    config = CONFIGS["configs/base.json"]
    first, control = (
        MarketEnvironment(allow_unapproved_fixture=True) for _ in range(2)
    )
    obs = first.reset(SEEDS, config)
    control.reset(SEEDS, config)
    obs["dealer_0"]["q_self_inventory"] = 999
    expected_price_rng = Random(SEEDS["price"])
    price_law = config["simulator_private"]
    for step in range(config["public_config"]["horizon"]):
        actions = dict(zip(DEALERS, (step % 9, (step + 2) % 9)))
        table = first.transition_table(actions)
        result = first.step(actions)
        assert result == control.step(actions)
        audit = first.audit_last_step()
        u = expected_price_rng.random()
        expected_move = -1 if u < 0.25 else 0 if u < 0.75 else 1
        assert audit["price_move"] == expected_move
        assert audit["rng"]["draw_counts"] == dict.fromkeys(ENVIRONMENT, step + 1)
        assert any(
            row["event"]["outcome"] == result["feedback"]["outcome"]
            and row["next_state"] == audit["state_after"]
            for row in table
        )
        audit["state_after"]["cash"]["dealer_0"] = 999
        result["observations"]["dealer_0"]["time_remaining"] = 999
        assert first.audit_last_step() == control.audit_last_step()
    assert price_law == config["simulator_private"]


def test_sampled_frequencies_against_independent_fixed_state_expectation():
    config = copy.deepcopy(CONFIGS["configs/base.json"])
    config["public_config"]["horizon"] = 20000
    # Every attempt starts from the same state; preserve independent RNG streams.
    env = MarketEnvironment(allow_unapproved_fixture=True)
    env.reset(SEEDS, config)
    counts = Counter()
    price_counts = Counter()
    for _ in range(20000):
        env._state = {
            "inventories": dict.fromkeys(DEALERS, 0),
            "cash": dict.fromkeys(DEALERS, 0),
            "reference_price": 100,
            "time_remaining": 2,
        }
        result = env.step(dict.fromkeys(DEALERS, 4))
        counts[result["feedback"]["outcome"]] += 1
        price_counts[env.audit_last_step()["price_move"]] += 1
    weight = math.exp(-2)
    expected = {
        None: 0.2,
        "no_trade": 0.8 / (1 + 2 * weight),
        "dealer_0": 0.8 * weight / (1 + 2 * weight),
        "dealer_1": 0.8 * weight / (1 + 2 * weight),
    }
    # Predeclared conservative 7-sigma binomial margins; not an exact equality test.
    for key, p in expected.items():
        assert abs(counts[key] / 20000 - p) <= 7 * math.sqrt(p * (1 - p) / 20000)
    for move, p in ((-1, 0.25), (0, 0.5), (1, 0.25)):
        assert abs(price_counts[move] / 20000 - p) <= 7 * math.sqrt(p * (1 - p) / 20000)


def test_real_b_stubs_isolated_and_c_consumes_both_seats():
    captured = []

    class Mutator(RandomLegalAgent):
        def update(self, observation, action_id, result):
            super().update(observation, action_id, result)
            captured.append(copy.deepcopy(result))
            result["feedback"]["outcome"] = "mutated"
            observation["q_self_inventory"] = 999

    config = CONFIGS["configs/base.json"]
    agents = {d: Mutator(allow_unapproved_fixture=True) for d in DEALERS}
    rows, metadata = DEMO.rollout(config, allow_unapproved_fixture=True, agents=agents)
    assert metadata["steps"] == 50
    for packet in captured:
        assert set(packet) == {
            "observations",
            "rewards",
            "terminal",
            "truncated",
            "termination_reason",
            "feedback",
        }
        for word in ("cash", "simulator_truth", "fill_sensitivity", "oracle", "rng"):
            assert word not in json.dumps(packet)
        assert packet["feedback"]["outcome"] != "mutated"
    assert all(row["result"]["feedback"]["outcome"] != "mutated" for row in rows)
    config = CONFIGS["configs/debug.json"]
    for seat in DEALERS:
        env = MarketEnvironment(allow_unapproved_fixture=True)
        before = env.reset(SEEDS, config)
        planner = C.PlannerAgent()
        planner.reset(
            dealer_id=seat,
            public_config=config["public_config"],
            seed_bundle=seed_bundle(12, "c-env", "fixture", seat),
            mode="training",
        )
        for event in config["debug_replay"]:
            actions = dict.fromkeys(DEALERS, 4)
            actions[seat] = planner.act(copy.deepcopy(before[seat]))
            result = env.step_forced(
                actions, {k: v for k, v in event.items() if k != "joint_action"}
            )
            planner.update(
                copy.deepcopy(before[seat]), actions[seat], copy.deepcopy(result)
            )
            before = result["observations"]
        assert planner.n_steps == 3 and planner.n_arr == 2
        assert result["terminal"]


@pytest.mark.parametrize("path", CONFIGS)
def test_actual_approved_environment_episode_without_fixture_override(path):
    config = CONFIGS[path]
    rows, meta = DEMO.rollout(config)
    assert meta["allow_unapproved_fixture"] is False
    assert meta["steps"] == config["public_config"]["horizon"]
    assert rows[-1]["result"]["terminal"] is True
    assert meta["final_state"]["inventories"] == dict.fromkeys(DEALERS, 0)
    if path == "configs/debug.json":
        assert meta["discounted_return"] == pytest.approx(
            FIXTURES["debug_replay_expectation"]["discounted_return"], abs=1e-10, rel=0
        )
        assert meta["rng"]["draw_counts"] == dict.fromkeys(ENVIRONMENT, 0)
    else:
        assert meta["rng"]["draw_counts"] == dict.fromkeys(ENVIRONMENT, 50)
    env = MarketEnvironment()
    env.reset(SEEDS, config)
    # Accepted recorded debug replay is runnable; arbitrary forced events still
    # require a separate explicit diagnostic opt-in.
    with pytest.raises(ValueError, match="Fixture opt-in"):
        env.step_forced(
            dict(zip(DEALERS, (0, 8))),
            {
                k: v
                for k, v in CONFIGS["configs/debug.json"]["debug_replay"][0].items()
                if k != "joint_action"
            },
        )

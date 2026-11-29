import copy
import importlib.util
import itertools
import json
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECK = load_module("a3_checker", "scripts/check_accounting_fixtures.py")
PLANNER = load_module("c_reference", "docs/design/planner_reference.py")
FIXTURES = json.loads((ROOT / "fixtures/accounting_cases.json").read_text())
CONFIGS = {
    p: json.loads((ROOT / p).read_text())
    for p in ("configs/debug.json", "configs/base.json")
}
CASES = {c["id"]: c for c in FIXTURES["cases"]}


@pytest.mark.parametrize("case", FIXTURES["cases"], ids=lambda c: c["id"])
def test_literal_hand_calculations_and_c_reward(case):
    config = CONFIGS[case["config"]]
    actual = CHECK.calculate(
        config, case["before"], case["joint_action"], case["event"]
    )
    CHECK.check_expected(actual, case["expected"], FIXTURES["absolute_tolerance"])
    for dealer in CHECK.DEALERS:
        expected = case["expected"][dealer]
        c_reward = PLANNER.realized_reward(
            case["before"]["inventories"][dealer],
            case["joint_action"][dealer],
            expected["inventory_after_execution"],
            case["before"]["time_remaining"],
            config["public_config"],
            case["event"]["price_increment"],
        )
        assert c_reward == pytest.approx(expected["reward"], rel=0, abs=1e-10)
        assert (
            actual["audit"][dealer]["wealth_after_step"]
            - actual["audit"][dealer]["wealth_before"]
            == actual["audit"][dealer]["reward"]
            + actual["audit"][dealer]["inventory_penalty"]
        )


def test_debug_replay_discount_and_terminal_once():
    config = CONFIGS["configs/debug.json"]
    replay = CHECK.replay_debug(config)
    CHECK.check_replay(replay, FIXTURES["debug_replay_expectation"], 1e-10)
    assert replay == CHECK.replay_debug(config)
    assert [s["terminal"] for s in replay["trace"]] == [False, False, True]
    assert [
        s["audit"]["dealer_0"]["liquidation_adjustment"] for s in replay["trace"]
    ] == [0, 0, Decimal("-0.2")]
    rival = replay["trace"][1]["audit"]["dealer_1"]
    assert rival["cash_after_execution"] == Decimal("102.95")
    assert rival["inventory_after_execution"] == -1
    assert rival["reward"] == Decimal("2.85")
    assert [
        s["audit"]["dealer_1"]["liquidation_adjustment"] for s in replay["trace"]
    ] == [0, 0, Decimal("-0.2")]
    with pytest.raises(ValueError, match="Invalid decision time"):
        CHECK.calculate(
            config,
            replay["final_state"],
            config["debug_replay"][-1]["joint_action"],
            config["debug_replay"][-1],
        )


@pytest.mark.parametrize(
    "q,expected",
    [
        (-2, {"bid": True, "ask": False}),
        (-1, {"bid": True, "ask": True}),
        (0, {"bid": True, "ask": True}),
        (1, {"bid": True, "ask": True}),
        (2, {"bid": False, "ask": True}),
    ],
)
def test_every_inventory_mask(q, expected):
    assert CHECK.side_mask(q) == expected
    assert CHECK.side_mask(q, terminal=True) == {"bid": False, "ask": False}


def test_mnl_mass_masks_and_literal_reference():
    config = CONFIGS["configs/base.json"]
    for q0, q1, a0, a1 in itertools.product(
        range(-2, 3), range(-2, 3), range(9), range(9)
    ):
        before = {
            "reference_price": 100,
            "inventories": {"dealer_0": q0, "dealer_1": q1},
        }
        probs = CHECK.choice_probabilities(
            config, before, {"dealer_0": a0, "dealer_1": a1}
        )
        for side, enabled in (("buy", (q0 > -2, q1 > -2)), ("sell", (q0 < 2, q1 < 2))):
            row = probs[side]
            assert sum(row.values()) == pytest.approx(1, rel=0, abs=1e-12)
            assert row["no_trade"] > 0
            for dealer, allowed in zip(CHECK.DEALERS, enabled):
                assert (row[dealer] > 0) is allowed
            if not any(enabled):
                assert row["no_trade"] == 1
        p, buy = 0.8, 0.5
        assert (1 - p) + p * buy * sum(probs["buy"].values()) + p * (1 - buy) * sum(
            probs["sell"].values()
        ) == pytest.approx(1, rel=0, abs=1e-12)
    probs = CHECK.choice_probabilities(
        config,
        {"reference_price": 100, "inventories": {"dealer_0": 0, "dealer_1": 0}},
        {"dealer_0": 0, "dealer_1": 0},
    )
    assert probs["buy"]["dealer_0"] == pytest.approx(
        0.21194155761708544, rel=0, abs=1e-12
    )
    assert probs["buy"]["no_trade"] == pytest.approx(
        0.5761168847658291, rel=0, abs=1e-12
    )


@pytest.mark.parametrize(
    "q,groups",
    [(2, ((0, 3, 6), (1, 4, 7), (2, 5, 8))), (-2, ((0, 1, 2), (3, 4, 5), (6, 7, 8)))],
)
def test_boundary_aliases_preserve_choice_probabilities(q, groups):
    config = CONFIGS["configs/base.json"]
    for dealer in CHECK.DEALERS:
        before = {
            "reference_price": 100,
            "inventories": dict.fromkeys(CHECK.DEALERS, 0),
        }
        before["inventories"][dealer] = q
        for group in groups:
            rows = []
            for action in group:
                actions = dict.fromkeys(CHECK.DEALERS, 4)
                actions[dealer] = action
                rows.append(CHECK.choice_probabilities(config, before, actions))
            assert rows[0] == rows[1] == rows[2]


@pytest.mark.parametrize("q,side", [(2, "sell"), (-2, "buy")])
def test_disabled_side_cannot_be_forced_to_execute(q, side):
    case = copy.deepcopy(CASES["dealer_buys_at_bid"])
    case["before"]["inventories"]["dealer_0"] = q
    case["event"]["order_side"] = side
    unchanged = copy.deepcopy(case)
    with pytest.raises(ValueError, match="masked"):
        CHECK.calculate(
            CONFIGS[case["config"]], case["before"], case["joint_action"], case["event"]
        )
    assert case == unchanged


@pytest.mark.parametrize("action", [-1, 9, True, 0.5])
def test_invalid_joint_action_rejected_without_mutation(action):
    case = copy.deepcopy(CASES["dealer_buys_at_bid"])
    case["joint_action"]["dealer_1"] = action
    unchanged = copy.deepcopy(case)
    with pytest.raises(ValueError, match="Illegal action"):
        CHECK.calculate(
            CONFIGS[case["config"]], case["before"], case["joint_action"], case["event"]
        )
    assert case == unchanged


def test_no_arrival_and_double_winner_are_not_choice_outcomes():
    case = copy.deepcopy(CASES["no_arrival_flat"])
    case["event"]["outcome"] = "no_trade"
    with pytest.raises(ValueError, match="No arrival"):
        CHECK.calculate(
            CONFIGS[case["config"]], case["before"], case["joint_action"], case["event"]
        )
    case["event"].update(
        opportunity_occurred=True, order_side="sell", outcome=list(CHECK.DEALERS)
    )
    with pytest.raises(ValueError, match="single-winner"):
        CHECK.calculate(
            CONFIGS[case["config"]], case["before"], case["joint_action"], case["event"]
        )


def test_reference_price_shift_preserves_rewards_and_choices():
    for case in FIXTURES["cases"]:
        config = CONFIGS[case["config"]]
        shifted = copy.deepcopy(case["before"])
        shifted["reference_price"] += 100
        a = CHECK.calculate(config, case["before"], case["joint_action"], case["event"])
        b = CHECK.calculate(config, shifted, case["joint_action"], case["event"])
        for dealer in CHECK.DEALERS:
            assert a["audit"][dealer]["reward"] == b["audit"][dealer]["reward"]
        assert CHECK.choice_probabilities(
            config, shifted, case["joint_action"]
        ) == CHECK.choice_probabilities(config, case["before"], case["joint_action"])


def test_shared_economics_and_production_approval_stays_blocked():
    debug, base = (CONFIGS[p] for p in ("configs/debug.json", "configs/base.json"))
    a2 = json.loads((ROOT / "docs/examples/step_example.json").read_text())[
        "public_config"
    ]
    assert debug["public_config"] == a2
    assert {k: v for k, v in base["public_config"].items() if k != "horizon"} == {
        k: v for k, v in a2.items() if k != "horizon"
    }
    for config in CONFIGS.values():
        CHECK.validate_config(config)
        assert config["approved_for_integration"] is False
        assert (
            config["parameter_review"]["B"]
            == config["parameter_review"]["C"]
            == "pending_explicit_parameter_acceptance"
        )
        with pytest.raises(ValueError, match="not approved_for_integration"):
            PLANNER.PlannerAgent().reset(
                dealer_id="dealer_0",
                public_config=config["public_config"],
                seed_bundle={"greedy_tie_break": 7},
                mode="training",
            )
        permitted = PLANNER.PlannerAgent(allow_unapproved_fixture=True)
        permitted.reset(
            dealer_id="dealer_0",
            public_config=config["public_config"],
            seed_bundle={"greedy_tie_break": 7},
            mode="training",
        )
        action = permitted.act(
            {
                "dealer_id": "dealer_0",
                "q_self_inventory": 0,
                "q_opponent_inventory": 0,
                "time_remaining": config["public_config"]["horizon"],
                "reference_price": 100,
                "side_mask": {"bid": True, "ask": True},
                "legal_action_ids": list(range(9)),
            }
        )
        assert type(action) is int and action in range(9)


def test_fingerprint_tracks_parameters_not_review_metadata():
    config = copy.deepcopy(CONFIGS["configs/base.json"])
    original = CHECK.parameter_fingerprint(config)
    config["parameter_review"]["B"] = "review_comment_added"
    assert CHECK.parameter_fingerprint(config) == original
    config["public_config"]["horizon"] += 1
    assert CHECK.parameter_fingerprint(config) != original


def test_proposal_identity_detects_changed_literal_expectation():
    original = CHECK.proposal_identity(CONFIGS, FIXTURES)
    changed = copy.deepcopy(FIXTURES)
    changed["cases"][0]["expected"]["dealer_0"]["reward"] += 0.01
    updated = CHECK.proposal_identity(CONFIGS, changed)
    assert updated["parameter_fingerprints"] == original["parameter_fingerprints"]
    assert updated["fixture_fingerprint"] != original["fixture_fingerprint"]
    assert updated["proposal_fingerprint"] != original["proposal_fingerprint"]

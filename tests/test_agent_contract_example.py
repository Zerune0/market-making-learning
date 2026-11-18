import copy
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKET = json.loads((ROOT / "docs/examples/step_example.json").read_text())
DEALERS = ("dealer_0", "dealer_1")
OBSERVATION_FIELDS = {
    "dealer_id",
    "q_self_inventory",
    "q_opponent_inventory",
    "time_remaining",
    "reference_price",
    "side_mask",
    "legal_action_ids",
}


def state_key(observation):
    return [
        observation[field]
        for field in ("q_self_inventory", "q_opponent_inventory", "time_remaining")
    ]


def model_view(feedback):
    if not feedback["opportunity_occurred"]:
        assert feedback["order_side"] is None
        assert feedback["outcome"] is None
        active = []
    else:
        assert feedback["order_side"] in ("buy", "sell")
        side = "ask" if feedback["order_side"] == "buy" else "bid"
        active = [
            dealer for dealer in DEALERS if feedback["action_masks"][dealer][side]
        ]
        assert feedback["outcome"] in [*active, "no_trade"]
    return {
        "active_dealers": active,
        "outcome": feedback["outcome"],
        "include_in_conditional_fill_likelihood": bool(active),
    }


def validate_example(example):
    config = PACKET["public_config"]
    before, after = example["before"], example["after"]
    audit, feedback = example["audit_only"], after["feedback"]
    assert set(after) == {
        "observations",
        "rewards",
        "terminal",
        "truncated",
        "termination_reason",
        "feedback",
    }
    assert set(feedback) == {
        "step_t",
        "shared_state",
        "joint_action",
        "action_masks",
        "realized_quotes",
        "opportunity_occurred",
        "order_side",
        "outcome",
        "execution_price",
        "quantity",
    }
    assert set(feedback["shared_state"]) == {
        "inventories",
        "time_remaining",
        "reference_price",
    }
    assert set(example["joint_action"]) == set(DEALERS)
    assert set(after["rewards"]) == set(DEALERS)
    assert type(after["terminal"]) is bool
    assert after["truncated"] is False
    assert after["terminal"] == (before["dealer_0"]["time_remaining"] == 1)
    assert after["termination_reason"] == ("horizon" if after["terminal"] else None)
    assert feedback["joint_action"] == example["joint_action"]
    assert (
        feedback["step_t"] == config["horizon"] - before["dealer_0"]["time_remaining"]
    )
    assert type(feedback["opportunity_occurred"]) is bool
    assert model_view(feedback) == example["expected_c_view"]
    traded = feedback["outcome"] in DEALERS
    assert feedback["quantity"] == int(traded)
    if not traded:
        assert feedback["execution_price"] is None
    for observations in (before, after["observations"]):
        assert set(observations) == set(DEALERS)
        for dealer in DEALERS:
            other = DEALERS[1] if dealer == DEALERS[0] else DEALERS[0]
            observation = observations[dealer]
            assert set(observation) == OBSERVATION_FIELDS
            assert observation["dealer_id"] == dealer
            for field in ("q_self_inventory", "q_opponent_inventory"):
                assert type(observation[field]) is int and -2 <= observation[field] <= 2
            assert (
                type(observation["time_remaining"]) is int
                and observation["time_remaining"] >= 0
            )
            assert (
                observation["q_opponent_inventory"]
                == observations[other]["q_self_inventory"]
            )
            assert (
                observation["reference_price"] == observations[other]["reference_price"]
            )
            assert (
                observation["time_remaining"] == observations[other]["time_remaining"]
            )
            enabled = observation["time_remaining"] > 0
            assert observation["side_mask"] == {
                "bid": enabled and observation["q_self_inventory"] < 2,
                "ask": enabled and observation["q_self_inventory"] > -2,
            }
            assert observation["legal_action_ids"] == (
                list(range(9)) if enabled else []
            )
    for dealer in DEALERS:
        old, new = before[dealer], after["observations"][dealer]
        assert (
            feedback["shared_state"]["inventories"][dealer] == old["q_self_inventory"]
        )
        assert feedback["shared_state"]["reference_price"] == old["reference_price"]
        assert feedback["shared_state"]["time_remaining"] == old["time_remaining"]
        assert feedback["action_masks"][dealer] == old["side_mask"]
        assert new["time_remaining"] == old["time_remaining"] - 1
        assert new["reference_price"] == old["reference_price"] + audit["price_move"]
        action = example["joint_action"][dealer]
        assert type(action) is int and action in old["legal_action_ids"]
        bid_offset, ask_offset = (
            config["offsets"][action // 3],
            config["offsets"][action % 3],
        )
        assert feedback["realized_quotes"][dealer] == {
            "bid_offset": bid_offset,
            "ask_offset": ask_offset,
            "bid_price": old["reference_price"] - bid_offset
            if old["side_mask"]["bid"]
            else None,
            "ask_price": old["reference_price"] + ask_offset
            if old["side_mask"]["ask"]
            else None,
        }
        cash, inventory = audit["cash_before"][dealer], old["q_self_inventory"]
        wealth_before = cash + inventory * old["reference_price"]
        fee = 0
        if feedback["outcome"] == dealer:
            side = "ask" if feedback["order_side"] == "buy" else "bid"
            assert old["side_mask"][side]
            price = feedback["realized_quotes"][dealer][side + "_price"]
            assert feedback["execution_price"] == price
            change = -1 if feedback["order_side"] == "buy" else 1
            inventory += change
            fee = config["fee"]
            cash -= change * price + fee
        wealth_pre = cash + inventory * new["reference_price"]
        penalty = config["inventory_penalty"] * inventory**2
        liquidation = (
            -config["liquidation_cost"] * abs(inventory) if after["terminal"] else 0
        )
        expected = {
            "cash_after_execution": cash,
            "inventory_after_execution": inventory,
            "wealth_before": wealth_before,
            "wealth_pre_liquidation": wealth_pre,
            "fees": fee,
            "penalties": penalty,
            "liquidation_adjustments": liquidation,
            "cash_after_liquidation": wealth_pre + liquidation
            if after["terminal"]
            else cash,
            "wealth_after_liquidation": wealth_pre + liquidation,
        }
        for field, value in expected.items():
            assert audit[field][dealer] == pytest.approx(value, rel=0, abs=1e-10)
        assert new["q_self_inventory"] == (0 if after["terminal"] else inventory)
        reward = wealth_pre - wealth_before - penalty + liquidation
        assert after["rewards"][dealer] == pytest.approx(reward, rel=0, abs=1e-10)
        assert example["expected_b_views"][dealer] == {
            "state_key": state_key(old),
            "next_state_key": state_key(new),
            "reward": after["rewards"][dealer],
            "terminal": after["terminal"],
        }


@pytest.mark.parametrize(
    "example", PACKET["examples"], ids=lambda example: example["name"]
)
def test_hand_calculated_contract_packets(example):
    validate_example(example)


def test_review_status_and_hidden_truth_separation():
    assert PACKET["contract_version"] == "1.0.0-draft.1"
    assert PACKET["approved_for_integration"] is False
    assert PACKET["public_config"]["approved_for_integration"] is False
    assert PACKET["review_status"]["B"] == "pending"
    assert PACKET["review_status"]["C"] == "design_confirmed_implementation_pending"
    for example in PACKET["examples"]:
        for private_name in example["audit_only"]["simulator_truth"]:
            assert private_name not in json.dumps(
                [PACKET["public_config"], example["before"], example["after"]]
            )
        changed = copy.deepcopy(example)
        changed["after"]["feedback"]["simulator_truth"] = example["audit_only"][
            "simulator_truth"
        ]
        with pytest.raises(AssertionError):
            validate_example(changed)


def test_reward_swap_is_detected_but_dictionary_order_is_irrelevant():
    example = copy.deepcopy(PACKET["examples"][0])
    example["after"]["rewards"] = dict(
        reversed(list(example["after"]["rewards"].items()))
    )
    validate_example(example)
    rewards = example["after"]["rewards"]
    rewards["dealer_0"], rewards["dealer_1"] = rewards["dealer_1"], rewards["dealer_0"]
    with pytest.raises(AssertionError):
        validate_example(example)


def test_post_trade_mask_cannot_replace_pre_trade_mask():
    example = copy.deepcopy(PACKET["examples"][0])
    example["after"]["feedback"]["action_masks"]["dealer_1"] = example["after"][
        "observations"
    ]["dealer_1"]["side_mask"]
    with pytest.raises(AssertionError):
        validate_example(example)


def test_c_distinguishes_outside_rejection_from_no_arrival():
    feedback = copy.deepcopy(PACKET["examples"][0]["after"]["feedback"])
    feedback["outcome"] = "no_trade"
    assert model_view(feedback)["include_in_conditional_fill_likelihood"] is True
    feedback["order_side"] = "buy"
    for dealer in DEALERS:
        feedback["action_masks"][dealer]["ask"] = False
    assert model_view(feedback) == {
        "active_dealers": [],
        "outcome": "no_trade",
        "include_in_conditional_fill_likelihood": False,
    }
    feedback["opportunity_occurred"] = False
    feedback["order_side"] = None
    with pytest.raises(AssertionError):
        model_view(feedback)
    feedback["outcome"] = None
    assert model_view(feedback)["include_in_conditional_fill_likelihood"] is False

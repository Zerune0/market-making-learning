"""Check literal P1-A3 accounting fixtures; this is not a market simulator."""

import argparse
import copy
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEALERS = ("dealer_0", "dealer_1")
ZERO = Decimal(0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(type(value) in (int, float, Decimal), "Expected a finite number")
    result = Decimal(str(value))
    require(result.is_finite(), "Expected a finite number")
    return result


def inventory(value):
    require(type(value) is int and -2 <= value <= 2, "Inventory outside [-2,2]")
    return value


def side_mask(q, terminal=False):
    inventory(q)
    return {"bid": not terminal and q < 2, "ask": not terminal and q > -2}


def validate_config(config):
    public, private = config["public_config"], config["simulator_private"]
    require(config["schema_version"] == 1, "Unknown configuration schema")
    require(config["rules_version"] == "p1-a3-accounting-v1", "Unknown rules")
    require(public["contract_version"] == "1.0.0-draft.1", "Unknown API")
    require(public["inventory_bounds"] == [-2, 2], "Unsupported inventory grid")
    require(
        public["mask_policy_version"] == "side-disable-nine-ids-draft.1",
        "Unsupported mask policy",
    )
    require(
        public["liquidation_rule"] == "negative_cost_times_absolute_inventory",
        "Unsupported liquidation rule",
    )
    require(
        type(public["horizon"]) is int and public["horizon"] > 0,
        "Horizon must be a positive integer",
    )
    offsets = [number(x) for x in public["offsets"]]
    require(
        len(offsets) == 3 and ZERO < offsets[0] < offsets[1] < offsets[2],
        "Expected three increasing positive offsets",
    )
    require(ZERO <= number(public["gamma"]) <= 1, "Invalid discount")
    for field in ("fee", "inventory_penalty", "liquidation_cost"):
        require(number(public[field]) >= ZERO, f"Negative {field}")
    for field in ("arrival_probability", "customer_buy_probability"):
        require(ZERO <= number(private[field]) <= 1, f"Invalid {field}")
    number(private["fill_intercept"])
    require(number(private["fill_sensitivity"]) > ZERO, "Invalid sensitivity")
    require(private["outside_weight"] == 1, "Outside utility must be normalized")
    require(private["choice_model"] == "masked_mnl_with_outside_option", "Bad MNL")
    require(
        private["price_move_timing"] == "after_execution_before_reward",
        "Wrong price-move timing",
    )
    require(
        private["price_move_independent_of_order_event"] is True,
        "Price/flow dependence is outside this candidate",
    )
    moves = [number(x) for x in private["price_increments"]]
    probs = [number(x) for x in private["price_increment_probabilities"]]
    require(
        len(moves) == len(probs) > 0 and len(set(moves)) == len(moves),
        "Malformed price distribution",
    )
    require(
        all(p >= 0 for p in probs) and sum(probs) == 1,
        "Price probabilities must sum to one",
    )
    require(
        sum(x * p for x, p in zip(moves, probs)) == 0,
        "Candidate price increments must have zero mean",
    )
    require(
        type(config["approved_for_integration"]) is bool
        and config["approved_for_integration"] is public["approved_for_integration"],
        "Approval flags must agree",
    )
    require(
        config["execution_mode"]
        in ("deterministic_fixture_replay", "stochastic_candidate"),
        "Bad mode",
    )
    if config["execution_mode"] == "deterministic_fixture_replay":
        require(
            len(config["debug_replay"]) == public["horizon"],
            "Replay length must equal horizon",
        )
    initial = config["initial_state"]
    number(initial["reference_price"])
    for field in ("cash", "inventories"):
        require(set(initial[field]) == set(DEALERS), "Missing initial dealer")
    for dealer in DEALERS:
        number(initial["cash"][dealer])
        inventory(initial["inventories"][dealer])


def canonical_fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def parameter_fingerprint(config):
    public = {
        k: v
        for k, v in config["public_config"].items()
        if k != "approved_for_integration"
    }
    payload = {
        k: config[k]
        for k in (
            "schema_version",
            "rules_version",
            "execution_mode",
            "initial_state",
            "simulator_private",
        )
    }
    payload["public_config"] = public
    if "debug_replay" in config:
        payload["debug_replay"] = config["debug_replay"]
    return canonical_fingerprint(payload)


def proposal_identity(configs, fixtures):
    """Bind numerical settings AND literal expectations; ignore JSON formatting."""
    identity = {
        "parameter_fingerprints": {
            path: parameter_fingerprint(config) for path, config in configs.items()
        },
        "fixture_fingerprint": canonical_fingerprint(fixtures),
    }
    return {**identity, "proposal_fingerprint": canonical_fingerprint(identity)}


def quotes(config, before, actions):
    require(set(actions) == set(DEALERS), "Joint action must name both dealers")
    require(set(before["inventories"]) == set(DEALERS), "Missing inventory owner")
    price = number(before["reference_price"])
    offsets = list(map(number, config["public_config"]["offsets"]))
    result = {}
    for dealer in DEALERS:
        action = actions[dealer]
        require(type(action) is int and 0 <= action <= 8, "Illegal action ID")
        mask = side_mask(before["inventories"][dealer])
        bid, ask = offsets[action // 3], offsets[action % 3]
        result[dealer] = {
            "bid_offset": bid,
            "ask_offset": ask,
            "bid_price": price - bid if mask["bid"] else None,
            "ask_price": price + ask if mask["ask"] else None,
        }
    return result


def choice_probabilities(config, before, actions):
    """Conditional on an arrival and its customer side, including outside."""
    chosen = quotes(config, before, actions)
    private = config["simulator_private"]
    result = {}
    for customer_side, quote_side in (("buy", "ask"), ("sell", "bid")):
        weights = {"no_trade": 1.0}
        for dealer in DEALERS:
            available = chosen[dealer][quote_side + "_price"] is not None
            utility = (
                number(private["fill_intercept"])
                - number(private["fill_sensitivity"])
                * chosen[dealer][quote_side + "_offset"]
            )
            weights[dealer] = math.exp(float(utility)) if available else 0.0
        total = sum(weights.values())
        result[customer_side] = {k: v / total for k, v in weights.items()}
    return result


def calculate(config, before, actions, event):
    """Independent decimal ledger from one forced, supported outcome."""
    validate_config(config)
    public, private = config["public_config"], config["simulator_private"]
    h = before["time_remaining"]
    require(type(h) is int and 1 <= h <= public["horizon"], "Invalid decision time")
    require(set(before["cash"]) == set(DEALERS), "Missing cash owner")
    chosen = quotes(config, before, actions)
    price = number(before["reference_price"])
    move = number(event["price_increment"])
    support = {
        number(x)
        for x, p in zip(
            private["price_increments"], private["price_increment_probabilities"]
        )
        if p > 0
    }
    require(move in support, "Forced price move is outside configuration support")
    next_price = price + move
    arrival, side, outcome = (
        event[k] for k in ("opportunity_occurred", "order_side", "outcome")
    )
    require(type(arrival) is bool, "Arrival flag must be boolean")
    if not arrival:
        require(side is None and outcome is None, "No arrival has no choice outcome")
        require(private["arrival_probability"] < 1, "No arrival has zero probability")
    else:
        require(
            side in ("buy", "sell") and outcome in (*DEALERS, "no_trade"),
            "Invalid side or single-winner outcome",
        )
        side_p = private["customer_buy_probability"]
        require(
            private["arrival_probability"] > 0
            and (side_p > 0 if side == "buy" else side_p < 1),
            "Forced arrival/side has zero probability",
        )
        require(
            choice_probabilities(config, before, actions)[side][outcome] > 0,
            "Forced winner is masked or has zero probability",
        )
    terminal = h == 1
    audit = {}
    for dealer in DEALERS:
        cash, q = number(before["cash"][dealer]), before["inventories"][dealer]
        wealth_before = cash + q * price
        fee = ZERO
        if outcome == dealer:
            change = -1 if side == "buy" else 1
            execution_price = chosen[dealer][
                "ask_price" if side == "buy" else "bid_price"
            ]
            fee = number(public["fee"])
            cash -= change * execution_price + fee
            q += change
        inventory(q)
        wealth_pre = cash + q * next_price
        penalty = number(public["inventory_penalty"]) * q**2
        adjustment = -number(public["liquidation_cost"]) * abs(q) if terminal else ZERO
        flow = q * next_price + adjustment if terminal else ZERO
        final_cash, final_q = cash + flow, 0 if terminal else q
        audit[dealer] = {
            "wealth_before": wealth_before,
            "cash_after_execution": cash,
            "inventory_after_execution": q,
            "wealth_pre_liquidation": wealth_pre,
            "fee": fee,
            "inventory_penalty": penalty,
            "liquidation_adjustment": adjustment,
            "liquidation_cash_flow": flow,
            "cash_after_step": final_cash,
            "inventory_after_step": final_q,
            "wealth_after_step": final_cash + final_q * next_price,
            "reward": wealth_pre - wealth_before - penalty + adjustment,
        }
    return {
        "terminal": terminal,
        "next_reference_price": next_price,
        "next_time_remaining": h - 1,
        "audit": audit,
    }


def check_expected(actual, expected, tolerance):
    require(actual["terminal"] is expected["terminal"], "Terminal flag mismatch")
    for dealer in DEALERS:
        require(
            set(actual["audit"][dealer]) == set(expected[dealer]),
            "Expected ledger fields differ",
        )
        for field, value in expected[dealer].items():
            found = actual["audit"][dealer][field]
            if field.startswith("inventory_after"):
                require(type(value) is int and found == value, f"{dealer}.{field}")
            else:
                require(
                    abs(number(found) - number(value)) <= number(tolerance),
                    f"{dealer}.{field}: expected {value}, got {found}",
                )


def replay_debug(config):
    require(
        config["execution_mode"] == "deterministic_fixture_replay",
        "This checker replays only the explicit debug sequence",
    )
    before = copy.deepcopy(config["initial_state"])
    before["time_remaining"] = config["public_config"]["horizon"]
    discounted = dict.fromkeys(DEALERS, ZERO)
    trace = []
    for t, row in enumerate(config["debug_replay"]):
        actual = calculate(config, before, row["joint_action"], row)
        trace.append(actual)
        for dealer in DEALERS:
            discounted[dealer] += (
                number(config["public_config"]["gamma"]) ** t
                * actual["audit"][dealer]["reward"]
            )
        before = {
            "reference_price": actual["next_reference_price"],
            "time_remaining": actual["next_time_remaining"],
            "cash": {d: actual["audit"][d]["cash_after_step"] for d in DEALERS},
            "inventories": {
                d: actual["audit"][d]["inventory_after_step"] for d in DEALERS
            },
        }
    return {"trace": trace, "discounted_return": discounted, "final_state": before}


def check_replay(actual, expected, tolerance):
    rewards = [
        {d: step["audit"][d]["reward"] for d in DEALERS} for step in actual["trace"]
    ]
    require(len(rewards) == len(expected["rewards"]), "Wrong replay length")
    for found, wanted in zip(rewards, expected["rewards"]):
        for dealer in DEALERS:
            require(
                abs(found[dealer] - number(wanted[dealer])) <= number(tolerance),
                "Replay reward mismatch",
            )
    for field, values in (
        ("discounted_return", actual["discounted_return"]),
        ("final_cash", actual["final_state"]["cash"]),
        ("final_inventories", actual["final_state"]["inventories"]),
    ):
        for dealer in DEALERS:
            require(
                abs(number(values[dealer]) - number(expected[field][dealer]))
                <= number(tolerance),
                f"Replay {field} mismatch",
            )
    require(actual["final_state"]["time_remaining"] == 0, "Replay did not terminate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fixtures = json.loads((ROOT / "fixtures/accounting_cases.json").read_text())
    configs = {
        p: json.loads((ROOT / p).read_text())
        for p in ("configs/debug.json", "configs/base.json")
    }
    report = {
        "scope": "Forced accounting fixtures only; no simulator or training run",
        **proposal_identity(configs, fixtures),
        "cases": [],
    }
    for case in fixtures["cases"]:
        result = calculate(
            configs[case["config"]], case["before"], case["joint_action"], case["event"]
        )
        check_expected(result, case["expected"], fixtures["absolute_tolerance"])
        report["cases"].append({"id": case["id"], "status": "passed", **result})
    replay = replay_debug(configs["configs/debug.json"])
    check_replay(
        replay, fixtures["debug_replay_expectation"], fixtures["absolute_tolerance"]
    )
    report["debug_replay"] = replay
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(
        f"PASS: {len(report['cases'])} hand-calculated cases and deterministic debug replay"
    )
    for path, fingerprint in report["parameter_fingerprints"].items():
        print(path, fingerprint)
    print("fixtures/accounting_cases.json", report["fixture_fingerprint"])
    print("Combined proposal", report["proposal_fingerprint"])
    print(
        "Accounting fixtures checked; acceptance records and integration evidence are separate."
    )


if __name__ == "__main__":
    main()

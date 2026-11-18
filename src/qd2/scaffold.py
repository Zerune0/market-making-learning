"""A2 packets for three forced events; NOT a market simulator or trained model."""

import copy
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random

from .agents.base import DEALERS, state_key
from .agents.baselines import FixedAgent, RandomLegalAgent

PUBLIC_CONFIG = {
    "contract_version": "1.0.0-draft.1",
    "approved_for_integration": False,
    "offsets": [1, 2, 3],
    "offset_units": "currency_per_asset_unit",
    "inventory_bounds": [-2, 2],
    "horizon": 3,
    "gamma": 0.95,
    "fee": 0.0,
    "inventory_penalty": 0.1,
    "liquidation_rule": "negative_cost_times_absolute_inventory",
    "liquidation_cost": 0.0,
    "mask_policy_version": "side-disable-nine-ids-draft.1",
}


def child_seed(seed, purpose):
    return int.from_bytes(
        hashlib.sha256(f"b2-a2-v2:{seed}:{purpose}".encode()).digest(), "big"
    )


def stream(seed, purpose):
    return Random(child_seed(seed, purpose))


def agent_seeds(seed, dealer):
    return {
        p: child_seed(seed, f"run0/{dealer}/fixture/{p}")
        for p in ("exploration_gate", "exploratory_action", "greedy_tie_break")
    }


def observations(inventories, h):
    return {
        d: dict(
            dealer_id=d,
            q_self_inventory=inventories[d],
            q_opponent_inventory=inventories[DEALERS[1 - i]],
            time_remaining=h,
            reference_price=100.0,
            side_mask=dict(
                bid=h > 0 and inventories[d] < 2, ask=h > 0 and inventories[d] > -2
            ),
            legal_action_ids=list(range(9)) if h else [],
        )
        for i, d in enumerate(DEALERS)
    }


def fixture(market_rng):
    # No draws: schedule fixed; quotes/accounting depend on actual submitted IDs.
    return ("sell", "buy", "buy")


def fixture_step(before, joint_action, cash, step, order_side):
    """Forced dealer_0 execution with actual quote; audit kept outside StepResult."""
    masks = {d: copy.deepcopy(before[d]["side_mask"]) for d in DEALERS}
    quotes = {}
    for d, a in joint_action.items():
        if type(a) is not int or a not in before[d]["legal_action_ids"]:
            raise ValueError("Illegal fixture action")
        b, s = PUBLIC_CONFIG["offsets"][a // 3], PUBLIC_CONFIG["offsets"][a % 3]
        quotes[d] = dict(
            bid_offset=b,
            ask_offset=s,
            bid_price=100 - b if masks[d]["bid"] else None,
            ask_price=100 + s if masks[d]["ask"] else None,
        )
    side = "bid" if order_side == "sell" else "ask"
    price = quotes["dealer_0"][side + "_price"]
    if price is None:
        raise ValueError("Forced event attempted disabled side")
    inv = {d: before[d]["q_self_inventory"] for d in DEALERS}
    next_inv, next_cash = inv.copy(), cash.copy()
    delta = 1 if order_side == "sell" else -1
    next_inv["dealer_0"] += delta
    next_cash["dealer_0"] -= delta * price
    rewards = {
        d: next_cash[d]
        + 100 * next_inv[d]
        - cash[d]
        - 100 * inv[d]
        - 0.1 * next_inv[d] ** 2
        for d in DEALERS
    }
    terminal = step == 2
    result = dict(
        observations=observations(next_inv, 2 - step),
        rewards=rewards,
        terminal=terminal,
        truncated=False,
        termination_reason="horizon" if terminal else None,
        feedback=dict(
            step_t=step,
            shared_state=dict(
                inventories=inv, time_remaining=3 - step, reference_price=100.0
            ),
            joint_action=copy.deepcopy(joint_action),
            action_masks=masks,
            realized_quotes=quotes,
            opportunity_occurred=True,
            order_side=order_side,
            outcome="dealer_0",
            execution_price=price,
            quantity=1,
        ),
    )
    return result, dict(
        cash_before=cash.copy(),
        cash_after=next_cash,
        inventory_after=next_inv,
        fixture=True,
    )


def effective_action(q, action):
    return action % 3 if q == 2 else 3 * (action // 3) if q == -2 else action


def run(config, agents=None):
    if config["agent"] not in ("fixed", "random"):
        raise ValueError("Unknown stub agent")
    cls = FixedAgent if config["agent"] == "fixed" else RandomLegalAgent
    agents = agents or {d: cls(0, allow_unapproved_fixture=True) for d in DEALERS}
    for d in DEALERS:
        agents[d].reset(
            dealer_id=d,
            public_config=copy.deepcopy(PUBLIC_CONFIG),
            seed_bundle=agent_seeds(config["agent_seed"], d),
            mode="training",
        )
    before = observations({"dealer_0": 1, "dealer_1": 0}, 3)
    cash = {"dealer_0": -99.0, "dealer_1": 0.0}
    rows, visits, groups = [], Counter(), Counter()
    selected = config.get("dealer_id", "dealer_0")
    if selected not in DEALERS:
        raise ValueError("Invalid log dealer")
    for step, side in enumerate(fixture(stream(config["market_seed"], "market"))):
        # Both decisions finish before result exists; each call gets a private copy.
        actions = {d: agents[d].act(copy.deepcopy(before[d])) for d in DEALERS}
        result, audit = fixture_step(before, actions, cash, step, side)
        o, action = before[selected], actions[selected]
        key = state_key(o)
        visits[key, action] += 1
        groups[key, effective_action(key[0], action)] += 1
        rows.append(
            dict(
                run_id=config["run_id"],
                episode=0,
                step=step,
                agent_id=selected + "-" + config["agent"],
                state_key=key,
                legal_actions=o["legal_action_ids"],
                action=action,
                exploration=bool(getattr(agents[selected], "last_exploration", False)),
                reward=result["rewards"][selected],
                next_state_key=state_key(result["observations"][selected]),
                done=result["terminal"],
                seed=config["agent_seed"],
                market_seed=config["market_seed"],
                mode="fixture/stub",
                observation=copy.deepcopy(o),
                result=copy.deepcopy(result),
                audit_only=copy.deepcopy(audit),
                visits_after=visits[key, action],
            )
        )
        for d in DEALERS:
            agents[d].update(
                copy.deepcopy(before[d]), actions[d], copy.deepcopy(result)
            )
        before, cash = result["observations"], audit["cash_after"]
    coverage = dict(
        mode="fixture/stub",
        total_actions=sum(visits.values()),
        unique_pairs=len(visits),
        conditional_legal_pairs=27,
        global_coverage=None,
        effective_group_unique_pairs=len(groups),
        effective_group_visits=[
            dict(state_key=k, effective_action=a, count=n)
            for (k, a), n in sorted(groups.items())
        ],
        visits=[
            dict(state_key=k, action=a, count=n) for (k, a), n in sorted(visits.items())
        ],
    )
    return rows, coverage


def save(rows, coverage, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "agent_stub.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (output / "agent_stub.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v) if isinstance(v, (list, tuple, dict)) else v
                    for k, v in row.items()
                }
            )
    (output / "coverage.json").write_text(
        json.dumps(coverage, indent=2) + "\n", encoding="utf-8"
    )

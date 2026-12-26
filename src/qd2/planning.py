"""P2-C1 known-model finite-horizon planner: a validation oracle.

This is a benchmark, not a learner. It reads ``simulator_private`` (the true
execution parameters) and must never be imported by an agent. Learning agents
receive only ``public_config`` and the shared step feedback.

State is ``(q_self, q_opp, h)`` for ``dealer_0`` against a fixed opponent policy,
with ``h`` the decisions remaining. All nine action ids are legal before the
terminal state; at an inventory bound the disabled side has no effect, so its
aliases have identical values (P1-A2 mask policy).

Recursion (P1-C2, P1-A3): ``V_0 = 0`` and, for ``h = 1..H``,
``Q_h(s, a) = E[r_h + gamma * V_{h-1}(s')]``, ``V_h(s) = max_a Q_h(s, a)``. The
reward at ``h = 1`` already contains the single liquidation adjustment
``-c * |q'|``; no separate terminal cost is added and nothing is bootstrapped
after the last decision.

Reward of one branch (P1-A3 wealth-change rule, before taking expectations):
``spread - fee`` if this dealer trades, plus ``q' * price_increment``, minus
``inventory_penalty * q'^2``, plus ``-liquidation_cost * |q'|`` at ``h = 1``.
"""

import json
import math
from pathlib import Path

DEALERS = ("dealer_0", "dealer_1")
ACTION_IDS = tuple(range(9))


def load_config(path):
    """Read a full config envelope (public_config + simulator_private)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def side_mask(q, bounds):
    """P1-A2: no bid at the upper bound, no ask at the lower bound."""
    low, high = bounds
    return {"bid": q < high, "ask": q > low}


def quote_offsets(action_id, offsets):
    """Action id -> (bid offset, ask offset); id = 3 * bid_index + ask_index."""
    if action_id not in ACTION_IDS:
        raise ValueError(f"Illegal action id {action_id!r}")
    return offsets[action_id // 3], offsets[action_id % 3]


class KnownModel:
    """True one-step law built from a config envelope. Benchmark use only."""

    def __init__(self, envelope):
        public, private = envelope["public_config"], envelope["simulator_private"]
        if private["choice_model"] != "masked_mnl_with_outside_option":
            raise ValueError("Only the masked MNL with outside option is supported")
        self.offsets = [float(x) for x in public["offsets"]]
        self.bounds = tuple(public["inventory_bounds"])
        self.horizon = int(public["horizon"])
        self.gamma = float(public["gamma"])
        self.fee = float(public["fee"])
        self.penalty = float(public["inventory_penalty"])
        self.liquidation = float(public["liquidation_cost"])
        self.p_arrival = float(private["arrival_probability"])
        self.p_buy = float(private["customer_buy_probability"])
        self.intercept = float(private["fill_intercept"])
        self.sensitivity = float(private["fill_sensitivity"])
        self.outside = float(private.get("outside_weight", 1))
        self.price_moves = [
            (float(dx), float(p))
            for dx, p in zip(
                private["price_increments"], private["price_increment_probabilities"]
            )
            if p > 0
        ]
        total = sum(p for _, p in self.price_moves)
        if not math.isclose(total, 1.0, abs_tol=1e-12):
            raise ValueError("Price increment probabilities must sum to one")

    def inventories(self):
        low, high = self.bounds
        return range(low, high + 1)

    def choice(self, side, quotes):
        """P(winner | arrival, customer side) over dealer_0, dealer_1, outside.

        ``quotes[d]`` is (bid_offset, ask_offset, bid_on, ask_on).
        """
        pos, on = (1, 3) if side == "buy" else (0, 2)  # buyer hits asks
        weights = {"no_trade": self.outside}
        for d in DEALERS:
            offset, enabled = quotes[d][pos], quotes[d][on]
            weights[d] = (
                math.exp(self.intercept - self.sensitivity * offset) if enabled else 0
            )
        total = sum(weights.values())
        return {k: w / total for k, w in weights.items()}

    def branches(self, q, h, joint_action):
        """Every outcome branch of one decision period, exact and enumerated.

        ``q`` maps dealer -> inventory before the period. Returns a list of dicts
        with probability, event, post-execution inventories and both rewards.
        """
        if not 1 <= h <= self.horizon:
            raise ValueError(f"time_remaining {h} outside 1..{self.horizon}")
        quotes = {}
        for d in DEALERS:
            bid, ask = quote_offsets(joint_action[d], self.offsets)
            mask = side_mask(q[d], self.bounds)
            quotes[d] = (bid, ask, mask["bid"], mask["ask"])
        events = [(1 - self.p_arrival, None, None)]
        for side, p_side in (("buy", self.p_buy), ("sell", 1 - self.p_buy)):
            for winner, p_win in self.choice(side, quotes).items():
                events.append((self.p_arrival * p_side * p_win, side, winner))
        out = []
        for p_event, side, winner in events:
            if p_event == 0:
                continue
            for dx, p_dx in self.price_moves:
                new_q, rewards = {}, {}
                for d in DEALERS:
                    trade = 0.0
                    qd = q[d]
                    if winner == d:
                        bid, ask = quotes[d][0], quotes[d][1]
                        trade = (ask if side == "buy" else bid) - self.fee
                        qd += -1 if side == "buy" else 1
                    r = trade + qd * dx - self.penalty * qd**2
                    if h == 1:
                        r -= self.liquidation * abs(qd)
                    new_q[d], rewards[d] = qd, r
                out.append(
                    {
                        "probability": p_event * p_dx,
                        "order_side": side,
                        "outcome": winner,
                        "price_increment": dx,
                        "inventory_after_execution": new_q,
                        "rewards": rewards,
                    }
                )
        return out


def normalize_opponent(opponent_policy):
    """Return f(q_opp, q_self, h) -> 9 probabilities, from the opponent's view.

    Accepts ``"uniform"``, a single action id (always play it), a length-9
    sequence used in every state, or a callable with that signature.
    """
    if isinstance(opponent_policy, str):
        if opponent_policy != "uniform":
            raise ValueError("Unknown opponent policy")
        return lambda q_opp, q_self, h: [1 / 9] * 9
    if isinstance(opponent_policy, bool):
        raise ValueError("A boolean is not an opponent action id")
    if isinstance(opponent_policy, int):
        fixed = [1.0 if a == opponent_policy else 0.0 for a in ACTION_IDS]
        quote_offsets(opponent_policy, [0, 0, 0])  # validates the id
        return lambda q_opp, q_self, h: fixed
    if callable(opponent_policy):
        return opponent_policy
    try:
        probs = [float(x) for x in opponent_policy]
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected a fixed action, distribution or policy") from exc
    if len(probs) != 9:
        raise ValueError("A fixed opponent distribution needs nine entries")
    return lambda q_opp, q_self, h: probs


def marginal_transitions(model, q_self, q_opp, h, a_self, opponent):
    """Average the known rule over the opponent's action distribution.

    Returns {(q_self', q_opp'): (probability, expected reward to dealer_0)}.
    """
    raw = opponent(q_opp, q_self, h)
    try:
        pi = tuple(map(float, raw))
    except (ValueError, TypeError) as exc:
        raise ValueError("Expected nine opponent probabilities") from exc
    if (
        len(pi) != len(ACTION_IDS)
        or any(not 0 <= p <= 1 for p in pi)
        or not math.isclose(math.fsum(pi), 1.0, rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError(f"Expected nine probabilities summing to one at h={h}")
    acc = {}
    for a_opp, p_opp in enumerate(pi):
        if p_opp == 0:
            continue
        joint = {"dealer_0": a_self, "dealer_1": a_opp}
        for b in model.branches({"dealer_0": q_self, "dealer_1": q_opp}, h, joint):
            nq = b["inventory_after_execution"]
            key = (nq["dealer_0"], nq["dealer_1"])
            p = p_opp * b["probability"]
            prob, reward = acc.get(key, (0.0, 0.0))
            acc[key] = (prob + p, reward + p * b["rewards"]["dealer_0"])
    return acc


def solve(config, opponent_policy="uniform"):
    """Backward induction for dealer_0 against a fixed opponent policy.

    Returns a dict with ``V[h][(q_self, q_opp)]``, ``Q[h][(q_self, q_opp)][a]``,
    ``policy[h][(q_self, q_opp)]`` (smallest optimal id) and ``ties`` (all
    optimal ids). ``h = 0`` holds the zero boundary value.
    """
    model = KnownModel(config)
    opponent = normalize_opponent(opponent_policy)
    states = [(i, j) for i in model.inventories() for j in model.inventories()]
    V = {0: {s: 0.0 for s in states}}
    Q, policy, ties = {}, {}, {}
    for h in range(1, model.horizon + 1):
        V[h], Q[h], policy[h], ties[h] = {}, {}, {}, {}
        for s in states:
            q_row = []
            for a in ACTION_IDS:
                total = 0.0
                for (i2, j2), (p, pr) in marginal_transitions(
                    model, s[0], s[1], h, a, opponent
                ).items():
                    # h = 1: reward includes liquidation; V_0 = 0 (no bootstrap).
                    total += pr + model.gamma * p * V[h - 1][(i2, j2)]
                q_row.append(total)
            best = max(q_row)
            Q[h][s] = q_row
            V[h][s] = best
            ties[h][s] = [a for a, v in enumerate(q_row) if abs(v - best) <= 1e-12]
            policy[h][s] = ties[h][s][0]
    return {"V": V, "Q": Q, "policy": policy, "ties": ties, "model": model}


def oracle_rows(result):
    """Flat rows for results/validation/oracle_values.csv."""
    model = result["model"]
    rows = []
    for h in range(1, model.horizon + 1):
        for (i, j), q_row in sorted(result["Q"][h].items()):
            for a, value in enumerate(q_row):
                bid, ask = quote_offsets(a, model.offsets)
                mask = side_mask(i, model.bounds)
                rows.append(
                    {
                        "time_remaining": h,
                        "q_self": i,
                        "q_opp": j,
                        "action_id": a,
                        "bid_offset": bid if mask["bid"] else "",
                        "ask_offset": ask if mask["ask"] else "",
                        "q_value": round(value, 12),
                        "state_value": round(result["V"][h][(i, j)], 12),
                        "optimal": a in result["ties"][h][(i, j)],
                    }
                )
    return rows

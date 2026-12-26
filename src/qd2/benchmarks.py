"""P2-A2 static no-inventory game; not a dynamic-inventory equilibrium.

Expected payoffs are independently enumerated here, not obtained from the
simulator's allocation or ledger functions. Payoff is spread minus the one
execution fee, in currency per dealer per period (including nonarrivals).
"""

import copy
import math
from dataclasses import asdict, dataclass

from .env import load_config
from .seeds import fingerprint

ACTIONS = tuple(range(9))
DEALERS = ("dealer_0", "dealer_1")
CATEGORIES = ("no_arrival",) + tuple(
    f"{side}_{winner}" for side in ("buy", "sell") for winner in (*DEALERS, "no_trade")
)


@dataclass(frozen=True)
class StaticGame:
    offsets: tuple[float, float, float]
    arrival: float
    customer_buy: float
    intercept: float
    sensitivity: float
    fee: float

    def __post_init__(self):
        numbers = (
            *self.offsets,
            self.arrival,
            self.customer_buy,
            self.intercept,
            self.sensitivity,
            self.fee,
        )
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in numbers):
            raise ValueError("Static parameters must be finite numbers")
        if (
            len(self.offsets) != 3
            or not 0 < self.offsets[0] < self.offsets[1] < self.offsets[2]
            or not 0 <= self.arrival <= 1
            or not 0 <= self.customer_buy <= 1
            or self.sensitivity <= 0
            or self.fee < 0
        ):
            raise ValueError("Invalid static game parameters")

    @classmethod
    def from_config(cls, source):
        config = load_config(source)  # Input validation only; no payoff calculation.
        p, t = config["public_config"], config["simulator_private"]
        return cls(
            tuple(p["offsets"]),
            t["arrival_probability"],
            t["customer_buy_probability"],
            t["fill_intercept"],
            t["fill_sensitivity"],
            p["fee"],
        )

    def specification(self):
        return {
            "benchmark": "static_no_inventory",
            "version": "p2-a2-v1",
            "units": "currency_per_dealer_per_period",
            "outside_weight": 1,
            "inventory_constraints": False,
            "inventory_penalty": 0,
            "inventory_carry": False,
            "liquidation_cost": 0,
            "price_exposure": False,
            "discounting": False,
            **asdict(self),
        }

    @property
    def identity(self):
        return fingerprint(self.specification())


def offsets(game, action):
    if type(action) is not int or action not in ACTIONS:
        raise ValueError("Expected action ID 0..8")
    return game.offsets[action // 3], game.offsets[action % 3]


def outcomes(game, action_0, action_1):
    """Seven disjoint unconditional events; outside rejection != no arrival."""
    quotes = (offsets(game, action_0), offsets(game, action_1))
    rows = [
        {
            "category": "no_arrival",
            "probability": 1 - game.arrival,
            "profits": (0.0, 0.0),
        }
    ]
    for side, coordinate, side_mass in (
        ("buy", 1, game.customer_buy),
        ("sell", 0, 1 - game.customer_buy),
    ):
        distances = [q[coordinate] for q in quotes]
        utilities = [game.intercept - game.sensitivity * d for d in distances] + [0.0]
        if not all(math.isfinite(x) for x in utilities):
            raise ValueError("Nonfinite choice utility")
        # Centering is only numerical stabilization of exp(u_i)/sum_j exp(u_j).
        largest = max(utilities)
        weights = [math.exp(u - largest) for u in utilities]
        total = math.fsum(weights)
        for i, winner in enumerate((*DEALERS, "no_trade")):
            profits = tuple(
                distances[d] - game.fee if i == d else 0.0 for d in range(2)
            )
            rows.append(
                {
                    "category": f"{side}_{winner}",
                    "probability": game.arrival * side_mass * weights[i] / total,
                    "profits": profits,
                }
            )
    return rows


def payoff_table(game):
    rows = []
    for a in ACTIONS:
        for b in ACTIONS:
            events = outcomes(game, a, b)
            profits = [
                math.fsum(e["probability"] * e["profits"][d] for e in events)
                for d in range(2)
            ]
            rows.append(
                {
                    "action_0": a,
                    "action_1": b,
                    "bid_offset_0": offsets(game, a)[0],
                    "ask_offset_0": offsets(game, a)[1],
                    "bid_offset_1": offsets(game, b)[0],
                    "ask_offset_1": offsets(game, b)[1],
                    "profit_0": profits[0],
                    "profit_1": profits[1],
                    "joint_profit": math.fsum(profits),
                    **{e["category"]: e["probability"] for e in events},
                }
            )
    return rows


def classify_payoffs(rows, tolerance=1e-12):
    """All 81 best-response gaps, including ties and a possible empty Nash set."""
    if (
        type(tolerance) not in (int, float)
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("Invalid equilibrium tolerance")
    table = {}
    for row in rows:
        a, b = row["action_0"], row["action_1"]
        if (
            any(type(x) is not int or x not in ACTIONS for x in (a, b))
            or (a, b) in table
        ):
            raise ValueError("Duplicate or invalid joint action")
        if any(not math.isfinite(row[f"profit_{d}"]) for d in range(2)):
            raise ValueError("Nonfinite payoff")
        table[a, b] = row
    if len(table) != 81:
        raise ValueError("Expected all 81 joint actions")
    joint_max = max(r["profit_0"] + r["profit_1"] for r in table.values())
    classified = []
    for (a, b), row in sorted(table.items()):
        best = [
            max(table[k, b]["profit_0"] for k in ACTIONS),
            max(table[a, k]["profit_1"] for k in ACTIONS),
        ]
        gains = [max(0.0, best[d] - row[f"profit_{d}"]) for d in range(2)]
        classified.append(
            {
                "action_0": a,
                "action_1": b,
                "profit_0": row["profit_0"],
                "profit_1": row["profit_1"],
                "joint_profit": row["profit_0"] + row["profit_1"],
                "best_response_ids_0": ";".join(
                    str(k)
                    for k in ACTIONS
                    if best[0] - table[k, b]["profit_0"] <= tolerance
                ),
                "best_response_ids_1": ";".join(
                    str(k)
                    for k in ACTIONS
                    if best[1] - table[a, k]["profit_1"] <= tolerance
                ),
                "max_unilateral_gain_0": gains[0],
                "max_unilateral_gain_1": gains[1],
                "pure_nash": all(g <= tolerance for g in gains),
                "joint_profit_maximum": joint_max - row["profit_0"] - row["profit_1"]
                <= tolerance,
                "absolute_tolerance": tolerance,
            }
        )
    return classified


def simulator_projection(source):
    """Explicitly unapproved one-period diagnostic, never an inventory run config.

    Each trial starts flat, executes at most one unit, and closes at the unchanged
    reference price for zero cost. Thus the existing bounds never bind and the
    simulator's actual reward equals the static trade edge without a correction.
    """
    config = copy.deepcopy(load_config(source))
    source_identity = fingerprint(config)
    config.pop("debug_replay", None)
    config.update(
        config_id=config["config_id"] + "-static-no-inventory",
        execution_mode="stochastic_candidate",
        status="diagnostic_only",
        approved_for_integration=False,
        parameter_review={
            "scope": "P2-A2 static no-inventory diagnostic only",
            "source_config_sha256": source_identity,
        },
    )
    config["public_config"].update(
        horizon=1,
        inventory_penalty=0,
        liquidation_cost=0,
        approved_for_integration=False,
    )
    config["initial_state"]["cash"] = dict.fromkeys(DEALERS, 0)
    config["initial_state"]["inventories"] = dict.fromkeys(DEALERS, 0)
    config["simulator_private"].update(
        price_increments=[0], price_increment_probabilities=[1]
    )
    return load_config(config)

"""Exact, small fixed-opponent diagnostic for P1-A3; not an equilibrium solver.

Uses only the standard library. Enumerates both inventories and all nine quote
IDs, including rival inventory changes. Integrates independent zero-mean price
increments analytically. No estimated fill parameters, simulation, or iteration
over competing best responses is used.
"""

import argparse
import copy
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATES = tuple(itertools.product(range(-2, 3), repeat=2))
OPPONENTS = ("uniform_legal_ids", "fixed_widest", "fixed_middle")
TIE_TOLERANCE = 1e-12


def opponent_actions(name):
    if name == "uniform_legal_ids":
        # All nine IDs remain legal; boundary aliases aggregate to equal thirds.
        return tuple((action, 1 / 9) for action in range(9))
    if name == "fixed_widest":
        return ((8, 1.0),)
    if name == "fixed_middle":
        return ((4, 1.0),)
    raise ValueError(f"Unknown fixed opponent: {name}")


def joint_events(config, state, action, rival_action):
    """Unconditional event rows: (probability, next inventories, own trade edge).

    Inventory is post-execution and pre-liquidation. Zero-probability masked
    trades are removed rather than clipping inventory. The nonwinner still pays
    inventory penalty and may be liquidated in the Bellman reward below.
    """
    public, private = config["public_config"], config["simulator_private"]
    q0, q1 = state
    if state not in STATES or any(
        type(a) is not int or a not in range(9) for a in (action, rival_action)
    ):
        raise ValueError("Invalid inventory state or quote ID")
    arrival, buy = private["arrival_probability"], private["customer_buy_probability"]
    offsets = public["offsets"]
    rows = [(1 - arrival, state, 0.0)]
    # Customer buys -> dealer sells; customer sells -> dealer buys.
    for side_probability, change, quote_index in (
        (buy, -1, lambda a: a % 3),
        (1 - buy, 1, lambda a: a // 3),
    ):
        distances = [offsets[quote_index(a)] for a in (action, rival_action)]
        weights = [
            math.exp(private["fill_intercept"] - private["fill_sensitivity"] * d)
            if -2 <= q + change <= 2
            else 0.0
            for q, d in zip(state, distances)
        ]
        total = private["outside_weight"] + math.fsum(weights)
        mass = arrival * side_probability
        rows.append((mass * private["outside_weight"] / total, state, 0.0))
        for winner, weight in enumerate(weights):
            if weight == 0 or mass == 0:
                continue
            following = (q0 + change, q1) if winner == 0 else (q0, q1 + change)
            edge = distances[0] - public["fee"] if winner == 0 else 0.0
            rows.append((mass * weight / total, following, edge))
    if not math.isclose(math.fsum(r[0] for r in rows), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Transition probabilities do not sum to one")
    return rows


def transition_kernel(config, opponent):
    return {
        (state, action): tuple(
            (rival_probability * probability, following, edge)
            for rival, rival_probability in opponent_actions(opponent)
            for probability, following, edge in joint_events(
                config, state, action, rival
            )
            if probability > 0
        )
        for state in STATES
        for action in range(9)
    }


def action_value(rows, previous, h, public):
    return math.fsum(
        probability
        * (
            edge
            - public["inventory_penalty"] * following[0] ** 2
            - (public["liquidation_cost"] * abs(following[0]) if h == 1 else 0)
            + (public["gamma"] * previous[following] if h > 1 else 0)
        )
        for probability, following, edge in rows
    )


def solve(config, opponent):
    """Backward induction plus exact evaluation of every constant quote policy."""
    public, private = config["public_config"], config["simulator_private"]
    mean = math.fsum(
        x * p
        for x, p in zip(
            private["price_increments"], private["price_increment_probabilities"]
        )
    )
    if (
        abs(mean) > 1e-12
        or private["price_move_independent_of_order_event"] is not True
    ):
        raise ValueError(
            "This diagnostic requires independent zero-mean price increments"
        )
    kernel = transition_kernel(config, opponent)
    values, q_values = [dict.fromkeys(STATES, 0.0)], [{}]
    constant = {a: [dict.fromkeys(STATES, 0.0)] for a in range(9)}
    for h in range(1, public["horizon"] + 1):
        qh = {
            state: [
                action_value(kernel[state, a], values[-1], h, public) for a in range(9)
            ]
            for state in STATES
        }
        values.append({state: max(qh[state]) for state in STATES})
        q_values.append(qh)
        for a in range(9):
            previous = constant[a][-1]
            constant[a].append(
                {
                    state: action_value(kernel[state, a], previous, h, public)
                    for state in STATES
                }
            )
    return {"values": values, "q_values": q_values, "constant": constant}


def best_ids(values):
    best = max(values)
    return [a for a, value in enumerate(values) if best - value <= TIE_TOLERANCE]


def gaps(optimal, baseline):
    gap = optimal - baseline
    return {
        "absolute_gap": gap,
        "gap_fraction_of_oracle": gap / optimal if optimal > 0 else None,
        "uplift_fraction_of_baseline": gap / baseline if baseline > 0 else None,
    }


def summarize(config, opponent, solution):
    horizon = config["public_config"]["horizon"]
    neutral = (0, 0)
    rows = []
    shown_horizons = sorted({h for h in (1, 2, 3, 5, 10, 25, horizon) if h <= horizon})
    for h in shown_horizons:
        optimal = solution["values"][h][neutral]
        constant = [solution["constant"][a][h][neutral] for a in range(9)]
        rows.append(
            {
                "horizon": h,
                "oracle_return": optimal,
                "widest_return": constant[8],
                "widest_headroom": gaps(optimal, constant[8]),
                "best_constant_ids": best_ids(constant),
                "best_constant_return": max(constant),
                "best_constant_headroom": gaps(optimal, max(constant)),
                "optimal_ids_at_rival_inventory_zero": {
                    str(q): best_ids(solution["q_values"][h][q, 0])
                    for q in range(-2, 3)
                },
            }
        )
    # Verify the flat-state statement over every rival inventory and every h.
    flat_ids = sorted(
        {
            a
            for h in range(1, horizon + 1)
            for rival_q in range(-2, 3)
            for a in best_ids(solution["q_values"][h][0, rival_q])
        }
    )
    return {
        "sensitivity": config["simulator_private"]["fill_sensitivity"],
        "opponent": opponent,
        "initial_inventories": [0, 0],
        "evaluated_horizons": list(range(1, horizon + 1)),
        "curve_horizons": shown_horizons,
        "flat_optimal_ids_over_all_h_and_rival_inventories": flat_ids,
        "final_horizon": rows[-1],
        "horizon_curve": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configs = {
        p: json.loads((ROOT / p).read_text())
        for p in ("configs/base.json", "configs/debug.json")
    }
    spec = importlib.util.spec_from_file_location(
        "accounting", ROOT / "scripts/check_accounting_fixtures.py"
    )
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    for config in configs.values():
        checker.validate_config(config)
    fixtures = json.loads((ROOT / "fixtures/accounting_cases.json").read_text())
    report = {
        "diagnostic_version": "p1-a3-oracle-headroom-v1",
        "scope": "Exact finite-horizon response to a fixed Markov opponent; not a dynamic Nash equilibrium or learning result",
        "units": "Expected discounted penalized reward, currency per episode per dealer",
        "uncertainty": "No sampling uncertainty: exhaustive finite-state expectation; floating-point comparison tolerance 1e-10",
        "tie_absolute_tolerance": TIE_TOLERANCE,
        "price_handling": "Independent zero-mean price increments integrated analytically; terminal adjustment once in h=1 reward, V_0=0",
        "opponents": {
            "uniform_legal_ids": "Fixed uniform distribution over all nine IDs; boundary aliases aggregate to equal thirds",
            "fixed_widest": "Always ID 8 (3/3), respecting disabled sides",
            "fixed_middle": "Always ID 4 (2/2), respecting disabled sides",
        },
        "baselines": "Same rival, objective, masks and horizon; widest always ID 8; best constant chosen ex ante from all nine fixed IDs",
        "percentage_denominators": "gap_fraction_of_oracle=(V*-Vwide)/V*; uplift_fraction_of_baseline=(V*-Vwide)/Vwide; null if denominator nonpositive",
        **checker.proposal_identity(configs, fixtures),
        "oracle_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scenarios": [],
    }
    for beta in (0.5, 1.0):
        config = copy.deepcopy(configs["configs/base.json"])
        config["simulator_private"]["fill_sensitivity"] = beta
        for opponent in OPPONENTS:
            result = summarize(config, opponent, solve(config, opponent))
            result["scenario_parameter_fingerprint"] = checker.parameter_fingerprint(
                config
            )
            report["scenarios"].append(result)
            final = result["final_horizon"]
            print(
                f"beta={beta}, rival={opponent}: V*={final['oracle_return']:.9f}, "
                f"Vwide={final['widest_return']:.9f}, "
                f"gap/oracle={final['widest_headroom']['gap_fraction_of_oracle']:.3%}"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

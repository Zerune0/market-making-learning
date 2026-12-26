"""P2-A3: independent inventory ledgers, simulator/C branches and oracle checks."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import check_accounting_fixtures as arithmetic  # noqa: E402
import oracle_headroom as a3_oracle  # noqa: E402

from qd2.env import MarketEnvironment, enumerate_transitions, load_config  # noqa: E402
from qd2.planning import KnownModel  # noqa: E402
from qd2.planning import solve as c_solve  # noqa: E402
from qd2.seeds import ENVIRONMENT, fingerprint  # noqa: E402

DEALERS = ("dealer_0", "dealer_1")
PROB_TOL, LEDGER_TOL = 1e-12, 1e-10
C2_SHA = "29df59f33e743c3e87e413643693ba6319c69a85"
C2_REFERENCE = "fixtures/references/p2_c2_oracle_mc_checks.csv"
STATES = tuple(itertools.product(range(-2, 3), repeat=2))


def scenarios():
    specs = (
        ("neutral", 0, 0, 2, 4, 4),
        ("upper_0", 2, 0, 2, 0, 8),
        ("lower_0", -2, 0, 2, 8, 0),
        ("upper_1", 0, 2, 2, 8, 0),
        ("lower_1", 0, -2, 2, 0, 8),
        ("both_upper", 2, 2, 2, 2, 6),
        ("both_lower", -2, -2, 2, 6, 2),
        ("opposite", 2, -2, 2, 4, 4),
        ("reverse", -2, 2, 2, 4, 4),
        ("holding", 1, -1, 2, 2, 6),
        ("terminal_flat", 0, 0, 1, 4, 4),
        ("terminal_opposite", 2, -2, 1, 0, 8),
        ("terminal_reverse", -2, 2, 1, 8, 0),
        ("terminal_holding", 1, -1, 1, 2, 6),
    )
    return [
        {
            "case_id": name,
            "before": {
                "reference_price": 100,
                "cash": dict(zip(DEALERS, (7, -3))),
                "inventories": dict(zip(DEALERS, (q0, q1))),
                "time_remaining": h,
            },
            "actions": dict(zip(DEALERS, (a, b))),
        }
        for name, q0, q1, h, a, b in specs
    ]


def event_key(event):
    return (event["order_side"], event["outcome"], event["price_increment"])


def expected_branches(config, before, actions):
    """A3's independent Decimal ledger; no simulator or planner reward helper."""
    truth = config["simulator_private"]
    choices = arithmetic.choice_probabilities(config, before, actions)
    arrival, buy = truth["arrival_probability"], truth["customer_buy_probability"]
    events = [(1 - arrival, None, None)]
    for side, share in (("buy", buy), ("sell", 1 - buy)):
        events.extend(
            (arrival * share * p, side, winner) for winner, p in choices[side].items()
        )
    rows = []
    for mass, side, winner in events:
        for dx, price_p in zip(
            truth["price_increments"], truth["price_increment_probabilities"]
        ):
            if mass * price_p <= 0:
                continue
            event = dict(
                opportunity_occurred=side is not None,
                order_side=side,
                outcome=winner,
                price_increment=dx,
            )
            calculated = arithmetic.calculate(config, before, actions, event)
            ledger = {
                d: {
                    k: (int(v) if k.startswith("inventory_after") else float(v))
                    for k, v in calculated["audit"][d].items()
                }
                for d in DEALERS
            }
            rows.append(
                {
                    "probability": mass * price_p,
                    "event": event,
                    "ledger": ledger,
                    "terminal": calculated["terminal"],
                    "next_price": float(calculated["next_reference_price"]),
                    "next_time_remaining": calculated["next_time_remaining"],
                }
            )
    return rows


def checked_difference(actual, expected, tolerance, label):
    difference = abs(float(actual) - float(expected))
    if not math.isfinite(difference) or difference > tolerance:
        raise ValueError(f"{label}: expected {expected}, got {actual}")
    return difference


def export_case(config, name, case):
    before, actions = case["before"], case["actions"]
    expected = expected_branches(config, before, actions)
    observed = enumerate_transitions(config, before, actions)
    c_rows = KnownModel(config).branches(
        before["inventories"], before["time_remaining"], actions
    )
    env_by_event = {event_key(r["event"]): r for r in observed}
    c_by_event = {event_key(r): r for r in c_rows}
    keys = {event_key(r["event"]) for r in expected}
    if (
        keys != set(env_by_event)
        or keys != set(c_by_event)
        or len(keys) != len(expected)
    ):
        raise ValueError(f"{name}/{case['case_id']}: supported event keys disagree")
    for rows in (expected, observed, c_rows):
        checked_difference(
            math.fsum(r["probability"] for r in rows), 1, PROB_TOL, "probability mass"
        )
    env = MarketEnvironment(allow_unapproved_fixture=True)
    result_rows = []
    for ref in expected:
        key = event_key(ref["event"])
        real, planner = env_by_event[key], c_by_event[key]
        errors = [
            checked_difference(
                r["probability"], ref["probability"], PROB_TOL, "branch probability"
            )
            for r in (real, planner)
        ]
        env.reset_fixture(
            seed=dict.fromkeys(ENVIRONMENT, 7), config=config, state=before
        )
        result = env.step_forced(actions, ref["event"])
        audit = env.audit_last_step()
        if (
            result["terminal"] is not ref["terminal"]
            or real["terminal"] is not ref["terminal"]
        ):
            raise ValueError("Terminal flag mismatch")
        if audit["rng"]["draw_counts"] != dict.fromkeys(ENVIRONMENT, 0):
            raise ValueError("Forced ledger check consumed environment randomness")
        checked_difference(
            audit["state_after"]["reference_price"], ref["next_price"], 0, "next price"
        )
        if audit["state_after"]["time_remaining"] != ref["next_time_remaining"]:
            raise ValueError("Next time mismatch")
        row = {
            "config": name,
            "case_id": case["case_id"],
            "time_remaining": before["time_remaining"],
            "reference_price": before["reference_price"],
            "q_0": before["inventories"]["dealer_0"],
            "q_1": before["inventories"]["dealer_1"],
            "cash_0": before["cash"]["dealer_0"],
            "cash_1": before["cash"]["dealer_1"],
            "action_0": actions["dealer_0"],
            "action_1": actions["dealer_1"],
            **ref["event"],
            "probability": ref["probability"],
            "environment_probability": real["probability"],
            "c_probability": planner["probability"],
            "next_reference_price": ref["next_price"],
            "next_time_remaining": ref["next_time_remaining"],
            "terminal": ref["terminal"],
        }
        ledger_errors = []
        for i, d in enumerate(DEALERS):
            for field, value in ref["ledger"][d].items():
                tol = 0 if field.startswith("inventory_after") else LEDGER_TOL
                ledger_errors.append(
                    checked_difference(
                        audit["ledger"][d][field],
                        value,
                        tol,
                        f"{case['case_id']}/{d}/{field}",
                    )
                )
                row[f"{field}_{i}"] = value
            q_pre = ref["ledger"][d]["inventory_after_execution"]
            q_next = ref["ledger"][d]["inventory_after_step"]
            if not -2 <= q_pre <= 2 or real["next_state"]["inventories"][d] != q_next:
                raise ValueError("Inventory bound or post-liquidation state mismatch")
            if planner["inventory_after_execution"][d] != q_pre:
                raise ValueError("C pre-liquidation inventory mismatch")
            for target in (real, planner, result):
                ledger_errors.append(
                    checked_difference(
                        target["rewards"][d],
                        ref["ledger"][d]["reward"],
                        LEDGER_TOL,
                        "reward",
                    )
                )
            row[f"bid_enabled_{i}"] = before["inventories"][d] < 2
            row[f"ask_enabled_{i}"] = before["inventories"][d] > -2
        row.update(
            max_probability_abs_error=max(errors),
            max_ledger_abs_error=max(ledger_errors),
            passed=True,
        )
        result_rows.append(row)
    return result_rows


def short_horizon_reference(config, opponent_id=4):
    """Direct one- and two-period tree, using A's ledger rather than C recursion."""
    q_values = {}
    for h in (1, 2):
        for q0, q1 in STATES:
            before = {
                "reference_price": 100,
                "cash": dict.fromkeys(DEALERS, 0),
                "inventories": dict(zip(DEALERS, (q0, q1))),
                "time_remaining": h,
            }
            for action in range(9):
                terms = []
                for row in expected_branches(
                    config, before, dict(zip(DEALERS, (action, opponent_id)))
                ):
                    continuation = 0.0
                    if h == 2:
                        next_pair = tuple(
                            row["ledger"][d]["inventory_after_step"] for d in DEALERS
                        )
                        continuation = max(q_values[1, *next_pair, a] for a in range(9))
                    terms.append(
                        row["probability"]
                        * (
                            row["ledger"]["dealer_0"]["reward"]
                            + config["public_config"]["gamma"] * continuation
                        )
                    )
                q_values[h, q0, q1, action] = math.fsum(terms)
    return q_values


def reconcile_oracles(configs, c2_path):
    rows, references, long_values = [], {}, {}
    for name, config in configs.items():
        mine = short_horizon_reference(config)
        references[name] = mine
        short = deepcopy(config)
        short["public_config"]["horizon"] = (
            2  # Evaluation depth only; source settings remain unchanged.
        )
        c_result = c_solve(short, 4)
        for (h, q0, q1, a), value in mine.items():
            theirs = c_result["Q"][h][q0, q1][a]
            diff = checked_difference(
                theirs, value, 1e-12, "independent short-horizon Q"
            )
            rows.append(
                dict(
                    config=name,
                    time_remaining=h,
                    q_self=q0,
                    q_opp=q1,
                    opponent_id=4,
                    action_id=a,
                    independent_value=value,
                    c_value=theirs,
                    abs_difference=diff,
                    tolerance=1e-12,
                    passed=True,
                )
            )
        long_values[name] = a3_oracle.solve(config, "fixed_middle")["values"]
    with Path(c2_path).open(encoding="utf-8", newline="") as stream:
        c2 = list(csv.DictReader(stream))
    expected_keys = {
        ("arithmetic", name, "4", str(q0), str(q1), str(h), str(a))
        for name in configs
        for q0, q1 in ((0, 0), (-2, 2), (2, -2), (2, 2), (-1, 1))
        for h in (1, 2)
        for a in range(9)
    } | {
        ("monte_carlo", "base", "4", str(q0), str(q1), "50", "policy")
        for q0, q1 in ((0, 0), (-2, 2), (2, -2), (2, 2), (-1, 1))
    }
    keys = [
        tuple(
            row[k]
            for k in (
                "check",
                "config",
                "opponent_id",
                "q_self",
                "q_opp",
                "time_remaining",
                "action_id",
            )
        )
        for row in c2
    ]
    if len(keys) != len(set(keys)) or set(keys) != expected_keys:
        raise ValueError("Incomplete or duplicate C2 evidence")
    c2_rows = []
    for row in c2:
        name, q0, q1, h = (
            row["config"],
            int(row["q_self"]),
            int(row["q_opp"]),
            int(row["time_remaining"]),
        )
        if int(row["opponent_id"]) != 4 or row["passed"] != "True":
            raise ValueError("Unsupported or failed C2 reference row")
        if row["check"] == "arithmetic":
            value = references[name][h, q0, q1, int(row["action_id"])]
            tolerance = 1e-12
        elif row["check"] == "monte_carlo":
            value = long_values[name][h][q0, q1]
            tolerance = 5.1e-7  # C's target is serialized to six decimals.
            if int(row["mc_episodes"]) != 2000 or not 0 < float(row["mc_std_error"]):
                raise ValueError(
                    "C2 sampling evidence does not match the supplied 2000-episode protocol"
                )
        else:
            raise ValueError("Unknown C2 check type")
        diff = checked_difference(
            float(row["oracle_value"]), value, tolerance, "C2 saved target"
        )
        c2_rows.append(
            {
                **row,
                "a_independent_value": value,
                "a_abs_difference": diff,
                "a_serialization_tolerance": tolerance,
                "a_passed": True,
            }
        )
    if len(c2_rows) != 185:
        raise ValueError("Expected the complete 180 arithmetic + 5 Monte Carlo C2 rows")
    return rows, c2_rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/validation")
    parser.add_argument("--c2-checks", type=Path, default=ROOT / C2_REFERENCE)
    parser.add_argument("--source-revision", default="unrecorded")
    args = parser.parse_args(argv)
    configs = {
        name: load_config(ROOT / f"configs/{name}.json") for name in ("base", "debug")
    }
    transitions = [
        row
        for name, config in configs.items()
        for case in scenarios()
        for row in export_case(config, name, case)
    ]
    oracle, c2 = reconcile_oracles(configs, args.c2_checks)
    outputs = {
        "inventory_transitions.csv": transitions,
        "inventory_oracle_comparison.csv": oracle,
        "c2_oracle_reconciliation.csv": c2,
    }
    for name, rows in outputs.items():
        write_csv(args.output / name, rows)
    sources = (
        "scripts/check_inventory_transitions.py",
        "scripts/check_accounting_fixtures.py",
        "scripts/oracle_headroom.py",
        "src/qd2/env.py",
        "src/qd2/planning.py",
        "configs/base.json",
        "configs/debug.json",
    )
    summary = {
        "task": "P2-A3",
        "source_revision": args.source_revision,
        "source_sha256": {
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources
        },
        "config_fingerprints": {
            name: fingerprint(config) for name, config in configs.items()
        },
        "scenario_count_per_config": len(scenarios()),
        "transition_rows": len(transitions),
        "probability_tolerance": PROB_TOL,
        "ledger_tolerance": LEDGER_TOL,
        "max_probability_abs_error": max(
            r["max_probability_abs_error"] for r in transitions
        ),
        "max_ledger_abs_error": max(r["max_ledger_abs_error"] for r in transitions),
        "short_horizon_values_checked": len(oracle),
        "max_short_horizon_abs_difference": max(r["abs_difference"] for r in oracle),
        "c2_source_revision": C2_SHA,
        "c2_source_url": f"https://github.com/Zerune0/market-making-learning/blob/{C2_SHA}/results/validation/oracle_mc_checks.csv",
        "c2_reference_sha256": hashlib.sha256(args.c2_checks.read_bytes()).hexdigest(),
        "c2_targets_checked": len(c2),
        "c2_mc_scope": "Targets independently checked with A3 fixed-opponent oracle; saved means/SEs are C's evidence, not a new Monte Carlo run by this command.",
        "terminal_semantics": "inventory_after_execution is pre-liquidation; inventory_after_step is zero at terminal; final reward includes liquidation once",
        "passed": True,
        "artifacts": {
            name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
            for name in outputs
        },
    }
    (args.output / "p2_a3_transition_checks.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"PASS: {len(transitions)} branches, {len(oracle)} independent horizon-one/two values, {len(c2)} C2 targets"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

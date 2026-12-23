"""P2-C1 demo: known-model finite-horizon planner against a fixed opponent.

Prints one full action-value calculation at horizon 1 and at horizon 2, solves
the chosen config, checks the transition law against A's simulator, and writes
results/validation/oracle_values.csv. Benchmark only: it reads simulator_private.

    python scripts/demo_known_model_planner.py
    python scripts/demo_known_model_planner.py --config configs/base.json \
        --opponent uniform --output results/validation/oracle_values_base.csv
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.env import enumerate_transitions  # noqa: E402
from qd2.planning import (  # noqa: E402
    KnownModel,
    load_config,
    marginal_transitions,
    normalize_opponent,
    oracle_rows,
    quote_offsets,
    side_mask,
    solve,
)

FIELDS = (
    "time_remaining",
    "q_self",
    "q_opp",
    "action_id",
    "bid_offset",
    "ask_offset",
    "q_value",
    "state_value",
    "optimal",
)


def show_calculation(model, result, opponent, state, h, action):
    """Print Q_h(state, action) term by term, as a reviewer would by hand."""
    q_self, q_opp = state
    bid, ask = quote_offsets(action, model.offsets)
    print(f"\nQ_{h}(q_self={q_self}, q_opp={q_opp}, id={action}: bid {bid}/ask {ask})")
    print(f"  next (q_self, q_opp)   prob       E[r | next]   V_{h - 1}(next)")
    total = 0.0
    rows = marginal_transitions(model, q_self, q_opp, h, action, opponent)
    for nxt, (p, pr) in sorted(rows.items()):
        v_next = result["V"][h - 1][nxt]
        print(f"  {str(nxt):<20} {p:.6f}   {pr / p:+.6f}     {v_next:+.6f}")
        total += pr + model.gamma * p * v_next
    mass = sum(p for p, _ in rows.values())
    print(f"  probability mass = {mass:.12f}")
    print(f"  Q = sum p * (r + {model.gamma} * V_{h - 1}) = {total:.6f}")
    if h == 1:
        print("  (h = 1: r includes the single liquidation adjustment; V_0 = 0)")
    assert abs(total - result["Q"][h][state][action]) < 1e-12
    return total


def check_against_simulator(path, model):
    """Max abs difference vs A's enumerate_transitions, all states and actions."""
    worst = 0.0
    for h in sorted({1, 2, model.horizon}):
        for i in model.inventories():
            for j in model.inventories():
                q = {"dealer_0": i, "dealer_1": j}
                state = {
                    "inventories": q,
                    "cash": {"dealer_0": 0, "dealer_1": 0},
                    "reference_price": 100,
                    "time_remaining": h,
                }
                for a in range(9):
                    for b in range(9):
                        joint = {"dealer_0": a, "dealer_1": b}
                        mine = aggregate(model.branches(q, h, joint))
                        theirs = aggregate(enumerate_transitions(path, state, joint))
                        assert mine.keys() == theirs.keys(), (h, i, j, a, b)
                        for k in mine:
                            diff = max(abs(x - y) for x, y in zip(mine[k], theirs[k]))
                            worst = max(worst, diff)
    return worst


def aggregate(branches):
    """Group by post-execution inventories: probability and expected rewards."""
    acc = {}
    for b in branches:
        inv = b["inventory_after_execution"]
        key = (inv["dealer_0"], inv["dealer_1"])
        p, r0, r1 = acc.get(key, (0.0, 0.0, 0.0))
        pb = b["probability"]
        acc[key] = (
            p + pb,
            r0 + pb * b["rewards"]["dealer_0"],
            r1 + pb * b["rewards"]["dealer_1"],
        )
    return acc


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_opponent(text):
    return "uniform" if text == "uniform" else int(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/debug.json")
    parser.add_argument(
        "--opponent",
        default="4",
        help="'uniform' or a fixed action id 0-8 (default 4: bid 2 / ask 2)",
    )
    parser.add_argument("--output", default="results/validation/oracle_values.csv")
    args = parser.parse_args()

    config_path = ROOT / args.config
    envelope = load_config(config_path)
    opponent_spec = parse_opponent(args.opponent)
    model = KnownModel(envelope)
    opponent = normalize_opponent(opponent_spec)
    result = solve(envelope, opponent_spec)
    print(f"config {args.config}: H={model.horizon}, gamma={model.gamma}")
    print(f"fixed opponent policy: {args.opponent}")

    show_calculation(model, result, opponent, (0, 0), 1, 4)
    if model.horizon >= 2:
        show_calculation(model, result, opponent, (0, 0), 2, 4)

    H = model.horizon
    print(f"\nV_{H}(0, 0) = {result['V'][H][(0, 0)]:.6f}")
    print(f"greedy quotes at h={H}, opponent flat (q_self: id bid/ask):")
    for i in model.inventories():
        a = result["policy"][H][(i, 0)]
        bid, ask = quote_offsets(a, model.offsets)
        mask = side_mask(i, model.bounds)
        bid = f"{bid:g}" if mask["bid"] else "off"
        ask = f"{ask:g}" if mask["ask"] else "off"
        ties = result["ties"][H][(i, 0)]
        print(f"  {i:+d}: id {a} ({bid}/{ask}); optimal ids {ties}")

    worst = check_against_simulator(config_path, model)
    print(f"\nmax abs difference vs qd2.env.enumerate_transitions: {worst:.2e}")
    assert worst < 1e-10

    out = ROOT / args.output
    rows = oracle_rows(result)
    write_csv(out, rows)
    print(f"wrote {args.output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

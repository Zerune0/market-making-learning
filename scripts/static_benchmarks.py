"""Reproduce P2-A2's no-inventory payoff, Nash, joint-profit and sampling checks."""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path
from statistics import NormalDist
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.benchmarks import (  # noqa: E402
    ACTIONS,
    CATEGORIES,
    DEALERS,
    StaticGame,
    classify_payoffs,
    outcomes,
    payoff_table,
    simulator_projection,
)
from qd2.env import MarketEnvironment, enumerate_transitions, load_config  # noqa: E402
from qd2.seeds import ENVIRONMENT, NAMESPACE, fingerprint, seed_bundle  # noqa: E402

PAIRS = ((0, 0), (4, 4), (8, 8), (0, 8), (8, 0), (2, 6))
METRICS = (
    *CATEGORIES,
    "fill_dealer_0",
    "fill_dealer_1",
    "no_execution",
    "profit_0",
    "profit_1",
)


def category(event):
    return (
        "no_arrival"
        if not event["opportunity_occurred"]
        else f"{event['order_side']}_{event['outcome']}"
    )


def exact_simulator_check(config, game):
    projection = simulator_projection(config)
    state = projection["initial_state"] | {"time_remaining": 1}
    probability_error = reward_error = 0.0
    for a in ACTIONS:
        for b in ACTIONS:
            expected = {e["category"]: e for e in outcomes(game, a, b)}
            actual = enumerate_transitions(
                projection, state, dict(zip(DEALERS, (a, b)))
            )
            if len(actual) != 7 or {category(e["event"]) for e in actual} != set(
                CATEGORIES
            ):
                raise ValueError(
                    "Simulator event categories differ from the static game"
                )
            if not math.isclose(
                math.fsum(e["probability"] for e in actual), 1, abs_tol=1e-12, rel_tol=0
            ):
                raise ValueError("Simulator probabilities do not sum to one")
            for e in actual:
                ref = expected[category(e["event"])]
                probability_error = max(
                    probability_error, abs(e["probability"] - ref["probability"])
                )
                for d, name in enumerate(DEALERS):
                    reward_error = max(
                        reward_error, abs(e["rewards"][name] - ref["profits"][d])
                    )
                    if not e["terminal"] or e["next_state"]["inventories"][name] != 0:
                        raise ValueError("Static trial failed to close inventory")
    if probability_error > 1e-12 or reward_error > 1e-10:
        raise ValueError(
            "Independent payoff/probability calculation disagrees with simulator"
        )
    return {
        "joint_actions_checked": 81,
        "events_per_joint_action": 7,
        "probability_max_abs_error": probability_error,
        "reward_max_abs_error": reward_error,
        "passed": True,
    }


def event_metric(event, metric):
    cat = event["category"]
    if metric.startswith("profit_"):
        return event["profits"][int(metric[-1])]
    if metric.startswith("fill_dealer_"):
        return float(cat.endswith(metric[5:]))
    if metric == "no_execution":
        return float(cat == "no_arrival" or cat.endswith("no_trade"))
    return float(cat == metric)


def wilson_interval(successes, n, z=1.959963984540054):
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def monte_carlo(config, game, pair, n, master_seed, family_size, family_alpha=0.01):
    if (
        type(n) is not int
        or n < 2
        or type(family_size) is not int
        or family_size < 1
        or not 0 < family_alpha < 1
    ):
        raise ValueError("Invalid sampling budget or error level")
    if type(master_seed) is not int or master_seed < 0:
        raise ValueError("Invalid master seed")
    events = outcomes(game, *pair)
    projection = simulator_projection(config)
    actions = dict(zip(DEALERS, pair))
    env = MarketEnvironment(allow_unapproved_fixture=True)
    run_id = f"p2-a2-{game.identity}-{pair[0]}-{pair[1]}"
    counts, sums, squares = Counter(), [0.0, 0.0], [0.0, 0.0]
    for trial in range(n):
        seeds = seed_bundle(
            master_seed, run_id, "fixture", "environment", episode=trial
        )
        env.reset(seeds, projection)
        result = env.step(actions)
        cat = category(result["feedback"])
        counts[cat] += 1
        audit = env.audit_last_step()
        if not result["terminal"] or audit["rng"]["draw_counts"] != dict.fromkeys(
            ENVIRONMENT, 1
        ):
            raise ValueError(
                "Trial did not use exactly one draw per environment stream"
            )
        for d, name in enumerate(DEALERS):
            reward = result["rewards"][name]
            ledger = audit["ledger"][name]
            if (
                ledger["inventory_after_step"] != 0
                or ledger["inventory_penalty"] != 0
                or ledger["liquidation_adjustment"] != 0
                or not math.isclose(
                    reward, ledger["cash_after_step"], rel_tol=0, abs_tol=1e-10
                )
            ):
                raise ValueError("Sample ledger disagrees with static profit")
            sums[d] += reward
            squares[d] += reward * reward
    x = math.log(2 * family_size / family_alpha)
    rows = []
    for metric in METRICS:
        values = [event_metric(e, metric) for e in events]
        expected = math.fsum(e["probability"] * v for e, v in zip(events, values))
        variance = math.fsum(
            e["probability"] * (v - expected) ** 2 for e, v in zip(events, values)
        )
        if metric.startswith("profit_"):
            d = int(metric[-1])
            observed = sums[d] / n
            empirical_se = math.sqrt(
                max(0, (squares[d] - n * observed**2) / (n - 1)) / n
            )
            half = NormalDist().inv_cdf(0.975) * empirical_se
            ci = (observed - half, observed + half)
            ci_method, count = "normal_95_approximate", ""
        else:
            count = sum(counts[e["category"]] * v for e, v in zip(events, values))
            observed = count / n
            empirical_se = math.sqrt(observed * (1 - observed) / n)
            ci = wilson_interval(count, n)
            ci_method = "wilson_95_marginal"
        # Two-sided bounded-variable Bernstein bound, union-bounded over every
        # predeclared metric/pair/config in this invocation. CIs are descriptive;
        # failure uses this separate simultaneous diagnostic threshold.
        bound = math.sqrt(2 * variance * x / n) + 2 * (
            max(values) - min(values)
        ) * x / (3 * n)
        rows.append(
            {
                "action_0": pair[0],
                "action_1": pair[1],
                "metric": metric,
                "samples": n,
                "event_count": count,
                "expected": expected,
                "observed": observed,
                "error": observed - expected,
                "expected_standard_error": math.sqrt(variance / n),
                "empirical_standard_error": empirical_se,
                "ci_95_low": ci[0],
                "ci_95_high": ci[1],
                "ci_method": ci_method,
                "simultaneous_error_bound": bound,
                "family_alpha": family_alpha,
                "family_size": family_size,
                "passed": abs(observed - expected) <= bound + 1e-10,
                "master_seed": master_seed,
                "run_id": run_id,
            }
        )
    return rows


def deviations(payoffs, classified):
    table = {(r["action_0"], r["action_1"]): r for r in payoffs}
    rows = []
    for r in classified:
        if not r["pure_nash"]:
            continue
        pair = (r["action_0"], r["action_1"])
        for d in range(2):
            for action in ACTIONS:
                changed = list(pair)
                changed[d] = action
                alternative = table[tuple(changed)][f"profit_{d}"]
                rows.append(
                    {
                        "action_0": pair[0],
                        "action_1": pair[1],
                        "deviator": DEALERS[d],
                        "deviation_action": action,
                        "candidate_profit": r[f"profit_{d}"],
                        "deviation_profit": alternative,
                        "gain": alternative - r[f"profit_{d}"],
                    }
                )
    return rows


def write_csv(path, rows, empty_fields=()):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]) if rows else empty_fields
        )
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs", nargs="+", default=["configs/base.json", "configs/debug.json"]
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10000,
        help="Independent one-period simulator trials per fixed pair/config",
    )
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--output", type=Path, default=Path("results/validation"))
    parser.add_argument(
        "--source-revision",
        default="unrecorded",
        help="Owning simulator/config Git revision, not an inferred current HEAD",
    )
    args = parser.parse_args(argv)
    if args.samples < 2 or args.seed < 0 or len(set(args.configs)) != len(args.configs):
        parser.error("Use unique configs, at least 2 samples and a nonnegative seed")
    start = perf_counter()
    all_payoffs, all_classified, all_checks, all_deviations, summaries = (
        [],
        [],
        [],
        [],
        [],
    )
    family_size = len(args.configs) * len(PAIRS) * len(METRICS)
    for config_path in args.configs:
        config = load_config(config_path)
        game = StaticGame.from_config(config)
        identity = {
            "benchmark_id": game.identity,
            "config_path": config_path,
            "source_config_sha256": fingerprint(config),
            "mode": "static_no_inventory",
        }
        payoffs = payoff_table(game)
        classified = classify_payoffs(payoffs)
        exact = exact_simulator_check(config, game)
        checked = []
        for pair in PAIRS:
            checked.extend(
                monte_carlo(config, game, pair, args.samples, args.seed, family_size)
            )
        all_payoffs.extend(identity | r for r in payoffs)
        all_classified.extend(identity | r for r in classified)
        all_checks.extend(identity | r for r in checked)
        all_deviations.extend(identity | r for r in deviations(payoffs, classified))
        nash = [r for r in classified if r["pure_nash"]]
        summaries.append(
            identity
            | {
                "settings": game.specification(),
                "simulator_projection": simulator_projection(config),
                "exact_simulator_check": exact,
                "pure_nash": nash,
                "nash_status": "pure_nash_found"
                if nash
                else "no_pure_nash_found; mixed solver requires team agreement",
                "joint_profit_maxima": [
                    r for r in classified if r["joint_profit_maximum"]
                ],
                "sampling_checks_passed": all(r["passed"] for r in checked),
            }
        )
        print(
            config_path,
            "Nash:",
            [(r["action_0"], r["action_1"]) for r in nash],
            "joint maximum:",
            [
                (r["action_0"], r["action_1"])
                for r in classified
                if r["joint_profit_maximum"]
            ],
            flush=True,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("static_payoffs.csv", all_payoffs),
        ("equilibrium_candidates.csv", all_classified),
        ("probability_checks.csv", all_checks),
        ("unilateral_deviations.csv", all_deviations),
    ]:
        write_csv(
            args.output / name,
            rows,
            (
                "benchmark_id",
                "action_0",
                "action_1",
                "deviator",
                "deviation_action",
                "gain",
            ),
        )
    sources = [
        "src/qd2/benchmarks.py",
        "scripts/static_benchmarks.py",
        "src/qd2/env.py",
        "src/qd2/seeds.py",
        *args.configs,
    ]
    summary = {
        "task": "P2-A2 / issue #30",
        "scope": "Static no-inventory diagnostic; not a dynamic equilibrium or learner experiment",
        "source_revision": args.source_revision,
        "source_sha256": {
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources
        },
        "command": [
            "python",
            "-S",
            "scripts/static_benchmarks.py",
            *(argv if argv is not None else sys.argv[1:]),
        ],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "elapsed_seconds": perf_counter() - start,
        "samples_per_pair": args.samples,
        "total_simulator_trials": args.samples * len(PAIRS) * len(args.configs),
        "seed_namespace": NAMESPACE,
        "master_seed": args.seed,
        "fixed_pairs": PAIRS,
        "sampling_rule": "Independent single-period MarketEnvironment episodes with four B-derived seeds per trial; no forced outcomes",
        "uncertainty": "Marginal 95% Wilson frequency and approximate normal profit intervals; pass/fail uses bounded Bernstein with 0.01 family error budget across all metrics",
        "family_size": family_size,
        "configurations": summaries,
        "passed": all(r["passed"] for r in all_checks),
        "artifacts": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                args.output / n
                for n in (
                    "static_payoffs.csv",
                    "equilibrium_candidates.csv",
                    "probability_checks.csv",
                    "unilateral_deviations.csv",
                )
            ]
        },
    }
    (args.output / "p2_a2_static_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"{len(all_checks)} probability/profit checks; passed={summary['passed']}; trials={summary['total_simulator_trials']}",
        flush=True,
    )
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Reproduce P3-B2 sampled learning curves, exact diagnostics and legal coverage."""

import argparse
import csv
import gzip
import io
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import fsum
from pathlib import Path

from q_trials import (
    BASE,
    CASES,
    DRAFT,
    FIXTURE,
    ME,
    PLAN,
    ROOT,
    collect,
    jobs,
    settings,
)

# isort: split
# q_trials adds the project scripts and src directories.
from check_agent_integration import check_oracle, oracle_config, scenario_config

from qd2.oracle import Oracle, build_transitions
from qd2.scaffold import effective_action
from qd2.seeds import fingerprint

ACTIONS = range(9)
ZERO = (0.0,) * 9


@lru_cache(maxsize=6)
def benchmark(horizon, opponent):
    """Solve the six distinct control problems only after the rollouts."""
    cfg = {**BASE, "public_config": {**BASE["public_config"], "horizon": horizon}}
    oracle = Oracle.from_config(cfg, opponent)
    table, varying = build_transitions(oracle.model, opponent)
    if varying:
        raise ValueError("The pilot requires a stationary opponent")
    return oracle, table


def support(table, initial):
    """Positive-probability states reachable by any legal sequence from this start."""
    i, j, horizon = initial
    layers = {horizon: {(i, j)}}
    for h in range(horizon, 1, -1):
        layers[h - 1] = {
            nxt
            for state in layers[h]
            for action in ACTIONS
            for nxt, p, _ in table[*state, action, False]
            if p > 0
        }
    return layers


def policy_value(policy, table, layers, initial):
    """Evaluate the frozen Q rule, averaging over all exact greedy ties."""
    q = {tuple(state): values for state, values, _ in policy["rows"]}
    gamma = policy["public_config"]["gamma"]
    previous = {}
    for h in range(1, initial[2] + 1):
        values = {}
        for state in layers[h]:
            row = q.get((*state, h), ZERO)
            best = max(row)
            ties = [a for a in ACTIONS if row[a] == best]
            # r already includes branch mass and the final liquidation adjustment.
            values[state] = fsum(
                r if h == 1 else r + gamma * p * previous[nxt]
                for a in ties
                for nxt, p, r in table[*state, a, h == 1]
                if p > 0
            ) / len(ties)
        previous = values
    return previous[initial[:2]]


def coverage(counts, layers, low_max):
    """Keep ID coverage and executable quote equivalence classes separate."""
    live = sum(map(len, layers.values()))
    pairs = 9 * live
    effective = sum(
        3 if abs(i) == 2 else 9 for states in layers.values() for i, _ in states
    )
    groups = set()
    states = set()
    for (i, j, h, a), n in counts.items():
        if (i, j) not in layers[h] or a not in ACTIONS or n <= 0:
            raise ValueError("Visits outside the reachable legal set")
        states.add((i, j, h))
        groups.add((i, j, h, effective_action(i, a)))
    low = sum(n <= low_max for n in counts.values())
    return dict(
        steps=sum(counts.values()),
        reachable_states=live,
        visited_states=len(states),
        unreachable_ids=225 * len(layers) - pairs,
        reachable_ids=pairs,
        unvisited_ids=pairs - len(counts),
        low_visit_ids=low,
        frequent_ids=len(counts) - low,
        visited_ids=len(counts),
        coverage=len(counts) / pairs,
        conditional_coverage=len(counts) / (9 * len(states)),
        reachable_effective=effective,
        visited_effective=len(groups),
        effective_coverage=len(groups) / effective,
    )


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".12g") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


def read_counts(data):
    return {tuple(key): n for *key, n in data}


def summarize(paths, out):
    curves, totals = [], []
    dense = io.StringIO()
    writer = csv.writer(dense, lineterminator="\n")
    writer.writerow(
        ["scenario", "opponent", "seed", "own", "rival", "h", "reachable"]
        + [f"{phase}_{a}" for phase in ("train", "eval") for a in ACTIONS]
    )
    seen = set()
    log_digests = {}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            trial = json.load(stream)
        log_path = path.with_suffix("").with_suffix(".csv.gz")
        with gzip.open(log_path, "rb") as source:
            log_digests[log_path.name] = sha256(source.read()).hexdigest()
        records = trial["records"]
        first = records[0]
        case, name, seed = ident = tuple(
            first[k] for k in ("scenario", "opponent", "seed")
        )
        if ident in seen:
            raise ValueError("Duplicate seed within case")
        seen.add(ident)
        scenario = CASES[case]
        cfg = scenario_config(BASE, scenario, PLAN["learner_seat"])
        rival = FIXTURE["opponents"][name]["oracle_opponent"]
        start = scenario["initial_state"]
        initial = (
            start["learner_inventory"],
            start["opponent_inventory"],
            start["time_remaining"],
        )
        oracle, table = benchmark(initial[2], rival)
        check_oracle(oracle, oracle_config(BASE, cfg), rival)
        layers = support(table, initial)
        optimum = oracle.value(*initial)
        for point, row, policy in zip(
            PLAN["checkpoints"], records, trial["policies"], strict=True
        ):
            if (
                policy["dealer_id"] != ME
                or policy["public_config"] != cfg["public_config"]
                or fingerprint(policy) != row["policy_sha256"]
                or row["training_steps"] != point * initial[2]
                or row["illegal_actions"]
            ):
                raise ValueError("Mismatched evaluation checkpoint")
            value = policy_value(policy, table, layers, initial)
            if optimum - value < -1e-12:
                raise ValueError("Frozen policy exceeds matched optimum")
            curves.append(
                dict(
                    **row,
                    oracle_value=optimum,
                    policy_value=value,
                    exact_gap=optimum - value,
                    sampled_gap=optimum - row["eval_return"],
                )
            )
        train, ev = (read_counts(trial[phase]) for phase in ("train", "evaluation"))
        for phase, counts, expected in (
            ("train", train, records[-1]["training_steps"]),
            ("evaluation", ev, sum(r["eval_steps"] for r in records)),
        ):
            stats = coverage(counts, layers, PLAN["low_visit_max"])
            if stats["steps"] != expected:
                raise ValueError("Visit counts disagree with recorded step counts")
            totals.append(
                dict(scenario=case, opponent=name, seed=seed, phase=phase, **stats)
            )
        for h in sorted(layers, reverse=True):
            for i, j in product(range(-2, 3), repeat=2):
                writer.writerow(
                    [*ident, i, j, h, int((i, j) in layers[h])]
                    + [
                        counts.get((i, j, h, a), 0)
                        for counts in (train, ev)
                        for a in ACTIONS
                    ]
                )
    if seen != set(product(PLAN["scenarios"], PLAN["opponents"], PLAN["seeds"])):
        raise ValueError("Missing or unexpected trials")
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "q_fixed_opponent.csv", curves)
    write_rows(out / "q_coverage.csv", totals)
    # A dense table makes every zero inspectable, including unreachable cells.
    (out / "q_visits.csv.gz").write_bytes(
        gzip.compress(dense.getvalue().encode(), mtime=0)
    )
    metadata = dict(
        plan=PLAN,
        log_sha256_uncompressed=log_digests,
        settings_by_horizon={
            str(h): settings(h, PLAN["checkpoints"][-1]) for h in (1, 50)
        },
        run_id="p3b2-{scenario}-{opponent}-{seed}",
        evaluation_suffix="-eval-{completed_training_episodes}",
        python=platform.python_version(),
        agent="qd2.agents.q_learning.QLearningAgent",
        base_sha256=fingerprint(BASE),
        learner_draft_sha256=fingerprint(DRAFT),
        fixture_sha256=fingerprint(FIXTURE),
        input_sha256={
            p: sha256((ROOT / p).read_text(encoding="utf-8").encode()).hexdigest()
            for p in (
                "analysis/q_trials.py",
                "analysis/q_plot.py",
                "src/qd2/agents/base.py",
                "src/qd2/scaffold.py",
                "analysis/q_learning_curves.py",
                "src/qd2/agents/q_learning.py",
                "src/qd2/agents/baselines.py",
                "src/qd2/runner.py",
                "src/qd2/seeds.py",
                "src/qd2/experiment_log.py",
                "src/qd2/env.py",
                "src/qd2/oracle.py",
                "src/qd2/planning.py",
                "scripts/check_agent_integration.py",
            )
        },
        training_steps=sum(r["block_steps"] for r in curves),
        evaluation_steps=sum(r["eval_steps"] for r in curves),
        independent_runs=len(seen),
        oracle_label=Oracle.label,
        illegal_actions=sum(r["illegal_actions"] for r in curves),
    )
    (out / "q_pilot.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "results/local/p3_b2")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw the chart from the existing CSV",
    )
    args = parser.parse_args()
    if args.plot_only:
        from q_plot import draw

        with (args.output / "q_fixed_opponent.csv").open(
            encoding="utf-8", newline=""
        ) as f:
            draw(list(csv.DictReader(f)), args.output / "q_learning_curves.svg")
        return
    if args.workers < 1:
        parser.error("Choose at least one worker")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new or empty directory for a fresh pilot")
    logs = args.output / "logs"
    logs.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        paths = list(pool.map(collect, jobs(logs)))
    summarize(paths, args.output)
    from q_plot import draw

    with (args.output / "q_fixed_opponent.csv").open(encoding="utf-8", newline="") as f:
        curves = list(csv.DictReader(f))
    draw(curves, args.output / "q_learning_curves.svg")
    print(
        f"{len(paths)} independent trials, {len(curves)} curve points in {args.output}"
    )


if __name__ == "__main__":
    main()

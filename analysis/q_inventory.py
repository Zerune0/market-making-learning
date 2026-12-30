"""P3-B3. Paired three-step Q and best-response diagnostics against fixed rivals."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import fsum, isclose, sqrt
from pathlib import Path
from statistics import fmean, stdev

from q_learning_curves import benchmark, coverage, policy_value, support, write_rows
from q_trials import (
    BASE,
    FIXTURE,
    ME,
    RIVAL,
    ROOT,
    Audit,
    make_opponent,
    settings,
)

# isort: split
# q_trials makes the project scripts and src packages available.
from check_agent_integration import check_oracle, oracle_config, scenario_config

from qd2.agents.q_learning import QLearningAgent
from qd2.env import MarketEnvironment, load_config
from qd2.runner import run_episodes
from qd2.seeds import fingerprint, seed_bundle

PLAN = json.loads((ROOT / "configs/q_inventory.json").read_text(encoding="utf-8"))
H = load_config(ROOT / PLAN["horizon_from"])["public_config"]["horizon"]
CHECKPOINTS = "q_inventory_checkpoints.json.gz"
TRACE = "q_inventory_trace.csv"
GAPS = "q_inventory_gap.csv"


def configuration(own, other):
    """Use the debug horizon, without imposing the accounting tape's actions."""
    scenario = {
        "id": f"q-inventory-{own}-{other}",
        "initial_state": {
            "reference_price": BASE["initial_state"]["reference_price"],
            "learner_inventory": own,
            "opponent_inventory": other,
            "time_remaining": H,
        },
    }
    cfg = scenario_config(BASE, scenario, PLAN["learner_seat"])
    if (
        cfg["execution_mode"] != "stochastic_candidate"
        or cfg["initial_state"]["inventories"] != {ME: own, RIVAL: other}
        or PLAN["sampling_law"] != FIXTURE["base_config"]
        or H != 3
    ):
        raise ValueError("Unexpected diagnostic configuration")
    cfg["config_id"] = f"p3-b3-{own}-{other}"
    return cfg


def check_path(rows, cfg, opponent, label, trace):
    """Replay both ledgers from submitted IDs, fills and price moves."""
    public = cfg["public_config"]
    inv = cfg["initial_state"]["inventories"].copy()
    price = cfg["initial_state"]["reference_price"]
    if len(rows) != H:
        raise ValueError("Incomplete trajectory")
    shocks = []
    for t, row in enumerate(rows):
        last = t == H - 1
        fb = row["feedback"]
        move = row["next_reference_price"] - price
        shocks.append((fb["opportunity_occurred"], fb["order_side"], move))
        if (
            row["terminal"] != last
            or row["step"] != t
            or fb["joint_action"][RIVAL] != opponent
            or fb["shared_state"]["inventories"] != inv
            or fb["shared_state"]["reference_price"] != price
        ):
            raise ValueError("Trajectory or fixed opponent mismatch")
        updated = inv.copy()
        for d in (ME, RIVAL):
            if fb["outcome"] == d:
                updated[d] += 1 if fb["order_side"] == "sell" else -1
        for d, rival in ((ME, RIVAL), (RIVAL, ME)):
            logged = row["dealers"][d]
            a = fb["joint_action"][d]
            post = updated[d]
            delta = post - inv[d]
            next_state = (0, 0, 0) if last else (post, updated[rival], H - t - 1)
            if (
                a not in logged["legal_ids"]
                or a != logged["action_id"]
                or logged["fill"] != bool(delta)
                or tuple(logged["state"]) != (inv[d], inv[rival], H - t)
                or tuple(logged["next_state"]) != next_state
                or post != logged["q_after_execution"]
                or abs(post) > 2
                or fb["action_masks"][d] != {"bid": inv[d] < 2, "ask": inv[d] > -2}
            ):
                raise ValueError("Invalid inventory path, mask or action")
            edge = public["offsets"][a // 3 if delta > 0 else a % 3] if delta else 0
            fee = public["fee"] if delta else 0
            penalty = public["inventory_penalty"] * post**2
            liquidation = -public["liquidation_cost"] * abs(post) if last else 0
            profit = edge - fee + post * move + liquidation
            expected = dict(
                fee=fee,
                penalty=penalty,
                liquidation=liquidation,
                profit=profit,
                reward=profit - penalty,
            )
            if any(
                not isclose(logged[k], v, rel_tol=0, abs_tol=1e-10)
                for k, v in expected.items()
            ):
                raise ValueError("Reward decomposition or liquidation mismatch")
            if trace is not None:
                update = logged["q_update"] or {}
                trace.append(
                    dict(
                        run_id=row["run_id"],
                        role=label,
                        episode=row["episode"],
                        step=t,
                        dealer=d,
                        h=H - t,
                        q=inv[d],
                        rival_q=inv[rival],
                        action=a,
                        effective_id=logged["effective_id"],
                        outcome=fb["outcome"],
                        q_after_execution=post,
                        q_next=next_state[0],
                        offset_earned=edge,
                        price_change=move,
                        mark_to_market=post * move,
                        **expected,
                        target=update.get("target"),
                        new_q=update.get("new_q"),
                    )
                )
        inv, price = updated, row["next_reference_price"]
    return shocks


def train(cfg, spec, seed, run, n, trace, stream):
    public = cfg["public_config"]
    args = settings(H, n)
    q = QLearningAgent(**args)
    replay = Audit(public["gamma"], args["alpha"])
    episodes = run_episodes(
        MarketEnvironment(),
        {ME: q, RIVAL: make_opponent(spec)},
        cfg,
        run_id=run,
        master_seed=seed,
        episodes=n,
    )
    for rows, summary in episodes:
        check_path(
            rows,
            cfg,
            spec["oracle_opponent"],
            "train",
            trace if rows[0]["episode"] == 0 else None,
        )
        replay.episode(rows, summary, stream)
    replay.verify_table(q.policy())
    snapshot = json.loads(json.dumps(q.snapshot(), allow_nan=False))
    probe = QLearningAgent(**args)
    probe.reset(
        dealer_id=ME,
        public_config=public,
        mode="training",
        seed_bundle=seed_bundle(seed, run, "training", ME),
    )
    probe.restore(snapshot)
    if (
        fingerprint(probe.snapshot()) != fingerprint(snapshot)
        or probe.decisions != H * n
    ):
        raise ValueError("Training checkpoint did not round-trip")
    return snapshot, replay


def evaluate(cfg, spec, seed, run, n, checkpoint, replay, trace, stream):
    """Match environment draws by reusing the evaluation run ID and episode index."""
    action = spec["oracle_opponent"]
    oracle, _ = benchmark(H, action)
    check_oracle(oracle, oracle_config(BASE, cfg), action)
    public = cfg["public_config"]
    saved = checkpoint["policy"]
    frozen = QLearningAgent(**settings(H, saved["decisions"] // H))
    audit = Audit(public["gamma"], replay.alpha, replay.q)

    def play(agent, policy):
        return run_episodes(
            MarketEnvironment(),
            {ME: agent, RIVAL: make_opponent(spec)},
            cfg,
            run_id=run,
            master_seed=seed,
            episodes=n,
            frozen={ME: policy, RIVAL: None},
        )

    pairs = []
    before = fingerprint(saved)
    for i, ((q_rows, q_summary), (o_rows, o_summary)) in enumerate(
        zip(play(frozen, saved), play(oracle.as_agent(), None), strict=True)
    ):
        sample = trace if i == 0 else None
        shocks = check_path(q_rows, cfg, action, "frozen_q", sample)
        if (
            shocks != check_path(o_rows, cfg, action, "oracle", sample)
            or q_rows[0]["episode"] != i
            or o_rows[0]["episode"] != i
        ):
            raise ValueError("Evaluation shocks or episode indices differ")
        q_return, _ = audit.episode(q_rows, q_summary, stream)
        oracle_return = fsum(
            public["gamma"] ** t * r["dealers"][ME]["reward"]
            for t, r in enumerate(o_rows)
        )
        if any(
            r["dealers"][ME]["action_id"] != oracle.action(*r["dealers"][ME]["state"])
            for r in o_rows
        ):
            raise ValueError("Oracle took a non-reference action")
        if oracle_return != o_summary["dealers"][ME]["discounted_return"]:
            raise ValueError("Oracle return mismatch")
        pairs.append([q_return, oracle_return])
    if (
        len(pairs) != n
        or fingerprint(frozen.policy()) != before
        or fingerprint(saved) != before
    ):
        raise ValueError("Missing evaluation pairs or frozen policy drift")
    return pairs


def se(x):
    """Conditional standard error over independent evaluation episodes."""
    return stdev(x) / sqrt(len(x))


def summarize(config, name, seed, run, checkpoint, pairs):
    """Separate the exact control gap from a paired Monte Carlo estimate."""
    rival = FIXTURE["opponents"][name]["oracle_opponent"]
    oracle, table = benchmark(H, rival)
    check_oracle(oracle, oracle_config(BASE, config), rival)
    inv = config["initial_state"]["inventories"]
    start = (inv[ME], inv[RIVAL], H)
    layers = support(table, start)
    saved = checkpoint["policy"]
    if saved["public_config"] != config["public_config"] or saved["dealer_id"] != ME:
        raise ValueError("Mismatched policy")
    counts = {
        (*state, a): n
        for state, _, visits in saved["rows"]
        for a, n in enumerate(visits)
        if n
    }
    stats = coverage(counts, layers, 4)
    if stats["steps"] != saved["decisions"]:
        raise ValueError("Incomplete training visits")
    value = policy_value(saved, table, layers, start)
    # An empty zero-initialized Q table ties all nine submitted IDs at
    # every state. Evaluate this policy exactly, without another sampled arm.
    untrained = policy_value({**saved, "rows": []}, table, layers, start)
    best = oracle.value(*start)
    start_row = next(v for s, v, _ in saved["rows"] if tuple(s) == start)
    greedy = [a for a, v in enumerate(start_row) if v == max(start_row)]
    qstar = oracle.q_values(*start)
    # Replace only the first action, with optimal continuation in either case.
    first = best - fmean(qstar[a] for a in greedy)
    if best - max(value, untrained) < -1e-12 or first > best - value + 1e-12:
        raise ValueError("Optimality or gap decomposition error")
    q, o = zip(*pairs, strict=True)
    paired = [y - x for x, y in pairs]
    return dict(
        run_id=run,
        seed=seed,
        own=start[0],
        rival=start[1],
        opponent=name,
        opponent_id=rival,
        horizon=H,
        training_steps=saved["decisions"],
        eval_pairs=len(pairs),
        q_mean=fmean(q),
        q_se=se(q),
        oracle_mean=fmean(o),
        oracle_se=se(o),
        paired_gap=fmean(paired),
        paired_se=se(paired),
        q_exact=value,
        oracle_exact=best,
        exact_gap=best - value,
        untrained_exact=untrained,
        untrained_gap=best - untrained,
        training_gain=value - untrained,
        first_action_gap=first,
        later_gap=best - value - first,
        greedy_ids="|".join(map(str, greedy)),
        optimal_ids="|".join(map(str, oracle.optimal_actions(*start))),
        reachable_ids=stats["reachable_ids"],
        unvisited_ids=stats["unvisited_ids"],
        low_visit_ids=stats["low_visit_ids"],
        effective_coverage=stats["effective_coverage"],
        config_sha256=fingerprint(config),
        checkpoint_sha256=fingerprint(checkpoint),
    )


def trial(job):
    (own, other), name, seed, train_n, eval_n, logs = job
    cfg = configuration(own, other)
    spec = FIXTURE["opponents"][name]
    run = f"p3b3-{own}-{other}-{name}-{seed}"
    trace = [] if seed == PLAN["seeds"][0] else None
    with gzip.open(logs / f"{run}.csv.gz", "xt", encoding="utf-8", newline="") as out:
        stream = csv.writer(out, lineterminator="\n")
        stream.writerow(
            "run_id phase episode step own rival h action rival_action explore epsilon reward profit next_own next_rival next_h terminal old_q target new_q".split()
        )
        checkpoint, replay = train(cfg, spec, seed, run, train_n, trace, stream)
        pairs = evaluate(
            cfg, spec, seed, run, eval_n, checkpoint, replay, trace, stream
        )
    row = summarize(cfg, name, seed, run, checkpoint, pairs)
    return row, dict(checkpoint=checkpoint, returns=pairs), trace or []


def generate(out, workers):
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=False)
    grid = list(product(PLAN["inventories"], PLAN["opponents"], PLAN["seeds"]))
    jobs = [
        (*key, PLAN["training_episodes"], PLAN["paired_episodes"], logs) for key in grid
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(trial, jobs))
    rows = [r for r, _, _ in results]
    runs = {r["run_id"]: entry for r, entry, _ in results}
    if len(runs) != len(jobs):
        raise ValueError("Duplicate run ID")
    bundle = dict(
        schema="p3-b3-v1",
        plan=PLAN,
        configs={
            fingerprint(cfg): cfg
            for cfg in (configuration(*s) for s in PLAN["inventories"])
        },
        return_order=["frozen_q", "oracle"],
        runs=runs,
    )
    data = json.dumps(
        bundle, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    (out / CHECKPOINTS).write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
    write_rows(out / GAPS, rows)
    write_rows(out / TRACE, [t for _, _, trace in results for t in trace])
    print(
        f"{len(rows)} runs, {sum(r['eval_pairs'] for r in rows)} paired episodes, {out}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    generate(args.output, args.workers)

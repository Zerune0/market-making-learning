"""Sampled P3-B2 rollouts. The oracle is used separately after training."""

import csv
import gzip
import json
import sys
from collections import Counter
from math import fsum, isclose
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from check_agent_integration import (  # noqa: E402
    load_fixture,
    make_opponent,
    scenario_config,
    seats,
)

from qd2.agents.q_learning import QLearningAgent  # noqa: E402
from qd2.env import MarketEnvironment, load_config  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402
from qd2.seeds import fingerprint, seed_bundle  # noqa: E402

PLAN = json.loads((ROOT / "configs/q_fixed_pilot.json").read_text(encoding="utf-8"))
DRAFT = json.loads((ROOT / "configs/learner_draft.json").read_text(encoding="utf-8"))
FIXTURE = load_fixture()
BASE = load_config(ROOT / FIXTURE["base_config"])
CASES = {s["id"]: s for s in FIXTURE["scenarios"]}
ME, RIVAL = seats(PLAN["learner_seat"])


def settings(horizon, episodes):
    schedule = DRAFT["exploration"]
    return dict(
        alpha=DRAFT["learning"]["alpha_draft"],
        **schedule["intensities"][PLAN["exploration"]],
        decay_decisions=max(
            1, int(episodes * horizon * schedule["decay_fraction_draft"])
        ),
    )


class Audit:
    """Independently replay logged updates and count visits for one phase."""

    def __init__(self, gamma, alpha, training_table=None):
        self.gamma, self.alpha = gamma, alpha
        self.training = training_table is None
        self.q = {} if self.training else training_table
        self.visits = Counter()
        self.illegal = self.explorations = 0
        self.changes = []

    def step(self, row, stream):
        d = row["dealers"][ME]
        state, a = tuple(d["state"]), d["action_id"]
        next_state = tuple(d["next_state"])
        if a not in d["legal_ids"]:
            self.illegal += 1
            raise ValueError("Illegal submitted action")
        key = (state, a)
        self.visits[key] += 1
        self.explorations += int(d["exploration_flag"])
        old = self.q.get(key, 0.0)
        if not d["exploration_flag"] and old != max(
            self.q.get((state, i), 0.0) for i in d["legal_ids"]
        ):
            raise ValueError("Greedy selection differs from the reconstructed policy")
        trace = d["q_update"]
        if self.training:
            target = d["reward"]
            if not row["terminal"]:
                target += self.gamma * max(
                    self.q.get((next_state, i), 0.0) for i in d["next_legal_ids"]
                )
            new = old + self.alpha * (target - old)
            if (
                d["visit_count_after"] != self.visits[key]
                or trace is None
                or any(
                    not isclose(x, y, abs_tol=1e-12, rel_tol=0)
                    for x, y in zip(
                        (old, target, new),
                        (trace["old_q"], trace["target"], trace["new_q"]),
                    )
                )
            ):
                raise ValueError("Recorded Q update disagrees with independent replay")
            self.q[key] = new
            self.changes.append(abs(new - old))
        elif trace is not None or self.explorations or d["epsilon"] != 0:
            raise ValueError("Frozen evaluation updated or explored")
        stream.writerow(
            [
                row["run_id"],
                row["mode"],
                row["episode"],
                row["step"],
                *state,
                a,
                row["dealers"][RIVAL]["action_id"],
                int(d["exploration_flag"]),
                d["epsilon"],
                d["reward"],
                d["profit"],
                *next_state,
                int(row["terminal"]),
                old,
                trace["target"] if trace else "",
                trace["new_q"] if trace else "",
            ]
        )

    def episode(self, rows, summary, stream):
        for row in rows:
            self.step(row, stream)
        metrics = summary["dealers"][ME]
        ret = fsum(
            self.gamma**i * r["dealers"][ME]["reward"] for i, r in enumerate(rows)
        )
        profit = fsum(r["dealers"][ME]["profit"] for r in rows)
        if (ret, profit) != (metrics["discounted_return"], metrics["profit"]):
            raise ValueError("Return or profit disagrees with logged transitions")
        return ret, profit

    def verify_table(self, policy):
        if policy["decisions"] != self.visits.total() or len(policy["rows"]) != len(
            {s for s, _ in self.visits}
        ):
            raise ValueError("State or decision count mismatch")
        for s, values, counts in policy["rows"]:
            for a in range(9):
                key = (tuple(s), a)
                if self.q.get(key, 0.0) != values[a] or self.visits[key] != counts[a]:
                    raise ValueError("Checkpoint differs from the replayed Q table")


def trial(job):
    case, name, seed, out, points, eval_n = job
    cfg = scenario_config(BASE, CASES[case], PLAN["learner_seat"])
    public = cfg["public_config"]
    h, gamma = public["horizon"], public["gamma"]
    args = settings(h, points[-1])
    spec = FIXTURE["opponents"][name]
    run_id = f"p3b2-{case}-{name}-{seed}"
    learner = QLearningAgent(**args)
    learner.reset(
        dealer_id=ME,
        public_config=public,
        seed_bundle=seed_bundle(seed, run_id, "training", ME),
        mode="training",
    )
    train = run_episodes(
        MarketEnvironment(),
        {ME: learner, RIVAL: make_opponent(spec)},
        cfg,
        run_id=run_id,
        master_seed=seed,
        episodes=points[-1],
    )
    audit = Audit(gamma, args["alpha"])
    evaluation = Audit(gamma, args["alpha"], audit.q)
    records, snapshots = [], []
    prev = 0
    with gzip.open(
        out / f"{run_id}.csv.gz", "xt", encoding="utf-8", newline="", compresslevel=1
    ) as f:
        stream = csv.writer(f, lineterminator="\n")
        stream.writerow(
            "run_id phase episode step own other h action opponent_action explore epsilon reward profit next_own next_other next_h terminal old_q target new_q".split()
        )
        for until in points:
            start = audit.explorations
            audit.changes.clear()
            block = [audit.episode(*next(train), stream) for _ in range(prev, until)]
            policy = learner.policy()
            audit.verify_table(policy)
            frozen = QLearningAgent(**args)
            before = fingerprint(learner.snapshot())
            evaluation_id = f"{run_id}-eval-{until}"
            episodes = run_episodes(
                MarketEnvironment(),
                {ME: frozen, RIVAL: make_opponent(spec)},
                cfg,
                run_id=evaluation_id,
                master_seed=seed,
                episodes=eval_n,
                frozen={ME: policy, RIVAL: None},
            )
            sampled = [
                evaluation.episode(rows, total, stream) for rows, total in episodes
            ]
            if (
                before != fingerprint(learner.snapshot())
                or frozen.policy() != policy
                or len(sampled) != eval_n
                or policy["decisions"] != until * h
            ):
                raise ValueError("Incomplete rollout or frozen policy drift")
            snapshots.append(policy)
            records.append(
                dict(
                    scenario=case,
                    opponent=name,
                    seed=seed,
                    horizon=h,
                    gamma=gamma,
                    training_steps=until * h,
                    block_steps=(until - prev) * h,
                    eval_steps=eval_n * h,
                    train_return=fmean(x[0] for x in block) if block else None,
                    train_profit=fmean(x[1] for x in block) if block else None,
                    eval_return=fmean(x[0] for x in sampled),
                    eval_profit=fmean(x[1] for x in sampled),
                    exploration_steps=audit.explorations - start,
                    mean_abs_delta_q=fmean(audit.changes) if block else None,
                    max_abs_delta_q=max(audit.changes, default=None),
                    distinct_train_ids=len(audit.visits),
                    illegal_actions=audit.illegal + evaluation.illegal,
                    policy_sha256=fingerprint(policy),
                )
            )
            prev = until
    return records, snapshots, audit.visits, evaluation.visits


def jobs(directory):
    for case in PLAN["scenarios"]:
        for opponent in PLAN["opponents"]:
            for seed in PLAN["seeds"]:
                yield (
                    case,
                    opponent,
                    seed,
                    directory,
                    PLAN["checkpoints"],
                    PLAN["evaluation_episodes"],
                )


def collect(job):
    """Keep compact snapshots beside the local step logs for independent reanalysis."""
    records, policies, train_counts, eval_counts = trial(job)

    def pack(counts):
        return [[*s, a, n] for (s, a), n in sorted(counts.items())]

    case, name, seed, directory, _, _ = job
    path = directory / f"p3b2-{case}-{name}-{seed}.json.gz"
    with gzip.open(path, "xt", encoding="utf-8", compresslevel=1) as f:
        json.dump(
            dict(
                records=records,
                policies=policies,
                train=pack(train_counts),
                evaluation=pack(eval_counts),
            ),
            f,
            allow_nan=False,
            separators=(",", ":"),
        )
    return path

"""P4-A2: where the time goes in an inventory run, and whether a fix keeps every value.

    python scripts/profile_pilots.py        # about a minute

Time is split between the simulator (A), the runner, journal and Q-learner (B) and the
model learner (C). Each function is charged only for its own work, not for timed functions
that it calls. Nothing under src/ is changed: the suggested fixes are tried in this process
only and compared with the current code. Runs use audit-only seeds and are not pilot data.
"""

import argparse
import csv
import json
import platform
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from qd2 import checkpoint, env, runner  # noqa: E402
from qd2.agents.base import DEALERS  # noqa: E402
from qd2.agents.model_based import ModelBasedAgent  # noqa: E402
from qd2.agents.q_learning import QLearningAgent  # noqa: E402
from qd2.benchmarks import simulator_projection  # noqa: E402
from qd2.models.fill import FillEstimator  # noqa: E402
from qd2.pilots import agents_for  # noqa: E402

BASE = env.load_config(ROOT / "configs/base.json")
SEATS = (("Q", "Q"), ("Model", "Q"), ("Model", "Model"))
SEED = 2027020100
# Part: who owns it, and the functions charged to it.
PARTS = {
    "simulator step": ("A", [(env.MarketEnvironment, "step")]),
    "simulator reset and masks": (
        "A",
        [(env.MarketEnvironment, "reset"), (env.MarketEnvironment, "legal_actions")],
    ),
    "runner checks and step log": (
        "B",
        [
            (runner, "_check_observations"),
            (runner, "_check_feedback"),
            (runner, "transition"),
            (runner, "summarize"),
        ],
    ),
    "journal writing": ("B", [(checkpoint.Journal, "append")]),
    "Q-learner act and update": (
        "B",
        [(QLearningAgent, "act"), (QLearningAgent, "update")],
    ),
    "Q-learner snapshot": ("B", [(QLearningAgent, "snapshot")]),
    "simulator snapshot": ("A", [(env.MarketEnvironment, "snapshot")]),
    "model act and update": (
        "C",
        [(ModelBasedAgent, "act"), (ModelBasedAgent, "update")],
    ),
    "model fill fit": ("C", [(FillEstimator, "refit")]),
    "model planning": ("C", [(ModelBasedAgent, "_plan")]),
    "model snapshot": ("C", [(ModelBasedAgent, "snapshot")]),
}
REST = "runner loop and copying"
FIELDS = (
    "kind",
    "pairing",
    "training_episodes",
    "repeats",
    "part",
    "owner",
    "ms_per_episode",
    "share",
    "result",
)


@contextmanager
def replaced(changes):
    """Temporarily replace attributes: (owner, name, make_new(old))."""
    old = [(where, name, vars(where)[name]) for where, name, _ in changes]
    try:
        for (where, name, make), (_, _, original) in zip(changes, old):
            setattr(where, name, make(original))
        yield
    finally:
        for where, name, original in old:
            setattr(where, name, original)


@contextmanager
def timed_parts():
    clock, inner = Counter(), [0.0]

    def timer(part):
        def make(original):
            def measured(*args, **kwargs):
                inner.append(0.0)
                start = perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    spent = perf_counter() - start
                    clock[part] += spent - inner.pop()
                    inner[-1] += spent

            return measured

        return make

    changes = [
        (where, name, timer(part))
        for part, (_, functions) in PARTS.items()
        for where, name in functions
    ]
    with replaced(changes):
        yield clock


def play(seats, training, seed, path, *, resume=False, stop_after=None, crash=None):
    """Train as in the pilots. Returns the journal's rows and the learned policies."""
    row = {"training": training, "horizon": 50, "scenario": "inventory"}
    agents = agents_for({**row, **dict(zip(DEALERS, seats))})
    with checkpoint.open_journal(
        path, source="p4-a2", every=50, resume=resume, stop_after=stop_after
    ) as journal:
        for number, _ in enumerate(
            runner.run_episodes(
                env.MarketEnvironment(),
                agents,
                BASE,
                run_id="p4a2-profile",
                master_seed=seed,
                episodes=training,
                journal=journal,
            ),
            1,
        ):
            if number == crash:
                raise KeyboardInterrupt
        return list(
            journal.db.execute("SELECT raw, summary FROM history ORDER BY seq")
        ), {d: a.snapshot() for d, a in agents.items()}


def profile(seats, training, seed, scratch):
    with timed_parts() as clock:
        start = perf_counter()
        play(seats, training, seed, scratch / f"{'-'.join(seats)}-{training}-{seed}.db")
        total = perf_counter() - start
    clock[REST] = total - sum(clock.values())
    return clock, total


def measure(lengths, scratch):
    records = []
    for seats, (training, repeats) in product(SEATS, lengths):
        runs = [profile(seats, training, SEED + i, scratch) for i in range(repeats)]
        whole = median(total for _, total in runs)
        for part in (*PARTS, REST, "total"):
            values = [t if part == "total" else c[part] for c, t in runs]
            spent = median(values)
            if spent == 0:
                continue
            records.append(
                {
                    "kind": "time",
                    "pairing": "-".join(seats),
                    "training_episodes": training,
                    "repeats": repeats,
                    "part": part,
                    "owner": PARTS[part][0] if part in PARTS else "B" * (part == REST),
                    "ms_per_episode": round(1000 * spent / training, 3),
                    "share": round(spent / whole, 3),
                }
            )
    return records


# ------------------------------------------------------------ suggested fixes


def checkpoint_every(episodes):
    """Save restart state every N episodes. Steps are still written in order."""

    def make(original):
        def append(self, row, summary, snapshot):
            due = summary is None or (row["episode"] + 1) % episodes == 0
            last = row["episode"] + 1 == self.identity["settings"]["episodes"]
            if due or last or self.count + 1 == self.stop_after:
                return original(self, row, summary, snapshot)
            # Same record and chain as the original, without the restart copy.
            raw, total = checkpoint._encode(row), checkpoint._encode(summary)
            self.count += 1
            self.chain = checkpoint.fingerprint([self.chain, raw, total])
            self.db.execute(
                "INSERT INTO history VALUES (?,?,?)", (self.count, raw, total)
            )
            return False

        return append

    return replaced([(checkpoint.Journal, "append", make)])


def try_checkpoints(training, every, scratch):
    """Same steps and policies, including after a crash, with fewer restart copies."""
    seats, seed = ("Model", "Model"), SEED + 50
    start = perf_counter()
    normal = play(seats, training, seed, scratch / "normal.db")
    before = perf_counter() - start
    with checkpoint_every(every):
        start = perf_counter()
        fewer = play(seats, training, seed, scratch / "fewer.db")
        after = perf_counter() - start
        crash = every + every // 2
        try:
            play(seats, training, seed, scratch / "crash.db", crash=crash)
        except KeyboardInterrupt:
            pass
        resumed = play(seats, training, seed, scratch / "crash.db", resume=True)
    if not normal == fewer == resumed:
        raise ValueError("Fewer checkpoints changed a run")
    return {
        "kind": "fix",
        "pairing": "-".join(seats),
        "training_episodes": training,
        "part": f"restart copy every {every} episodes",
        "owner": "B",
        "ms_per_episode": round(1000 * after / training, 3),
        "share": round(after / before, 3),
        "result": f"same {len(normal[0])} steps and policies, also after a crash "
        f"in episode {crash + 1}",
    }


def reference_cases():
    """All masks and action pairs, before and on the last step, in both markets."""
    static = simulator_projection(BASE)
    for left, a, b in product((1, 2, 50), range(-2, 3), range(-2, 3)):
        yield BASE, left, a, b
    yield static, 1, 0, 0


def try_transitions():
    """Check the configuration once instead of on each of the exact transition calls."""

    def enumerate_all():
        out, start = [], perf_counter()
        for config, left, a, b in cases:
            state = {
                "reference_price": 100,
                "cash": dict.fromkeys(DEALERS, 0),
                "inventories": dict(zip(DEALERS, (a, b))),
                "time_remaining": left,
            }
            for pair in product(range(9), repeat=2):
                out.append(
                    env.enumerate_transitions(config, state, dict(zip(DEALERS, pair)))
                )
        return out, perf_counter() - start

    cases = list(reference_cases())
    now, before = enumerate_all()
    # The two configurations were validated when they were loaded.
    with replaced([(env, "load_config", lambda _: lambda config: config)]):
        fixed, after = enumerate_all()
    if now != fixed:
        raise ValueError("A transition value changed")
    return {
        "kind": "fix",
        "part": "validate market once for exact transitions",
        "owner": "A",
        "share": round(after / before, 3),
        "result": f"same {sum(map(len, now))} branches in {len(now)} reference cases",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--quick", action="store_true", help="Short runs for the tests")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/local/p4_a2/pilot_profile.csv"
    )
    args = parser.parse_args(argv)
    lengths = ((2, 1), (4, 1)) if args.quick else ((10, 3), (80, 3), (240, 1))
    fix = (6, 2) if args.quick else (240, 20)
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        records = measure(lengths, scratch)
        records.append(try_checkpoints(*fix, scratch))
    records.append(try_transitions())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for r in records:
        print(*(r.get(k, "") for k in FIELDS), sep=" | ")
    print(
        json.dumps(
            {"python": platform.python_version(), "machine": platform.platform()}
        )
    )
    print(args.output)


if __name__ == "__main__":
    main()

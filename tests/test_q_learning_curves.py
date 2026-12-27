"""Replay short trials and independently check the saved P3-B2 aggregates."""

import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pilots"
sys.path.insert(0, str(ROOT / "analysis"))
import q_learning_curves as analysis  # noqa: E402
import q_trials as trials  # noqa: E402

PLAN = trials.PLAN


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def identity(row):
    return row["scenario"], row["opponent"], int(row["seed"])


@pytest.mark.parametrize("name", PLAN["opponents"])
def test_evaluation_streams_do_not_change_training(tmp_path, name):
    def run(points, folder):
        folder.mkdir()
        job = ("neutral", name, 71, folder, points, 2)
        records, policies, train, evaluation = trials.trial(job)
        with gzip.open(next(folder.glob("*.csv.gz")), "rt") as f:
            rows = list(csv.DictReader(f))
        training = [r for r in rows if r["phase"] == "training"]
        testing = [r for r in rows if r["phase"] == "frozen_evaluation"]
        assert len(training) == train.total() == 150
        assert len(testing) == evaluation.total() == 100 * len(points)
        assert len({r["run_id"] for r in testing}) == len(points)
        assert all(r["target"] and r["new_q"] for r in training)
        assert all(float(r["epsilon"]) == 0 and not r["new_q"] for r in testing)
        assert records[0]["train_return"] is None
        assert policies[0]["rows"] == []
        return training, policies[-1]

    assert run([0, 1, 3], tmp_path / "extra") == run([0, 3], tmp_path / "normal")


@pytest.mark.parametrize("rival", [0, 8, "uniform"])
def test_exact_scoring_matches_oracle_and_handles_unseen_ties(rival):
    oracle, table = analysis.benchmark(1, rival)
    initial = (1, -1, 1)
    support = analysis.support(table, initial)
    public = {**trials.BASE["public_config"], "horizon": 1}
    policy = {"public_config": public, "rows": []}
    q = oracle.q_values(*initial)
    assert analysis.policy_value(policy, table, support, initial) == pytest.approx(
        fmean(q), abs=1e-12
    )
    policy["rows"] = [[list(initial), [1, 0, 0, 0, 1, 0, 0, 0, 0], [0] * 9]]
    assert analysis.policy_value(policy, table, support, initial) == pytest.approx(
        (q[0] + q[4]) / 2, abs=1e-12
    )
    assert analysis.support(table, initial) == {1: {(1, -1)}}
    oracle, table = analysis.benchmark(50, rival)
    initial = (2, -2, 50)
    layers = analysis.support(table, initial)
    rows = [
        [[i, j, h], oracle.q_values(i, j, h), [0] * 9]
        for h, states in layers.items()
        for i, j in states
    ]
    optimal = {"public_config": trials.BASE["public_config"], "rows": rows}
    assert analysis.policy_value(optimal, table, layers, initial) == pytest.approx(
        oracle.value(*initial), abs=1e-12, rel=0
    )


def test_boundary_equivalence_and_unreachable_actions():
    layers = {1: {(2, 2)}}
    stats = analysis.coverage({(2, 2, 1, a): 1 for a in (0, 3, 6)}, layers, 4)
    assert stats["visited_ids"] == 3 and stats["visited_effective"] == 1
    assert stats["reachable_effective"] == 3 and stats["unvisited_ids"] == 6
    assert stats["unreachable_ids"] == 216
    with pytest.raises(ValueError):
        analysis.coverage({(0, 0, 1, 2): 1}, layers, 4)


def test_all_trials_and_checkpoints_match_the_published_objective():
    meta = json.loads((OUT / "q_pilot.json").read_text(encoding="utf-8"))
    assert meta["plan"] == PLAN
    rows = read("q_fixed_opponent.csv")
    runs = defaultdict(list)
    for r in rows:
        runs[identity(r)].append(r)
    assert set(runs) == set(
        product(PLAN["scenarios"], PLAN["opponents"], PLAN["seeds"])
    )
    assert (
        len(runs)
        == meta["independent_runs"]
        == len(meta["log_sha256_uncompressed"])
        == 60
    )
    assert sum(int(r["block_steps"]) for r in rows) == meta["training_steps"]
    assert sum(int(r["eval_steps"]) for r in rows) == meta["evaluation_steps"]
    for (case, name, _), curve in runs.items():
        s = trials.CASES[case]["initial_state"]
        h = s["time_remaining"]
        oracle, _ = analysis.benchmark(
            h, trials.FIXTURE["opponents"][name]["oracle_opponent"]
        )
        value = oracle.value(s["learner_inventory"], s["opponent_inventory"], h)
        last = 0
        for point, r in zip(PLAN["checkpoints"], curve, strict=True):
            assert int(r["training_steps"]) == point * h
            assert int(r["block_steps"]) == (point - last) * h
            assert int(r["eval_steps"]) == PLAN["evaluation_episodes"] * h
            assert bool(r["train_return"]) == bool(point)
            assert (int(r["horizon"]), float(r["gamma"])) == (h, oracle.model.gamma)
            assert float(r["oracle_value"]) == pytest.approx(value, abs=1e-10)
            assert float(r["exact_gap"]) >= -1e-12
            for gap, metric in (
                ("exact_gap", "policy_value"),
                ("sampled_gap", "eval_return"),
            ):
                assert float(r[gap]) + float(r[metric]) == pytest.approx(
                    value, abs=1e-10, rel=0
                )
            assert int(r["illegal_actions"]) == 0 and len(r["policy_sha256"]) == 64
            last = point


def test_dense_counts_reconcile_with_all_coverage_rows():
    # With positive buy/sell, outside and fill probabilities, at most one
    # inventory moves by one unit per step. Every shortest path is possible.
    stats = defaultdict(Counter)
    seen = set()
    with gzip.open(OUT / "q_visits.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = identity(r)
            s = trials.CASES[key[0]]["initial_state"]
            i, j, h = [int(r[k]) for k in ("own", "rival", "h")]
            assert (key, i, j, h) not in seen
            seen.add((key, i, j, h))
            assert -2 <= i <= 2 and -2 <= j <= 2 and 1 <= h <= s["time_remaining"]
            dist = abs(i - s["learner_inventory"]) + abs(j - s["opponent_inventory"])
            live = dist <= s["time_remaining"] - h
            assert int(r["reachable"]) == int(live)
            for phase, prefix in (("train", "train"), ("evaluation", "eval")):
                c = stats[key, phase]
                counts = [int(r[f"{prefix}_{a}"]) for a in range(9)]
                assert min(counts) >= 0 and (live or not any(counts))
                c["steps"] += sum(counts)
                c["reachable_ids"] += 9 * live
                c["visited_ids"] += sum(n > 0 for n in counts)
                c["low_visit_ids"] += sum(
                    0 < n <= PLAN["low_visit_max"] for n in counts
                )
    cov = read("q_coverage.csv")
    assert len(cov) == len(stats) == 120
    assert len(seen) == sum(
        (int(r["unreachable_ids"]) + int(r["reachable_ids"])) // 9
        for r in cov
        if r["phase"] == "train"
    )
    for r in cov:
        c = stats[identity(r), r["phase"]]
        assert all(int(r[k]) == v for k, v in c.items())
        assert c["visited_ids"] + int(r["unvisited_ids"]) == c["reachable_ids"]
        assert float(r["coverage"]) == pytest.approx(
            c["visited_ids"] / c["reachable_ids"]
        )

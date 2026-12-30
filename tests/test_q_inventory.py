"""Independently verify the P3-B3 archive and the runner's model record hook."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from copy import deepcopy
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

import pytest

from qd2.agents.baselines import FixedAgent
from qd2.agents.model_based import UPDATE_RECORD_KEYS, ModelBasedAgent
from qd2.agents.q_learning import QLearningAgent
from qd2.env import MarketEnvironment
from qd2.runner import run_episodes
from qd2.seeds import fingerprint, seed_bundle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/validation"
sys.path.insert(0, str(ROOT / "analysis"))
import q_inventory as exp  # noqa: E402
import q_inventory_sensitivity as sensitivity  # noqa: E402


@pytest.fixture(scope="module")
def bundle():
    with gzip.open(OUT / exp.CHECKPOINTS, "rt", encoding="utf-8") as file:
        return json.load(file)


def records(name):
    with (OUT / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_complete_matched_design_and_restorable_checkpoints(bundle):
    plan = exp.PLAN
    assert bundle["schema"] == "p3-b3-v1" and bundle["plan"] == plan
    assert bundle["return_order"] == ["frozen_q", "oracle"]
    expected = set(
        product(map(tuple, plan["inventories"]), plan["opponents"], plan["seeds"])
    )
    assert len(expected) == 56 and {i for (i, _), _, _ in expected} == set(range(-2, 3))
    rows = records(exp.GAPS)
    assert len(rows) == len(expected) == len(bundle["runs"])
    assert {r["run_id"] for r in rows} == set(bundle["runs"])
    for row in rows:
        start = (int(row["own"]), int(row["rival"]))
        seed = int(row["seed"])
        expected.remove((start, row["opponent"], seed))
        cfg = bundle["configs"][row["config_sha256"]]
        assert fingerprint(cfg) == row["config_sha256"]
        assert cfg == exp.configuration(*start)
        assert cfg["public_config"]["horizon"] == 3
        assert cfg["simulator_private"] == exp.BASE["simulator_private"]
        run = bundle["runs"][row["run_id"]]
        cp = run["checkpoint"]
        assert fingerprint(cp) == row["checkpoint_sha256"]
        learner = QLearningAgent(**exp.settings(3, plan["training_episodes"]))
        learner.reset(
            dealer_id=exp.ME,
            public_config=cfg["public_config"],
            mode="training",
            seed_bundle=seed_bundle(seed, row["run_id"], "training", exp.ME),
        )
        learner.restore(cp)
        assert fingerprint(learner.snapshot()) == fingerprint(cp)
        assert (
            learner.decisions
            == int(row["training_steps"])
            == 3 * plan["training_episodes"]
        )
        assert sum(sum(x) for x in learner.visits.values()) == learner.decisions
        pairs = run["returns"]
        assert len(pairs) == int(row["eval_pairs"]) == plan["paired_episodes"]
        q, o = zip(*pairs, strict=True)
        for label, values in (
            ("q", q),
            ("oracle", o),
            ("paired", [y - x for x, y in pairs]),
        ):
            mean = "paired_gap" if label == "paired" else label + "_mean"
            assert float(row[mean]) == pytest.approx(fmean(values), abs=1e-10)
            assert float(row[label + "_se"]) == pytest.approx(
                stdev(values) / sqrt(len(values)), abs=1e-10
            )
    assert not expected


def test_exact_gap_matches_forward_discounted_action_losses(bundle):
    """Use forward state masses, independently of the backward policy evaluator."""
    for row in records(exp.GAPS):
        rival = exp.FIXTURE["opponents"][row["opponent"]]["oracle_opponent"]
        assert rival == int(row["opponent_id"])
        oracle, table = exp.benchmark(3, rival)
        policy = bundle["runs"][row["run_id"]]["checkpoint"]["policy"]
        q = {tuple(s): v for s, v, _ in policy["rows"]}
        start = (int(row["own"]), int(row["rival"]))
        mass = {start: 1.0}
        losses = []
        for h in (3, 2, 1):
            after = defaultdict(float)
            cost = 0.0
            for state, probability in mass.items():
                values = q.get((*state, h), [0.0] * 9)
                actions = [a for a, v in enumerate(values) if v == max(values)]
                weight = probability / len(actions)
                best = oracle.value(*state, h)
                for a in actions:
                    cost += weight * (best - oracle.q_values(*state, h)[a])
                    for nxt, p, _ in table[*state, a, h == 1]:
                        after[nxt] += weight * p
            assert sum(after.values()) == pytest.approx(1.0, abs=1e-12)
            losses.append(cost * policy["public_config"]["gamma"] ** (3 - h))
            mass = after
        assert float(row["oracle_exact"]) == pytest.approx(
            oracle.value(*start, 3), abs=1e-10
        )
        assert float(row["exact_gap"]) == pytest.approx(sum(losses), abs=1e-10)
        assert float(row["first_action_gap"]) == pytest.approx(losses[0], abs=1e-10)
        assert float(row["later_gap"]) == pytest.approx(sum(losses[1:]), abs=1e-10)
        assert float(row["q_exact"]) == pytest.approx(
            oracle.value(*start, 3) - sum(losses), abs=1e-10
        )


@pytest.mark.parametrize(
    "start,name", [((-2, -2), "fixed_narrow"), ((2, 0), "fixed_wide")]
)
def test_reproduce_training_and_paired_evaluation(start, name, tmp_path, bundle):
    plan = exp.PLAN
    row, saved, trace = exp.trial(
        (
            start,
            name,
            plan["seeds"][0],
            plan["training_episodes"],
            plan["paired_episodes"],
            tmp_path,
        )
    )
    assert saved == bundle["runs"][row["run_id"]]
    archived = [x for x in records(exp.TRACE) if x["run_id"] == row["run_id"]]
    assert len(trace) == len(archived) == 18
    exp.write_rows(tmp_path / exp.TRACE, trace)
    with (tmp_path / exp.TRACE).open(encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == archived


def test_ledger_rejects_bad_path_and_double_liquidation():
    cfg = exp.configuration(2, 2)
    rows, _ = next(
        run_episodes(
            MarketEnvironment(),
            {exp.ME: FixedAgent(0), exp.RIVAL: FixedAgent(8)},
            cfg,
            run_id="p3b3-ledger",
            master_seed=6,
        )
    )
    exp.check_path(rows, cfg, 8, "train", None)
    corrupt = deepcopy(rows)
    corrupt[1]["dealers"][exp.ME]["q_after_execution"] = 3
    with pytest.raises(ValueError, match="inventory"):
        exp.check_path(corrupt, cfg, 8, "train", None)
    terminal = rows[-1]["dealers"][exp.ME]
    assert terminal["liquidation"] != 0
    terminal["reward"] += terminal["liquidation"]
    with pytest.raises(ValueError, match="liquidation"):
        exp.check_path(rows, cfg, 8, "train", None)


def test_runner_snapshots_reused_model_update_payload():
    class ModelStub(FixedAgent):
        def reset(self, **kwargs):
            super().reset(**kwargs)
            self.last_update = (
                None
                if self.mode == "frozen_evaluation"
                else dict(
                    n_fit_obs=0,
                    refit=False,
                    fit_reason="no_fit_yet",
                    fallback_rung=3,
                    plan_fill={"alpha": 0.0, "beta": 0.35},
                    plan_version=1,
                )
            )

        def update(self, observation, action_id, result):
            super().update(observation, action_id, result)
            if self.last_update is not None:
                self.last_update["n_fit_obs"] += 1
                self.last_update["refit"] = result["terminal"]
                if result["terminal"]:
                    self.last_update["fit_reason"] = "too_few_observations"
                    self.last_update["plan_version"] += 1

    def play(frozen):
        a = ModelStub(0)
        rows, _ = next(
            run_episodes(
                MarketEnvironment(),
                {exp.ME: a, exp.RIVAL: FixedAgent(8)},
                exp.configuration(0, 0),
                run_id="p3b3-model-hook",
                master_seed=6,
                frozen=frozen,
            )
        )
        if a.last_update:
            a.last_update["plan_fill"]["beta"] = 99
        return [r["dealers"][exp.ME]["q_update"] for r in rows]

    records_ = play(None)
    assert [r["n_fit_obs"] for r in records_] == [1, 2, 3]
    assert [r["plan_version"] for r in records_] == [1, 1, 2]
    assert [r["refit"] for r in records_] == [False, False, True]
    assert all(r["plan_fill"] == {"alpha": 0.0, "beta": 0.35} for r in records_)
    assert play({exp.ME: None, exp.RIVAL: None}) == [None] * 3


def test_untrained_baseline_is_uniform_at_every_state():
    """Propagate visits forward and accumulate rewards independently of policy_value."""
    by_case = {}
    for row in records(exp.GAPS):
        start = int(row["own"]), int(row["rival"])
        rival = int(row["opponent_id"])
        if (start, rival) not in by_case:
            _, table = exp.benchmark(exp.H, rival)
            mass = {start: 1.0}
            total = 0.0
            for step in range(exp.H):
                after = defaultdict(float)
                for state, prob in mass.items():
                    for action in range(9):
                        for nxt, p, reward_mass in table[
                            *state, action, step == exp.H - 1
                        ]:
                            after[nxt] += prob * p / 9
                            total += (
                                exp.BASE["public_config"]["gamma"] ** step
                                * prob
                                * reward_mass
                                / 9
                            )
                assert sum(after.values()) == pytest.approx(1, abs=1e-12)
                mass = after
            by_case[start, rival] = total
        baseline = by_case[start, rival]
        assert float(row["untrained_exact"]) == pytest.approx(baseline, abs=1e-10)
        assert float(row["untrained_gap"]) == pytest.approx(
            float(row["oracle_exact"]) - baseline, abs=1e-10
        )
        assert float(row["training_gain"]) == pytest.approx(
            float(row["q_exact"]) - baseline, abs=1e-10
        )
        assert float(row["training_gain"]) == pytest.approx(
            float(row["untrained_gap"]) - float(row["exact_gap"]), abs=1e-10
        )
    assert len(by_case) == 14


def test_live_model_row_names_match_the_producer():
    learner = ModelBasedAgent(start=0.3, end=0.05, decay_decisions=40)
    rows, _ = next(
        run_episodes(
            MarketEnvironment(),
            {exp.ME: learner, exp.RIVAL: FixedAgent(0)},
            exp.BASE,
            run_id="b3-c3-update",
            master_seed=37,
        )
    )
    updates = [r["dealers"][exp.ME]["q_update"] for r in rows]
    assert all(set(u) == set(UPDATE_RECORD_KEYS) for u in updates)
    assert [i for i, u in enumerate(updates, 1) if u["refit"]] == [25, 50]
    assert [u["plan_version"] for u in updates] == sorted(
        u["plan_version"] for u in updates
    )
    assert all(r["dealers"][exp.RIVAL]["q_update"] is None for r in rows)


def test_equal_budget_and_matched_seeds_for_h50():
    planned = list(sensitivity.jobs())
    rows = records("q_inventory_sensitivity.csv")
    assert len({r["comparison_id"] for r in rows}) == len(planned) == 36
    blocks = defaultdict(list)
    for row, (rival, seed, name, value) in zip(rows, planned, strict=True):
        assert (
            row["opponent"],
            int(row["seed"]),
            row["parameter"],
            float(row["value"]),
        ) == (rival, seed, name, value)
        assert int(row["decisions"]) == 4000
        blocks[row["stream_id"]].append(row)
        oracle, _ = exp.benchmark(
            50, exp.FIXTURE["opponents"][rival]["oracle_opponent"]
        )
        best = oracle.value(0, 0, 50)
        assert float(row["oracle_exact"]) == pytest.approx(best, abs=1e-10)
        assert float(row["exact_gap"]) == pytest.approx(
            best - float(row["policy_exact"]), abs=1e-10
        )
        assert float(row["gain_over_uniform"]) == pytest.approx(
            float(row["policy_exact"]) - float(row["untrained_exact"]), abs=1e-10
        )
    assert len(blocks) == 6
    for block in blocks.values():
        assert (
            len({(r["opponent"], r["seed"], r["untrained_exact"]) for r in block}) == 1
        )
        assert len({r["settings_sha256"] for r in block}) == 6
        assert sum(r["parameter"] == "q_alpha" for r in block) == 3


@pytest.mark.parametrize("index", [0, 3])
def test_h50_replay_one_candidate_per_learner(index):
    result = sensitivity.trial(list(sensitivity.jobs())[index])
    saved = records("q_inventory_sensitivity.csv")[index]
    assert result["comparison_id"] == saved["comparison_id"]
    assert result["settings_sha256"] == saved["settings_sha256"]
    assert result["exact_gap"] == pytest.approx(float(saved["exact_gap"]), abs=1e-10)

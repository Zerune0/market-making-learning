import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from qd2.agents.base import DEALERS
from qd2.seeds import AGENT, ENVIRONMENT, fingerprint, seed_bundle

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_draft_rebuild_identity_and_balance():
    subprocess.run(
        [sys.executable, "scripts/build_experiment_manifest.py", "--check"],
        cwd=ROOT,
        check=True,
    )
    with (ROOT / "configs/experiment_manifest_draft.csv").open(
        encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))
    assert (
        len(rows)
        == len({r["run_id"] for r in rows})
        == len({r["master_seed"] for r in rows})
        == 180
    )
    assert Counter((r["pairing"], r["exploration"]) for r in rows) == {
        (p, e): 30 for p in ("Q-Q", "Model-Q", "Model-Model") for e in ("low", "high")
    }
    plan = read("configs/experiment_draft.json")
    assert plan["approved_for_integration"] is False
    assert plan["tuning_candidates_including_default"] == {"Q": 1, "Model": 1}
    expected = fingerprint(
        dict(
            plan=plan,
            environment=read(plan["environment"]),
            learner=read(plan["learner"]),
        )
    )
    for r in rows:
        assert r["config_sha256"] == expected
        assert r["status"] == "draft_not_runnable"
        assert r["training_episodes"] == r["evaluation_episodes"] == ""
        assert sorted([r["dealer_0"], r["dealer_1"]]) == sorted(r["pairing"].split("-"))
    for intensity in ("low", "high"):
        mixed = [
            r
            for r in rows
            if r["pairing"] == "Model-Q" and r["exploration"] == intensity
        ]
        assert Counter(r["dealer_0"] for r in mixed) == {"Model": 15, "Q": 15}


def test_reproducible_separate_streams():
    seeds = []
    for phase in ("training", "frozen_evaluation", "fixture"):
        for run in ("a", "b"):
            for owner in (*DEALERS, "environment"):
                for episode in [0, 1] if owner == "environment" else [None]:
                    bundle = seed_bundle(7, run, phase, owner, episode=episode)
                    assert bundle == seed_bundle(7, run, phase, owner, episode=episode)
                    assert set(bundle) == set(
                        ENVIRONMENT if owner == "environment" else AGENT
                    )
                    seeds.extend(bundle.values())
    assert len(seeds) == len(set(seeds))
    assert seed_bundle(7, "a", "training", "dealer_0")["greedy_tie_break"] == int(
        fingerprint(
            ["qd2-v1", 7, "a", "training", "dealer_0", None, "greedy_tie_break"]
        ),
        16,
    )


@pytest.mark.parametrize(
    "owner,episode",
    [("environment", None), ("environment", -1), ("dealer_0", 0), ("dealer_2", None)],
)
def test_invalid_seed_owner_or_reset(owner, episode):
    with pytest.raises(ValueError):
        seed_bundle(7, "a", "training", owner, episode=episode)


def test_saved_example_matches_a3_and_episode_totals():
    path = ROOT / "results/examples/b3"
    meta = read(path / "metadata.json")
    summary = read(path / "summary.jsonl")
    raw = [
        json.loads(line)
        for line in (path / "raw.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    expected = read("fixtures/accounting_cases.json")["debug_replay_expectation"]
    config = read("configs/debug.json")
    # Preserve the historical producer's approval record. Later acceptance
    # changes review status/flags, not numerical inputs or the recorded run.
    approval_metadata = {
        "parameter_review",
        "status",
        "approved_for_integration",
        "public_config",
    }
    assert {
        k: v
        for k, v in meta["settings"]["config"].items()
        if k not in approval_metadata
    } == {k: v for k, v in config.items() if k not in approval_metadata}
    assert {
        k: v
        for k, v in meta["settings"]["config"]["public_config"].items()
        if k != "approved_for_integration"
    } == {
        k: v
        for k, v in config["public_config"].items()
        if k != "approved_for_integration"
    }
    assert meta["config_sha256"] == fingerprint(meta["settings"])
    assert meta["environment_draws"] == 0 and meta["updates"] is False
    assert len(raw) == summary["periods"] == config["public_config"]["horizon"]
    for r in [*raw, summary]:
        assert r["run_id"] == meta["run_id"] and r["episode"] == 0
        assert r["is_fixture"] is True and r["mode"] == "fixture"
    for t, (row, event) in enumerate(zip(raw, config["debug_replay"], strict=True)):
        assert row["step"] == t and row["terminal"] is (t == len(raw) - 1)
        for key in ("joint_action", "outcome", "opportunity_occurred", "order_side"):
            assert row["feedback"][key] == event[key]
        for d in DEALERS:
            assert row["dealers"][d]["reward"] == expected["rewards"][t][d]
            assert row["dealers"][d]["action_id"] == event["joint_action"][d]
    for d in DEALERS:
        steps = [r["dealers"][d] for r in raw]
        totals = summary["dealers"][d]
        assert totals["profit"] == pytest.approx(
            expected["final_cash"][d], abs=1e-10, rel=0
        )
        assert totals["discounted_return"] == pytest.approx(
            expected["discounted_return"][d], abs=1e-10, rel=0
        )
        assert totals["reward_sum"] == pytest.approx(
            sum(r["reward"] for r in steps), abs=1e-10, rel=0
        )
        assert totals["mean_q2"] == sum(
            r["q_after_execution"] ** 2 for r in steps
        ) / len(steps)
        assert totals["fills"] == sum(r["fill"] for r in steps)
        assert steps[-1]["next_legal_ids"] == []
    market = summary["market"]
    spreads = [r["market"]["executed_spread"] for r in raw]
    assert spreads == [2, 6, None]
    assert market["volume"] == sum(r["feedback"]["quantity"] for r in raw) == 2
    assert market["quoted_spread"] == 2 and market["executed_spread"] == 4
    assert market["no_trade_rate"] == 1 / 3 and market["outside_rate"] == 0

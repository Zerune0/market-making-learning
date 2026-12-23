import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from qd2.agents.base import DEALERS
from qd2.agents.baselines import FixedAgent
from qd2.experiment_log import summarize
from qd2.runner import run_episodes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiment import ForcedReplay, fixture_case  # noqa: E402

DEBUG = json.loads((ROOT / "configs/debug.json").read_text())
D0, D1 = DEALERS


def run(case="fixed", config=DEBUG, seed=20, env=None, **options):
    cfg, agents = fixture_case(config, case)
    return list(
        run_episodes(
            env or ForcedReplay(),
            agents,
            cfg,
            run_id="check",
            master_seed=seed,
            fixture=True,
            **options,
        )
    )


def test_hand_ledger_swap_and_liquidation():
    ((raw, total),) = run()
    ((swapped, other),) = run("swap")
    expected = json.loads((ROOT / "fixtures/accounting_cases.json").read_text())[
        "debug_replay_expectation"
    ]
    for i, d in enumerate(DEALERS):
        rival = DEALERS[1 - i]
        for step, r in enumerate(raw):
            assert r["dealers"][d]["reward"] == pytest.approx(
                expected["rewards"][step][d], rel=0, abs=1e-10
            )
            assert r["dealers"][d] == swapped[step]["dealers"][rival]
        values = total["dealers"][d]
        assert values == other["dealers"][rival]
        assert values["profit"] == pytest.approx(expected["final_cash"][d])
        assert values["discounted_return"] == pytest.approx(
            expected["discounted_return"][d]
        )
        assert raw[-1]["dealers"][d]["liquidation"] == -0.2
        assert raw[-1]["dealers"][d]["next_state"] == (0, 0, 0)
    assert total["market"] == other["market"]
    assert total["market"]["volume"] == 2
    assert total["market"]["no_trade_rate"] == pytest.approx(1 / 3)
    assert total["market"]["quoted_spread"] == 2
    assert total["market"]["executed_spread"] == 4
    assert raw[-1]["market"]["executed_spread"] is None
    assert total["dealers"][D0]["mean_q2"] == 1
    assert total["dealers"][D1]["mean_q2"] == pytest.approx(2 / 3)


def test_no_trade_denominators_and_disabled_quotes():
    cfg = deepcopy(DEBUG)
    cfg["initial_state"]["inventories"] = dict.fromkeys(DEALERS, 2)
    for e in cfg["debug_replay"]:
        e.update(opportunity_occurred=False, order_side=None, outcome=None)
    ((rows, summary),) = run(config=cfg)
    m = summary["market"]
    assert m["quoted_periods"] == 0 and m["quoted_spread"] is None
    assert m["volume"] == 0 and m["executed_spread"] is None
    assert m["outside_rate"] is None and m["no_trade_rate"] == 1
    assert summary["dealers"][D0]["boundary_occupancy"] == 1
    assert summary["dealers"][D1]["executed_spread"] is None
    assert rows[0]["dealers"][D1]["effective_id"] == 2
    cfg["debug_replay"][0].update(
        opportunity_occurred=True, order_side="sell", outcome="no_trade"
    )
    ((_, summary),) = run(config=cfg)
    assert summary["market"]["outside_rate"] == 1
    assert summary["market"]["no_arrival"] == 2


def test_random_seed_isolation_and_episode_counts():
    a = run("random", episodes=2)
    assert a == run("random", episodes=2)
    b = run("random", seed=21, episodes=2)
    assert [r["feedback"]["joint_action"] for r in a[0][0]] != [
        r["feedback"]["joint_action"] for r in b[0][0]
    ]
    assert [r["feedback"]["outcome"] for r in a[0][0]] == [D0, D1, None]
    assert all(
        r["dealers"][d]["exploration_flag"]
        for rows, _ in a
        for r in rows
        for d in DEALERS
    )
    fixed = run(episodes=2)
    assert fixed[1][0][0]["dealers"][D0]["visit_count_before"] == 1
    assert fixed[1][1]["episode"] == 1
    with pytest.raises(ValueError, match="complete episode"):
        summarize(a[0][0][:-1], DEBUG["public_config"])
    with pytest.raises(ValueError, match="complete episode"):
        summarize([a[1][0][0], *a[0][0][1:]], DEBUG["public_config"])


def test_joint_call_order_and_private_copies():
    order = []

    class Probe(FixedAgent):
        def act(self, observation):
            assert "joint_action" not in observation
            assert "simulator_private" not in self.public_config
            order.append(("act", self.dealer_id))
            action = super().act(observation)
            observation.clear()
            return action

        def update(self, observation, action_id, result):
            assert (
                "audit" not in result
                and "cash" not in result["feedback"]["shared_state"]
            )
            super().update(observation, action_id, result)
            order.append(("update", self.dealer_id))
            result.clear()

    class Market(ForcedReplay):
        def step(self, joint_action):
            order.append(("step", None))
            return super().step(joint_action)

    agents = {d: Probe(4, allow_unapproved_fixture=True) for d in DEALERS}
    ((rows, _),) = run_episodes(
        Market(), agents, DEBUG, run_id="check", master_seed=11, fixture=True
    )
    assert (
        order
        == [("act", D0), ("act", D1), ("step", None), ("update", D0), ("update", D1)]
        * 3
    )
    assert rows[0]["feedback"]["outcome"] == D0


@pytest.mark.parametrize(
    "fault",
    ["truncated", "wrong_owner", "private", "quantity", "quote", "nested_private"],
)
def test_invalid_feedback_rejected(fault):
    class Broken(ForcedReplay):
        def step(self, joint_action):
            result = super().step(joint_action)
            if fault == "truncated":
                result["truncated"] = True
            if fault == "wrong_owner":
                result["rewards"][D1] = result["rewards"][D0]
            if fault == "private":
                result["feedback"]["truth"] = {}
            if fault == "quantity":
                result["feedback"]["quantity"] = 0
            if fault == "quote":
                result["feedback"]["realized_quotes"][D0]["bid_price"] = None
            if fault == "nested_private":
                result["observations"][D1]["cash"] = 0
            return result

    with pytest.raises(ValueError):
        run(env=Broken())


def test_unapproved_and_wrong_mode_rejected():
    cfg, agents = fixture_case(DEBUG, "fixed")
    with pytest.raises(ValueError, match="approved"):
        list(run_episodes(ForcedReplay(), agents, cfg, run_id="no", master_seed=0))
    with pytest.raises(ValueError, match="deterministic"):
        run(config=json.loads((ROOT / "configs/base.json").read_text()))


def test_cli_writes_one_row_per_joint_step(tmp_path):
    subprocess.run(
        [sys.executable, "scripts/run_experiment.py", "--output", str(tmp_path)],
        check=True,
        cwd=ROOT,
    )
    tmp_path = tmp_path / "01"
    assert len(list(tmp_path.iterdir())) == 3
    for folder in tmp_path.iterdir():
        raw = [json.loads(x) for x in (folder / "raw.jsonl").read_text().splitlines()]
        meta = json.loads((folder / "metadata.json").read_text())
        summary = json.loads((folder / "summary.jsonl").read_text())
        assert len(raw) == 3 and len(summary["dealers"]) == 2
        assert summary["run_id"] == meta["run_id"] == folder.name
        assert meta["environment_draws"] == 0
        assert meta["updates"] is False
        assert summarize(raw, DEBUG["public_config"]) == {
            k: summary[k] for k in ("periods", "market", "dealers")
        }


@pytest.mark.parametrize("case", ["fixed", "random"])
def test_sampled_episodes_reconcile_to_a1_cash_and_draws(case):
    from run_experiment import setup_case

    cfg = json.loads((ROOT / "configs/base.json").read_text())

    def sample(seed):
        env, _, agents, fixture = setup_case(cfg, case)
        assert not fixture
        result = list(
            run_episodes(
                env, agents, cfg, run_id="sample", master_seed=seed, episodes=2
            )
        )
        return result, env.audit_last_step()

    episodes, audit = sample(37)
    assert episodes == sample(37)[0]
    assert episodes != sample(38)[0]
    assert audit["rng"]["draw_counts"] == dict.fromkeys(
        ("arrival", "allocation", "side", "price"), 50
    )
    for index, (rows, total) in enumerate(episodes):
        assert len(rows) == 50 and total["episode"] == index
        assert sum(r["terminal"] for r in rows) == 1
        assert (
            sum(total["dealers"][d]["fills"] for d in DEALERS)
            == total["market"]["volume"]
        )
        assert [r["step"] for r in rows] == list(range(50))
        assert all(r["is_fixture"] is False for r in rows)
    for d in DEALERS:
        assert total["dealers"][d]["profit"] == pytest.approx(
            audit["state_after"]["cash"][d], rel=0, abs=1e-10
        )


def test_sampled_cli_and_duplicate_attempt(tmp_path):
    cmd = [
        sys.executable,
        "scripts/run_experiment.py",
        "--config",
        "configs/base.json",
        "--output",
        str(tmp_path),
        "--seed",
        "9",
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    files = list(tmp_path.glob("01/*/metadata.json"))
    assert len(files) == 2
    for file in files:
        obj = json.loads(file.read_text())
        assert obj["environment_draws"] == 200
        assert obj["settings"]["master_seed"] == 9
        assert len(file.with_name("raw.jsonl").read_text().splitlines()) == 50
    duplicate = subprocess.run(cmd, cwd=ROOT, capture_output=True)
    assert duplicate.returncode != 0 and b"FileExistsError" in duplicate.stderr

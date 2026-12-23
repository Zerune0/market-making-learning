import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from demo_resume import compare, rollout  # noqa: E402
from run_experiment import ROOT, ForcedReplay


def test_all_pause_positions(tmp_path):
    records = compare(tmp_path)
    assert len(records) == 22
    for policy in ("fixed", "random"):
        assert {
            r["stop_after"]
            for r in records
            if r["mode"] == "base" and r["policy"] == policy
        } == {1, 25, 49, 50, 51, 99}
    assert all(
        r["continuous_sha256"] == r["resumed_sha256"] and r["summary_rows"] == 2
        for r in records
    )


def test_resume_completed_is_idempotent(tmp_path):
    path = tmp_path / "run.db"
    original = rollout(path, "random")
    assert rollout(path, "random", resume=True) == original
    with pytest.raises(FileExistsError):
        rollout(path, "random")
    with pytest.raises(FileNotFoundError):
        rollout(tmp_path / "absent.db", "fixed", resume=True)


@pytest.mark.parametrize("kind", ["state", "raw", "summary", "missing", "truncated"])
def test_corruption_fails_closed(tmp_path, kind):
    path = tmp_path / "run.db"
    rollout(path, "random", stop_after=4)
    if kind == "truncated":
        path.write_bytes(path.read_bytes()[:40])
    else:
        queries = {
            "state": "UPDATE restart SET body='{}'",
            "raw": "UPDATE history SET raw='{}' WHERE seq=1",
            "summary": "UPDATE history SET summary=NULL WHERE seq=3",
            "missing": "DELETE FROM history WHERE seq=2",
        }
        with closing(sqlite3.connect(path)) as db:
            db.execute(queries[kind])
            db.commit()
    with pytest.raises(ValueError, match="checkpoint|log"):
        rollout(path, "random", resume=True)


def test_incompatible_version_seed_or_policy(tmp_path):
    path = tmp_path / "run.db"
    rollout(path, "fixed", stop_after=2)
    for changes in (dict(source="other"), dict(seed=123), dict(case="random")):
        with pytest.raises(ValueError, match="Incompatible"):
            rollout(path, resume=True, **{"case": "fixed", **changes})
    assert rollout(path, "fixed", resume=True) == rollout(
        tmp_path / "fresh.db", "fixed"
    )


def test_uncommitted_rows_rollback(tmp_path):
    class Interrupted(ForcedReplay):
        def step(self, joint_action):
            if self.t == 2 and self.interrupt:
                raise RuntimeError("simulated stop")
            return super().step(joint_action)

    env = Interrupted()
    env.interrupt = False
    expected = rollout(tmp_path / "whole.db", "random", environment=env)
    path = tmp_path / "crash.db"
    env.interrupt = True
    rollout(path, "random", stop_after=1, environment=env)
    with pytest.raises(RuntimeError, match="simulated"):
        rollout(path, "random", resume=True, environment=env, every=3)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM history").fetchone() == (1,)
    env.interrupt = False
    assert rollout(path, "random", resume=True, environment=env) == expected


def test_sampled_multiple_pauses_and_incompatible_config(tmp_path):
    from qd2.env import load_config

    cfg = load_config(ROOT / "configs/base.json")
    path = tmp_path / "restarted.db"
    for step in (17, 25, 50, 68, 97):
        first = rollout(
            path, "random", resume=step != 17, stop_after=step, config=cfg, every=10
        )
        assert len(first) == step
    other = load_config(cfg)
    other["public_config"]["fee"] += 0.01
    with pytest.raises(ValueError, match="Incompatible"):
        rollout(path, "random", resume=True, config=other)
    whole = rollout(tmp_path / "full.db", "random", config=cfg)
    assert rollout(path, "random", resume=True, config=cfg) == whole
    assert rollout(path, "random", resume=True, config=cfg) == whole


def test_live_environment_snapshot_restores_cash_and_all_streams():
    import json

    from qd2.agents.base import DEALERS
    from qd2.env import MarketEnvironment, load_config
    from qd2.seeds import ENVIRONMENT

    cfg = load_config(ROOT / "configs/base.json")
    env = MarketEnvironment()
    env.reset(dict.fromkeys(ENVIRONMENT, 2), cfg)
    action = dict.fromkeys(DEALERS, 0)
    for _ in range(25):
        env.step(action)
    saved = json.loads(json.dumps(env.snapshot()))
    assert saved["draw_counts"] == dict.fromkeys(ENVIRONMENT, 25)
    expected = [env.step(action) for _ in range(25)]
    resumed = MarketEnvironment()
    resumed.reset(dict.fromkeys(ENVIRONMENT, 45), cfg)
    resumed.restore(saved)
    assert [resumed.step(action) for _ in range(25)] == expected
    assert env.snapshot() == resumed.snapshot()
    saved["draw_counts"]["allocation"] = 0
    with pytest.raises(ValueError, match="draw counts"):
        resumed.restore(saved)


def test_crash_before_first_commit_does_not_restart_silently(tmp_path):
    class Crash(ForcedReplay):
        def step(self, joint_action):
            if self.t == 1:
                raise RuntimeError("uncommitted")
            return super().step(joint_action)

    path = tmp_path / "empty.db"
    with pytest.raises(RuntimeError, match="uncommitted"):
        rollout(path, "random", environment=Crash(), every=10)
    with pytest.raises(ValueError, match="Missing or corrupt"):
        rollout(path, "random", resume=True)


def test_periodic_snapshot_recovers_uncommitted_sampled_events(tmp_path):
    from qd2.env import MarketEnvironment, load_config

    class Interrupt(MarketEnvironment):
        fail = True

        def step(self, actions):
            if self.fail and self._state["time_remaining"] == 22:
                raise RuntimeError("power loss")
            return super().step(actions)

    db_path = tmp_path / "random.db"
    cfg = load_config(ROOT / "configs/base.json")
    with pytest.raises(RuntimeError, match="power loss"):
        rollout(db_path, "random", environment=Interrupt(), config=cfg, every=10)
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT count(*) FROM history").fetchone() == (20,)
    env = Interrupt()
    env.fail = False
    resumed = rollout(db_path, "random", environment=env, config=cfg, resume=True)
    assert resumed == rollout(tmp_path / "reference.db", "random", config=cfg)

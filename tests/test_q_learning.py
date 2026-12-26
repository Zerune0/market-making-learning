import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from qd2.agents.base import DEALERS, state_key
from qd2.agents.q_learning import QLearningAgent
from qd2.scaffold import observations
from qd2.seeds import seed_bundle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from demo_q_learning import demo  # noqa: E402

D0, D1 = DEALERS
PUBLIC = json.loads((ROOT / "configs/debug.json").read_text())["public_config"]
CONFIG = {**PUBLIC, "gamma": 0.9}


def learner(*, start=0, end=0, policy=None, seed=7):
    agent = QLearningAgent(
        alpha=0.5,
        start=start,
        end=end,
        decay_decisions=2,
        allow_unapproved_fixture=True,
    )
    mode = "training" if policy is None else "frozen_evaluation"
    agent.reset(
        dealer_id=D0,
        public_config=CONFIG,
        seed_bundle=seed_bundle(seed, "test", mode, D0),
        mode=mode,
        checkpoint=policy,
    )
    return agent


def packet(h=2, action=4):
    obs = observations({D0: 0, D1: 0}, h)[D0]
    result = dict(
        observations=observations({D0: 0, D1: 0}, h - 1),
        rewards={D0: 1, D1: 100},
        terminal=h == 1,
        truncated=False,
        termination_reason="horizon" if h == 1 else None,
        feedback={"joint_action": {D0: action, D1: 0}},
    )
    return obs, result


@pytest.mark.parametrize("h,expected,target", [(2, 2.85, 3.7), (1, 1.5, 1.0)])
def test_one_entry_hand_examples(h, expected, target):
    agent = learner()
    obs, result = packet(h)
    s = state_key(obs)
    agent.q[s] = [2.0] * 9
    if h > 1:
        result["observations"][D0]["legal_action_ids"] = [0, 1]
        agent.q[(0, 0, 1)] = [3.0, -2.0] + [100.0] * 7
    wanted = deepcopy(agent.q)
    wanted[s][4] = expected
    agent.update(obs, 4, result)
    assert agent.q == wanted
    assert agent.last_update["target"] == target
    assert agent.visits[s] == [0] * 4 + [1] + [0] * 4
    assert agent.decisions == 1


@pytest.mark.parametrize(
    "fault",
    ["truncated", "fake_terminal", "wrong_time", "empty", "bad_reward", "terminal_ids"],
)
def test_bad_input_does_not_update(fault):
    agent = learner()
    obs, result = packet(1 if fault == "terminal_ids" else 2)
    if fault == "truncated":
        result["truncated"] = True
    if fault == "fake_terminal":
        result["terminal"] = True
    if fault == "wrong_time":
        result["observations"][D0]["time_remaining"] = 2
    if fault == "empty":
        result["observations"][D0]["legal_action_ids"] = []
    if fault == "bad_reward":
        result["rewards"][D0] = float("nan")
    if fault == "terminal_ids":
        result["observations"][D0]["legal_action_ids"] = [1]
    before = agent.snapshot()
    with pytest.raises(ValueError):
        agent.update(obs, 4, result)
    assert agent.snapshot() == before


@pytest.mark.parametrize("q", [-2, 2])
def test_exact_greedy_ties_and_boundary_aliases(q):
    agents = [learner(), learner()]
    obs = observations({D0: q, D1: 0}, 2)[D0]
    seq = []
    for agent in agents:
        agent.q[state_key(obs)] = [1.0] * 9
        seq.append([agent.act(obs) for _ in range(200)])
        assert not agent.last_exploration
    assert seq[0] == seq[1] and set(seq[0]) == set(range(9))
    obs["legal_action_ids"] = [1, 3]
    agents[0].q[state_key(obs)][0] = 100.0
    agents[0].q[state_key(obs)][3] = 2.0
    assert agents[0].act(obs) == 3
    with pytest.raises(RuntimeError):
        agents[0].act(observations({D0: 0, D1: 0}, 0)[D0])


def test_schedule_counts_updates_and_greedy_action_can_be_exploratory():
    agent = learner(start=1, end=0.1)
    obs, result = packet()
    obs["legal_action_ids"] = [4]
    for t, expected in enumerate((1, 0.55, 0.1, 0.1)):
        assert agent.act(obs) == 4
        assert agent.last_epsilon == pytest.approx(expected)
        if t == 0:
            assert agent.last_exploration
        agent.update(obs, 4, result)
    assert agent.decisions == 4


def test_evaluation_unseen_state_does_not_create_entries():
    agent = learner()
    obs, result = packet()
    agent.update(obs, 4, result)
    saved = agent.policy()
    frozen = learner(policy=saved)
    evaluation = packet(1)
    action = frozen.act(evaluation[0])
    evaluation[1]["feedback"]["joint_action"][D0] = action
    frozen.update(evaluation[0], action, evaluation[1])
    assert frozen.policy() == saved
    assert frozen.last_epsilon == 0 and not frozen.last_exploration
    assert frozen.last_update is None
    assert frozen.snapshot()["rng"] != agent.snapshot()["rng"]


def test_demo_q_checkpoint_and_frozen_logs(tmp_path):
    report = demo(tmp_path, fixture=True)
    assert report["training_updates"] == 24 and report["frozen_steps"] == 6
    assert report["restart_identical"] and report["policy_unchanged"]
    raw = [
        json.loads(line) for line in (tmp_path / "raw.jsonl").read_text().splitlines()
    ]
    assert len(raw) == 30 and all(r["is_fixture"] for r in raw)
    assert all(r["dealers"][D0]["q_update"] for r in raw[:24])
    assert all(r["dealers"][D0]["q_update"] is None for r in raw[24:])
    assert all(r["dealers"][D1]["action_id"] == 8 for r in raw)
    assert len((tmp_path / "summary.jsonl").read_text().splitlines()) == 10
    checkpoint = json.loads((tmp_path / "checkpoint.json").read_text())["checkpoint"]
    assert sum(sum(counts) for _, _, counts in checkpoint["policy"]["rows"]) == 24


def test_incompatible_saved_policy_and_corrupt_counts():
    policy = learner().policy()
    with pytest.raises(ValueError, match="Incompatible"):
        learner(start=0.5, policy=policy)
    policy["decisions"] = 2
    with pytest.raises(ValueError, match="visit totals"):
        learner(policy=policy)


@pytest.mark.parametrize("opponent", ["fixed_narrow", "fixed_wide", "random_legal"])
def test_sampled_history_reconstructs_checkpoint_and_frozen_greedy_play(
    tmp_path, opponent
):
    """Recompute all targets from observed transitions, without QLearningAgent."""
    report = demo(tmp_path, opponent=opponent)
    assert not report["fixture"] and report["restart_after_step"] == 175
    assert report["training_updates"] == 400 and report["frozen_steps"] == 100
    assert report["restart_identical"] and report["policy_unchanged"]
    assert (tmp_path / "training.db").stat().st_size > 0
    raw = [
        json.loads(line) for line in (tmp_path / "raw.jsonl").read_text().splitlines()
    ]
    assert len(raw) == 500
    table, counts, eval_counts = {}, {}, {}
    zero = [0.0] * 9
    for i, row in enumerate(raw):
        assert row["is_fixture"] is False
        d = row["dealers"][D0]
        rival = row["dealers"][D1]
        if opponent != "random_legal":
            assert rival["action_id"] == (0 if opponent == "fixed_narrow" else 8)
        assert rival["q_update"] is None
        s, action = tuple(d["state"]), d["action_id"]
        assert s[2] == 50 - (i % 50)
        key = (s, action)
        values = table.get(s, zero)
        assert action in d["legal_ids"]
        if not d["exploration_flag"]:
            assert values[action] == max(values[a] for a in d["legal_ids"])
        if i >= 400:
            assert row["mode"] == "frozen_evaluation"
            assert d["epsilon"] == 0 and not d["exploration_flag"]
            assert d["q_update"] is None
            assert d["visit_count_before"] == eval_counts.get(key, 0)
            eval_counts[key] = d["visit_count_after"]
            continue
        assert row["mode"] == "training"
        assert d["epsilon"] == pytest.approx(0.30 - 0.25 * min(i / 320, 1))
        assert d["visit_count_before"] == counts.get(key, 0)
        target = d["reward"]
        if row["terminal"]:
            assert s[2] == 1 and not d["next_legal_ids"]
        else:
            nxt = table.get(tuple(d["next_state"]), zero)
            target += 0.95 * max(nxt[a] for a in d["next_legal_ids"])
        old = values[action]
        new = old + 0.1 * (target - old)
        assert d["q_update"] == pytest.approx(
            dict(
                alpha=0.1,
                gamma=0.95,
                old_q=old,
                target=target,
                td_error=target - old,
                new_q=new,
            ),
            abs=1e-12,
            rel=0,
        )
        table.setdefault(s, zero.copy())[action] = new
        counts[key] = counts.get(key, 0) + 1
        assert d["visit_count_after"] == counts[key]

    saved = json.loads((tmp_path / "checkpoint.json").read_text())["checkpoint"]
    policy = saved["policy"]
    assert policy["decisions"] == 400
    assert len(policy["rows"]) == len(table) == report["training_states"]
    assert sum(eval_counts.values()) == 100
    for state, values, visits in policy["rows"]:
        assert values == pytest.approx(table[tuple(state)], abs=1e-12, rel=0)
        assert visits == [counts.get((tuple(state), a), 0) for a in range(9)]
    assert len(counts) == report["visited_pairs"]
    with pytest.raises(FileExistsError):
        demo(tmp_path, opponent=opponent)


def test_second_seat_uses_own_reward_and_keeps_boundary_aliases_separate():
    agent = learner()
    agent.reset(
        dealer_id=D1,
        public_config=CONFIG,
        seed_bundle=seed_bundle(8, "seat", "training", D1),
        mode="training",
    )
    obs = observations({D0: -1, D1: 2}, 1)[D1]
    _, result = packet(1)
    result["rewards"] = {D0: 1000, D1: -0.6}
    result["feedback"]["joint_action"][D1] = 3
    agent.update(obs, 3, result)
    assert agent.q == {(2, -1, 1): [0, 0, 0, -0.3, 0, 0, 0, 0, 0]}
    assert agent.last_update["target"] == -0.6
    assert agent.visits[(2, -1, 1)] == [0, 0, 0, 1, 0, 0, 0, 0, 0]


def test_resume_deserializes_streams_and_rejects_bad_state_atomically():
    agent = learner(start=1, end=0.5)
    obs, result = packet()
    action = agent.act(obs)
    result["feedback"]["joint_action"][D0] = action
    agent.update(obs, action, result)
    saved = json.loads(json.dumps(agent.snapshot()))
    other = learner(start=1, end=0.5, seed=123)
    before = other.snapshot()
    for fault in ("mode", "rng", "state", "value", "duplicate"):
        invalid = deepcopy(saved)
        if fault == "mode":
            invalid["mode"] = "frozen_evaluation"
        elif fault == "rng":
            invalid["rng"]["greedy_tie_break"][1] = [0]
        elif fault == "state":
            invalid["policy"]["rows"][0][0][2] = 0
        elif fault == "value":
            invalid["policy"]["rows"][0][1][0] = float("nan")
        else:
            invalid["policy"]["rows"] *= 2
        with pytest.raises(ValueError):
            other.restore(invalid)
        assert other.snapshot() == before
    other.restore(saved)
    assert agent.snapshot() == other.snapshot()
    assert [agent.act(obs) for _ in range(30)] == [other.act(obs) for _ in range(30)]


def test_detector_rejects_private_inputs_and_no_diagnostic_reaches_policy():
    agent = learner()
    assert "simulator_private" not in agent.policy()["public_config"]
    obs, result = packet()
    result["audit"] = {"oracle_value": 10}
    before = agent.snapshot()
    with pytest.raises(ValueError, match="audit data forbidden"):
        agent.update(obs, 4, result)
    assert agent.snapshot() == before
    with pytest.raises(ValueError, match="PublicConfig"):
        agent.reset(
            dealer_id=D0,
            public_config={**CONFIG, "simulator_private": {}},
            seed_bundle=seed_bundle(1, "private", "training", D0),
            mode="training",
        )


@pytest.mark.parametrize(
    "arg,invalid",
    [
        ("alpha", 0),
        ("start", 1.2),
        ("end", -0.1),
        ("end", 0.9),
        ("decay_decisions", True),
        ("decay_decisions", 0),
    ],
)
def test_invalid_learning_settings(arg, invalid):
    settings = dict(alpha=0.1, start=0.3, end=0.05, decay_decisions=40)
    settings[arg] = invalid
    with pytest.raises(ValueError):
        QLearningAgent(**settings)


def test_exploration_and_greedy_use_only_the_submitted_legal_ids():
    obs, _ = packet()
    obs["legal_action_ids"] = [7, 2]
    random_agent = learner(start=1, end=1)
    assert {random_agent.act(obs) for _ in range(40)} == {2, 7}
    assert random_agent.last_exploration
    greedy = learner()
    values = [100.0] * 9
    values[2], values[7] = 1, 1 + 1e-14
    greedy.q[state_key(obs)] = values
    assert {greedy.act(obs) for _ in range(40)} == {7}
    assert not greedy.last_exploration


def test_invalid_side_masks_and_duplicate_ids_fail_before_learning():
    agent = learner()
    obs, result = packet()
    before = agent.snapshot()
    obs["side_mask"]["ask"] = False
    with pytest.raises(ValueError, match="side mask"):
        agent.act(obs)
    obs["side_mask"]["ask"] = True
    result["observations"][D0]["legal_action_ids"] = [4, 4]
    with pytest.raises(ValueError, match="Duplicate"):
        agent.update(obs, 4, result)
    assert agent.snapshot() == before

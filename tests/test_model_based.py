"""P3-C2 checks for the estimated-transition model-based learner."""

import importlib.util
import inspect
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.agents.baselines import FixedAgent  # noqa: E402
from qd2.agents.model_based import (  # noqa: E402
    CANON,
    DRAFT_CONFIG,
    IS_CANON,
    NID,
    OUTCOMES,
    UPDATE_RECORD_KEYS,
    ModelBasedAgent,
    OpponentModel,
    backward,
    load_planner_config,
    marginal,
    outcome_tensor,
    reward_table,
    transition_rows,
)
from qd2.agents.q_learning import QLearningAgent  # noqa: E402
from qd2.checkpoint import open_journal  # noqa: E402
from qd2.env import MarketEnvironment  # noqa: E402
from qd2.models.fill import STATUS_REASONS, FillEstimator  # noqa: E402
from qd2.planning import solve  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402
from qd2.seeds import seed_bundle  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "demo_model_based", ROOT / "scripts/demo_model_based.py"
)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

BASE = json.loads((ROOT / "configs/base.json").read_text())
DEBUG = json.loads((ROOT / "configs/debug.json").read_text())
PUB = BASE["public_config"]
SEEDS = {"exploration_gate": 11, "exploratory_action": 22, "greedy_tie_break": 33}
VALIDATION = ROOT / "results/validation"


def random_state(seed, horizon=PUB["horizon"]):
    rng = np.random.default_rng(seed)
    fill = {
        "alpha": rng.uniform(-2, 2),
        "beta": rng.uniform(0.1, 3),
        "p_arrival": rng.uniform(0.05, 0.95),
        "p_buy": rng.uniform(0.05, 0.95),
    }
    model = OpponentModel(horizon)
    for _ in range(500):
        q1, q2 = rng.integers(-2, 3, size=2)
        model.observe(
            int(q1), int(q2), int(rng.integers(1, horizon + 1)), int(rng.integers(9))
        )
    return fill, model.tensor()


# ----------------------------------------------------------------- recursion
@pytest.mark.parametrize("envelope", [DEBUG, BASE])
@pytest.mark.parametrize("opponent", [0, 4, "uniform"])
def test_fitted_path_equals_known_model_given_true_inputs(envelope, opponent):
    H = envelope["public_config"]["horizon"]
    dist = np.full(NID, 1 / NID) if opponent == "uniform" else np.eye(NID)[opponent]
    _, Q = backward(
        envelope["public_config"],
        demo.true_fill(envelope),
        demo.opponent_tensor(dist, H),
    )
    ref = solve(envelope, opponent)
    for h in range(1, H + 1):
        for (i, j), row in ref["Q"][h].items():
            assert np.allclose(Q[h, i + 2, j + 2], row, rtol=0, atol=1e-12)


def test_last_step_is_expected_reward_with_one_liquidation_and_no_bootstrap():
    fill, pi = random_state(1)
    V, Q = backward(PUB, fill, pi)
    P = marginal(outcome_tensor(PUB, fill), pi[1])
    expected = np.einsum("ijko,iko->ijk", P, reward_table(PUB)[1])
    # aliases share the value of their effective id
    expected = np.take_along_axis(
        expected, np.broadcast_to(CANON[:, None, :], (5, 5, NID)), axis=2
    )
    assert np.allclose(Q[1], expected, atol=1e-12)
    assert np.all(V[0] == 0)
    # liquidation only at h = 1: at q = +2 no fill, the h=1 reward has -c*2 extra
    R = reward_table(PUB)
    c, lam = PUB["liquidation_cost"], PUB["inventory_penalty"]
    assert R[1, 4, 0, 4] == pytest.approx(-lam * 4 - c * 2)
    assert R[0, 4, 0, 4] == pytest.approx(-lam * 4)


# ----------------------------------------------------------------- transitions
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_row_normalizes_and_masks_hold_for_both_dealers(seed):
    fill, pi = random_state(seed)
    T = outcome_tensor(PUB, fill)
    for h in (1, 2, PUB["horizon"]):
        P = marginal(T, pi[h])
        assert np.allclose(P.sum(-1), 1, atol=1e-12) and np.all(P >= 0)
        assert not P[4, :, :, OUTCOMES.index("own_buys")].any()
        assert not P[0, :, :, OUTCOMES.index("own_sells")].any()
        assert not P[:, 4, :, OUTCOMES.index("rival_buys")].any()
        assert not P[:, 0, :, OUTCOMES.index("rival_sells")].any()
        for r in transition_rows(PUB, fill, pi, h):
            assert math.isclose(sum(r["next"].values()), 1, abs_tol=1e-12)


def test_aliases_have_identical_rows_and_values():
    fill, pi = random_state(4)
    P = marginal(outcome_tensor(PUB, fill), pi[3])
    _, Q = backward(PUB, fill, pi)
    for i in (0, 4):  # own inventory at a bound
        for a in range(NID):
            assert np.array_equal(P[i, :, a], P[i, :, CANON[i, a]])
            assert np.array_equal(Q[:, i, :, a], Q[:, i, :, CANON[i, a]])


# ----------------------------------------------------------------- opponent model
def test_opponent_model_pools_sparse_cells_and_respects_rival_masks():
    model = OpponentModel(horizon=5)
    for _ in range(40):
        model.observe(0, 0, 5, 0)  # rival always id 0 at (0,0,h=5)
    pi = model.tensor()
    assert np.allclose(pi.sum(-1), 1)
    assert pi[5, 2, 2, 0] > 0.97  # seen cell: data dominate
    assert pi[3, 2, 2, 0] > 0.9  # unseen time, same inventories: pooled over time
    assert pi[3, 0, 2, 0] > 0.5  # unseen own inventory: pooled toward rival-q level
    for j in (0, 4):  # rival at a bound: only its effective ids carry mass
        assert np.all(pi[:, :, j][..., ~IS_CANON[j]] == 0)
    assert np.allclose(OpponentModel(5).tensor()[1, 2, 2], 1 / 9)  # no data: uniform
    model.decay()
    assert model.N[5, 2, 2, 0] == pytest.approx(40 * 0.99)


def test_opponent_counts_use_effective_ids():
    model = OpponentModel(horizon=2)
    model.observe(0, 2, 1, 5)  # rival at +2: bid disabled, id 5 acts like id 2
    assert model.N[1, 2, 4, 2] == 1 and model.N[1, 2, 4, 5] == 0


# ----------------------------------------------------------------- agent
def new_agent(**kw):
    agent = ModelBasedAgent(start=0.3, end=0.05, decay_decisions=40, **kw)
    agent.reset(
        dealer_id="dealer_0", public_config=PUB, seed_bundle=SEEDS, mode="training"
    )
    return agent


def test_exploration_matches_q_learner_draw_for_draw():
    m = new_agent()
    q = QLearningAgent(alpha=0.1, start=0.3, end=0.05, decay_decisions=40)
    q.reset(dealer_id="dealer_0", public_config=PUB, seed_bundle=SEEDS, mode="training")
    rng, explored = random.Random(5), 0
    for t in range(300):
        qi = rng.randint(-2, 2)
        obs = {
            "dealer_id": "dealer_0",
            "q_self_inventory": qi,
            "q_opponent_inventory": rng.randint(-2, 2),
            "time_remaining": rng.randint(1, PUB["horizon"]),
            "reference_price": 100.0,
            "side_mask": {"bid": qi < 2, "ask": qi > -2},
            "legal_action_ids": list(range(NID)),
        }
        m.decisions = q.decisions = t
        am, aq = m.act(obs), q.act(obs)
        assert m.last_epsilon == q.last_epsilon
        assert m.last_exploration == q.last_exploration
        if m.last_exploration:
            assert am == aq
            explored += 1
    assert explored > 10


def test_cache_key_covers_opponent_changes_not_just_own_inventory():
    agent = new_agent()
    agent._plan()
    first = agent.replans
    agent._plan()
    assert agent.replans == first  # same inputs: reuse
    agent.opponent.observe(-2, 2, 7, 8)  # a state far from any own-inventory change
    agent._plan()
    assert agent.replans == first + 1  # opponent model moved: rebuilt
    agent.fills.n_periods += 1  # arrival estimate moves
    agent.fills.decisions += 1
    agent._plan()
    assert agent.replans == first + 2


def test_learner_completes_episodes_with_estimated_parameters_only():
    agent = ModelBasedAgent(start=0.3, end=0.05, decay_decisions=200)
    out = list(
        run_episodes(
            MarketEnvironment(),
            {"dealer_0": agent, "dealer_1": FixedAgent(0)},
            BASE,
            run_id="p3c2-test",
            master_seed=7,
            episodes=4,
        )
    )
    assert len(out) == 4 and all(len(rows) == PUB["horizon"] for rows, _ in out)
    assert agent.decisions == 4 * PUB["horizon"]
    assert agent.fills.status["reason"] in ("accepted", "too_few_observations")
    source = (ROOT / "src/qd2/agents/model_based.py").read_text(encoding="utf-8")
    for banned in ("simulator_private", "qd2.env", "audit_only", "qd2.seeds"):
        assert banned not in source


def test_update_rejects_feedback_that_does_not_match_the_observation():
    agent = ModelBasedAgent(start=0.0, end=0.0, decay_decisions=1)
    agent.reset(
        dealer_id="dealer_0", public_config=PUB, seed_bundle=SEEDS, mode="training"
    )
    env = MarketEnvironment()
    seeds = seed_bundle(7, "p3c2-mismatch", "training", "environment", episode=0)
    o = env.reset(seed=seeds, config=BASE)["dealer_0"]
    result = env.step({"dealer_0": agent.act(o), "dealer_1": 4})
    bad = json.loads(json.dumps(o))
    bad["q_opponent_inventory"] = 1  # feedback says the rival was at 0
    before = agent.decisions
    with pytest.raises(ValueError):
        agent.update(bad, result["feedback"]["joint_action"]["dealer_0"], result)
    assert agent.decisions == before


# ----------------------------------------------------------------- checkpoints
def trained(episodes=3):
    agent = ModelBasedAgent(start=0.3, end=0.05, decay_decisions=100)
    list(
        run_episodes(
            MarketEnvironment(),
            {"dealer_0": agent, "dealer_1": FixedAgent(0)},
            BASE,
            run_id="p3c2-ckpt",
            master_seed=3,
            episodes=episodes,
        )
    )
    return agent


def test_frozen_evaluation_uses_saved_model_and_never_learns():
    agent = trained()
    saved = agent.model_state()
    frozen = ModelBasedAgent(start=0.3, end=0.05, decay_decisions=100)
    list(
        run_episodes(
            MarketEnvironment(),
            {"dealer_0": frozen, "dealer_1": FixedAgent(0)},
            BASE,
            run_id="p3c2-frozen-test",
            master_seed=9,
            episodes=2,
            frozen={"dealer_0": saved, "dealer_1": None},
        )
    )
    assert json.dumps(frozen.model_state(), sort_keys=True) == json.dumps(
        saved, sort_keys=True
    )
    assert np.allclose(frozen.Q, agent.Q)


def test_snapshot_round_trip_and_rejection_without_change():
    agent = trained()
    state = json.loads(json.dumps(agent.snapshot(), allow_nan=False))
    copy_ = new_agent(K_fit=25)
    copy_.start, copy_.end, copy_.decay = 0.3, 0.05, 100
    copy_.restore(state)
    assert np.allclose(copy_.Q, agent.Q)

    other = ModelBasedAgent(start=0.3, end=0.05, decay_decisions=100)
    other.reset(
        dealer_id="dealer_1", public_config=PUB, seed_bundle=SEEDS, mode="training"
    )
    before = json.dumps(other.model_state(), sort_keys=True)
    with pytest.raises(ValueError):
        other.restore(state)  # another dealer's checkpoint
    assert json.dumps(other.model_state(), sort_keys=True) == before

    changed = new_agent()  # different decay -> different settings
    before = json.dumps(changed.model_state(), sort_keys=True)
    with pytest.raises(ValueError):
        changed.restore(state)
    assert json.dumps(changed.model_state(), sort_keys=True) == before


# ----------------------------------------------------------------- review fixes
# A's P3-A2 findings F1-F5 (PR #109) and B's P3-C2 review, one test each or more.
def play(agent, *, master_seed=37, episodes=1, journal=None, run_id="resume"):
    rows = []
    for episode, _ in run_episodes(
        MarketEnvironment(),
        {"dealer_0": agent, "dealer_1": FixedAgent(0)},
        BASE,
        run_id=run_id,
        master_seed=master_seed,
        episodes=episodes,
        journal=journal,
    ):
        rows += episode
    return json.loads(json.dumps(rows, allow_nan=False))


def schedule_agent(**kw):
    return ModelBasedAgent(start=0.3, end=0.05, decay_decisions=80, **kw)


def everything(agent):
    """All live state a failed restore must leave alone."""
    return json.dumps(
        {
            "snapshot": agent.snapshot(),
            "last_update": agent.last_update,
            "Q": agent.Q.tolist(),
            "key": list(agent._key),
        },
        sort_keys=True,
    )


@pytest.mark.parametrize(
    ("seed", "stop", "episodes"),
    [(37, 1, 1), (37, 2, 2), (8, 5, 2), (3, 49, 2), (3, 50, 2), (11, 61, 2)],
)
def test_resume_mid_episode_matches_an_uninterrupted_run(
    tmp_path, seed, stop, episodes
):
    # F1: seed 37 stopped after step 1 used to submit 8 instead of 5 at (-1,0,48).
    full = play(schedule_agent(), master_seed=seed, episodes=episodes)
    path = tmp_path / "run.db"
    with open_journal(path, source="p3c2", stop_after=stop) as db:
        play(schedule_agent(), master_seed=seed, episodes=episodes, journal=db)
    with open_journal(path, source="p3c2", resume=True) as db:
        play(schedule_agent(), master_seed=seed, episodes=episodes, journal=db)
        resumed = [row for row, _ in db.history()]
    assert resumed == full  # actions and update records, every row


def test_checkpoint_rebuilds_the_active_plan_not_a_fresh_one():
    agent = new_agent(K_fit=1000)  # no refit inside the episode
    rows = play(agent, master_seed=37)
    assert rows  # inputs drift after the last plan only between refits:
    agent.opponent.observe(0, 0, 10, 4)
    agent.fills.n_periods += 3
    agent.fills.decisions += 3
    agent.decisions += 3
    state = json.loads(json.dumps(agent.snapshot(), allow_nan=False))
    copy_ = new_agent(K_fit=1000)
    copy_.restore(state)
    assert np.array_equal(copy_.Q, agent.Q) and copy_._key == agent._key
    assert copy_.replans == agent.replans
    copy_._plan()  # the live (newer) inputs give a different plan
    assert copy_._key != agent._key


def test_first_plan_uses_the_prior_even_when_the_first_action_explores():
    # F4: with epsilon 1 every action explores; the plan must still come from
    # the prior at reset and change only at a refit or the episode end.
    agent = ModelBasedAgent(start=1.0, end=1.0, decay_decisions=1, K_fit=1000)
    agent.reset(
        dealer_id="dealer_0", public_config=PUB, seed_bundle=SEEDS, mode="training"
    )
    prior = agent.fills.prior
    assert agent.replans == 1 and agent.Q is not None
    assert agent._plan_inputs["fill"]["alpha"] == prior[0]
    assert agent._plan_inputs["fill"]["beta"] == prior[1]
    assert agent._plan_inputs["fill"]["p_arrival"] == 0.5
    assert not agent._plan_inputs["opponent_counts"].any()
    rows = play(agent, master_seed=8)
    versions = [r["dealers"]["dealer_0"]["q_update"]["plan_version"] for r in rows]
    assert versions[:-1] == [1] * (len(rows) - 1) and versions[-1] == 2


PUBLIC_CHANGES = {
    "gamma": 0.5,
    "fee": 0.5,
    "inventory_penalty": 0.5,
    "liquidation_cost": 1.0,
    "offsets": [1, 2, 4],
}


@pytest.mark.parametrize("field", sorted(PUBLIC_CHANGES))
def test_saved_model_refuses_other_public_settings(field):
    # F2: the Q-learner already refuses these; so must the model learner.
    agent = schedule_agent()
    play(agent)
    saved = json.loads(json.dumps(agent.model_state()))
    frozen = schedule_agent()
    with pytest.raises(ValueError, match="public configuration"):
        frozen.reset(
            dealer_id="dealer_0",
            public_config={**PUB, field: PUBLIC_CHANGES[field]},
            seed_bundle=SEEDS,
            mode="frozen_evaluation",
            checkpoint=saved,
        )
    # Unchanged settings still load.
    frozen.reset(
        dealer_id="dealer_0",
        public_config=PUB,
        seed_bundle=SEEDS,
        mode="frozen_evaluation",
        checkpoint=saved,
    )
    assert np.array_equal(frozen.Q, agent.Q)


def _broken_snapshots(state):
    """(name, checkpoint) pairs that must each be refused without any change."""

    def edit(fn):
        s = json.loads(json.dumps(state))
        fn(s)
        return s

    yield "missing rng stream", edit(lambda s: s["rng"].pop("exploration_gate"))
    yield (
        "malformed rng state",
        edit(lambda s: s["rng"].__setitem__("greedy_tie_break", [3, [1, 2], None])),
    )
    yield "rng not a list", edit(lambda s: s["rng"].__setitem__("greedy_tie_break", 5))
    yield "wrong phase", edit(lambda s: s.__setitem__("mode", "frozen_evaluation"))
    yield "unknown snapshot key", edit(lambda s: s.__setitem__("extra", 1))
    yield "unknown model key", edit(lambda s: s["model"].__setitem__("extra", 1))
    yield (
        "other public config",
        edit(lambda s: s["model"]["public_config"].__setitem__("fee", 0.5)),
    )
    yield (
        "negative opponent count",
        edit(lambda s: s["model"]["opponent_counts"][3][2][2].__setitem__(0, -1.0)),
    )
    yield (
        "opponent counts wrong shape",
        edit(lambda s: s["model"].__setitem__("opponent_counts", [[0.0]])),
    )
    yield (
        "plan counts wrong shape",
        edit(lambda s: s["model"]["plan_inputs"].__setitem__("opponent_counts", [0.0])),
    )
    yield (
        "plan fill out of range",
        edit(lambda s: s["model"]["plan_inputs"]["fill"].__setitem__("p_arrival", 1.5)),
    )
    yield (
        "plan fill missing",
        edit(lambda s: s["model"]["plan_inputs"]["fill"].pop("p_buy")),
    )
    yield (
        "decisions disagree",
        edit(
            lambda s: s["model"].__setitem__("decisions", s["model"]["decisions"] + 1)
        ),
    )
    yield "bad plan count", edit(lambda s: s["model"].__setitem__("replans", 0))
    yield (
        "fill checkpoint corrupt",
        edit(lambda s: s["model"]["fills"].__setitem__("schema", "x")),
    )
    yield "not a dict", [1, 2]


def test_rejected_checkpoints_change_nothing():
    # F3 and B's item 2: validate everything before replacing any live state.
    trained_ = schedule_agent()
    play(trained_)
    state = json.loads(json.dumps(trained_.snapshot(), allow_nan=False))
    target = schedule_agent()
    target.reset(
        dealer_id="dealer_0", public_config=PUB, seed_bundle=SEEDS, mode="training"
    )
    before = everything(target)
    refused = 0
    for name, broken in _broken_snapshots(state):
        with pytest.raises(ValueError):
            target.restore(broken)
        assert everything(target) == before, name
        refused += 1
    assert refused == 16 and target.decisions == 0
    target.restore(state)  # the intact checkpoint still loads
    assert target.decisions == trained_.decisions


def test_frozen_agent_refuses_a_different_policy_but_accepts_its_own():
    # B: a training snapshot could replace a frozen policy.
    first, second = schedule_agent(), schedule_agent()
    play(first, master_seed=37)
    play(second, master_seed=38)
    frozen = schedule_agent()
    frozen.reset(
        dealer_id="dealer_0",
        public_config=PUB,
        seed_bundle=SEEDS,
        mode="frozen_evaluation",
        checkpoint=json.loads(json.dumps(first.model_state())),
    )
    other = {**second.snapshot(), "mode": "frozen_evaluation"}
    before = everything(frozen)
    with pytest.raises(ValueError, match="frozen policy"):
        frozen.restore(json.loads(json.dumps(other)))
    assert everything(frozen) == before
    with pytest.raises(ValueError, match="phase"):
        frozen.restore(json.loads(json.dumps(second.snapshot())))  # training phase
    assert everything(frozen) == before
    own = json.loads(json.dumps(frozen.snapshot()))
    frozen.restore(own)
    assert everything(frozen) == before


def test_settings_survive_a_json_round_trip():
    # B's item 3: a tuple such as beta_bounds must not break a saved model.
    settings = {"beta_bounds": (0.05, 10.0), "prior": (0.0, 0.3)}
    agent = schedule_agent(estimator=settings)
    play(agent)
    saved = json.loads(json.dumps(agent.snapshot(), allow_nan=False))
    again = schedule_agent(estimator=settings)
    again.reset(
        dealer_id="dealer_0", public_config=PUB, seed_bundle=SEEDS, mode="training"
    )
    again.restore(saved)
    frozen = schedule_agent(estimator=settings)
    frozen.reset(
        dealer_id="dealer_0",
        public_config=PUB,
        seed_bundle=SEEDS,
        mode="frozen_evaluation",
        checkpoint=saved["model"],
    )
    assert np.array_equal(frozen.Q, agent.Q) and np.array_equal(again.Q, agent.Q)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"estimator": {"K_fit": 10}},  # K_fit belongs to the agent
        {"estimator": {"lam_reg": 0.01, "typo": 1}},
        {"kappa": 0.0},
        {"zeta": 1.5},
        {"kappa": float("nan")},
    ],
)
def test_constructor_refuses_unknown_or_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        schedule_agent(**kwargs)


def test_draft_config_loads_and_matches_the_defaults():
    with pytest.raises(ValueError, match="draft"):
        load_planner_config()
    cfg = load_planner_config(allow_draft=True)
    assert cfg == {
        "kappa": 0.5,
        "zeta": 0.99,
        "K_fit": 25,
        "estimator": {
            "lam_reg": 0.01,
            "N_min": 20,
            "beta_bounds": [0.05, 10.0],
            "intercept_max": 5.0,
            "estimate_side_share": True,
        },
    }
    # Each applied value equals the FillEstimator / agent default.
    defaults = inspect.signature(FillEstimator).parameters
    for k, v in cfg["estimator"].items():
        assert (
            list(v) == list(defaults[k].default)
            if k == "beta_bounds"
            else (v == defaults[k].default)
        ), k
    agent = ModelBasedAgent.from_config(
        allow_draft=True, start=0.3, end=0.05, decay_decisions=80
    )
    assert agent.kappa == 0.5 and agent.zeta == 0.99 and agent.K_fit == 25


def test_config_constants_are_the_ones_the_estimator_uses():
    # Fixed values the loader requires must match qd2.models.fill.
    import qd2.models.fill as fill_module

    solver = json.loads(DRAFT_CONFIG.read_text())["estimator"]["solver"]
    assert (
        inspect.signature(fill_module.fit_mnl).parameters["max_iter"].default
        == solver["max_iterations"]
    )
    source = inspect.getsource(fill_module._newton)
    assert f"< {solver['gradient_tolerance']:.0e}".replace("e-0", "e-") in source
    assert f"< {solver['accept_gradient_tolerance']:.0e}".replace("e-0", "e-") in source
    assert f"t > {solver['min_step']:.0e}".replace("e-0", "e-") in source


def _config_edit(tmp_path, fn):
    data = json.loads(DRAFT_CONFIG.read_text())
    fn(data)
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize(
    ("name", "edit"),
    [
        ("unknown top key", lambda d: d.__setitem__("kapa", 0.5)),
        ("unknown estimator key", lambda d: d["estimator"].__setitem__("lamreg", 1)),
        ("unknown solver key", lambda d: d["estimator"]["solver"].__setitem__("x", 1)),
        ("missing key", lambda d: d["opponent_model"].pop("zeta")),
        (
            "fixed value changed",
            lambda d: d["estimator"]["solver"].__setitem__("max_iterations", 60),
        ),
        (
            "ladder changed",
            lambda d: d["estimator"].__setitem__(
                "fallback_ladder", ["accepted_fit", "prior"]
            ),
        ),
        ("type changed", lambda d: d.__setitem__("approved_for_integration", "no")),
        ("diagnostic not logged", lambda d: d["diagnostics_logged"].append("x_hat")),
    ],
)
def test_config_loader_refuses_unknown_missing_or_changed_keys(tmp_path, name, edit):
    with pytest.raises(ValueError):
        load_planner_config(_config_edit(tmp_path, edit), allow_draft=True)


def test_every_training_row_logs_a_model_update_record():
    # F5 and B's item 4: per-step record in B's runner log.
    agent = schedule_agent()
    rows = play(agent, master_seed=37, episodes=2)
    records = [r["dealers"]["dealer_0"]["q_update"] for r in rows]
    assert all(set(rec) == set(UPDATE_RECORD_KEYS) for rec in records)
    draft = json.loads(DRAFT_CONFIG.read_text())["diagnostics_logged"]
    assert set(draft) <= set(UPDATE_RECORD_KEYS)
    versions = [rec["plan_version"] for rec in records]
    assert versions == sorted(versions) and versions[0] >= 1
    previous = 1
    for rec, row in zip(records, rows):
        assert rec["replanned"] == (rec["plan_version"] != previous)
        assert rec["replanned"] == (rec["refit"] or row["terminal"])
        assert rec["fallback_active"] == (rec["fallback_rung"] != 0)
        assert rec["fit_reason"] in STATUS_REASONS + ("no_fit_yet",)
        previous = rec["plan_version"]
    assert any(rec["refit"] for rec in records)
    assert records[-1]["plan_fill"] == agent._plan_inputs["fill"]
    # Frozen evaluation logs no update.
    frozen = schedule_agent()
    played = []
    for episode, _ in run_episodes(
        MarketEnvironment(),
        {"dealer_0": frozen, "dealer_1": FixedAgent(0)},
        BASE,
        run_id="frozen",
        master_seed=5,
        frozen={"dealer_0": agent.model_state(), "dealer_1": None},
    ):
        played += episode
    assert all(r["dealers"]["dealer_0"]["q_update"] is None for r in played)


# ----------------------------------------------------------------- evidence
def test_saved_evidence_reproduces(tmp_path):
    demo.main(["--output-dir", str(tmp_path)])
    for name in (
        "model_based_demo.json",
        "known_vs_estimated_values.csv",
        "transition_normalization.csv",
    ):
        assert (tmp_path / name).read_bytes().replace(b"\r\n", b"\n") == (
            VALIDATION / name
        ).read_bytes().replace(b"\r\n", b"\n")


def test_saved_evidence_claims():
    d = json.loads((VALIDATION / "model_based_demo.json").read_text())
    p1 = d["part1_planning_path_vs_known_model"]
    assert len(p1) == 6 and all(r["passed"] and r["tolerance"] <= 1e-12 for r in p1)
    runs = d["part2_learning_runs"]
    losses = [r["max_planning_loss_all_states"] for r in runs]
    assert losses == sorted(losses, reverse=True) and losses[-1] < 0.01
    assert all(r["fit_status"] == "accepted" for r in runs)
    assert d["part3_short_case_bellman"]["matches"] is True
    p5 = d["part5_transition_normalization"]
    assert p5["rows_checked"] == 50 * 25 * 9
    assert p5["all_row_sums_within_tolerance"] is True and p5["tolerance"] <= 1e-12
    assert (
        d["part5_transition_normalization"]["masked_outcomes_with_positive_probability"]
        == 0
    )
    p6 = d["part6_frozen_and_exploration"]
    assert p6["frozen_model_unchanged_after_play"] is True
    parity = p6["exploration_parity_with_q_learner"]
    assert parity["identical_epsilon_gate_and_random_action"] == parity["decisions"]


def test_a_integration_audit_passes(tmp_path):
    out = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/check_agent_integration.py"),
            "--agent",
            "qd2.agents.model_based:ModelBasedAgent",
            "--agent-kwargs",
            '{"start": 0.1, "end": 0.01, "decay_decisions": 1000}',
            "--output",
            str(tmp_path / "audit"),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "42 passed, 0 failed" in out.stdout

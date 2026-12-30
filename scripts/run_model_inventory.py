"""P3-C3: end-to-end estimated-model inventory runs, fallbacks and oracle gaps.

    python scripts/run_model_inventory.py                 # all evidence (~1-2 min)
    python scripts/run_model_inventory.py --only-costs    # timing only

Everything runs through B's common runner on A's simulator with A's P3-A1 fixed
opponents. The learner sees only ``public_config`` and A2 step results. The
true law and the known-model oracle (P2-C3) are used afterwards, only to score
the learner, never inside it.

Writes to ``results/validation`` (or ``--output-dir``):

- ``model_inventory_gap.csv``: one row per horizon, opponent, seed and training
  length. Oracle value, value of planning with estimated fills, value of the
  learner's own plan, its believed value, realized frozen and training returns,
  and each gap separately, plus fill and opponent prediction errors.
- ``model_fit_log.csv``: every refit (main runs and fallback cases): reason,
  fallback rung, parameters, data counts and whether the plan was rebuilt.
- ``model_inventory_fallbacks.csv``: each fallback case with its expected and
  observed behavior and invocation counts, plus final counts for every main run.
- ``model_inventory_summary.json``: settings, checks and aggregates.
- ``model_component_costs.json``: fitting, planning and lookup times for B. These
  depend on the machine, so they are not part of the reproducibility test.

The A3 debug config is a fixed three-step replay that accepts only its scripted
actions, and B's runner admits only approved stochastic configs. The short runs
therefore use the approved base law with the horizon set to 3, built the same
way as A's P3-A1 scenarios (only the start state and horizon change).
"""

import argparse
import copy
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import check_agent_integration as p3a1  # noqa: E402
import demo_model_based as demo  # noqa: E402

import qd2.models.fill as fill_module  # noqa: E402
from qd2.agents.baselines import FixedAgent, RandomLegalAgent  # noqa: E402
from qd2.agents.model_based import (  # noqa: E402
    CANON,
    IS_CANON,
    NID,
    ModelBasedAgent,
    backward,
    load_planner_config,
    outcome_tensor,
)
from qd2.env import MarketEnvironment  # noqa: E402
from qd2.oracle import Oracle  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402

OUT = ROOT / "results/validation"
BASE = json.loads((ROOT / "configs/base.json").read_text(encoding="utf-8"))
FIXTURE = json.loads((ROOT / "fixtures/fixed_opponents.json").read_text("utf-8"))
SEEDS = (2026122901, 2026122902, 2026122903)
OPPONENTS = ("fixed_narrow", "fixed_wide", "random_legal")
# Training lengths per horizon: about 250, 1,000 and 4,000 decisions each.
CHECKPOINTS = {3: (80, 320, 1280), 50: (5, 20, 80)}
EVAL_EPISODES = {3: 400, 50: 100}
SCHEDULE = {"start": 0.3, "end": 0.05}  # protocol high-epsilon candidate
LEARNER, RIVAL = "dealer_0", "dealer_1"
TOL = 1e-12


def r6(x):
    return None if x is None else round(float(x), 6)


# ------------------------------------------------------------------- settings
def short_config(horizon):
    """Approved base law with another horizon, as in A's P3-A1 scenario configs."""
    config = copy.deepcopy(BASE)
    config["public_config"]["horizon"] = horizon
    if horizon != BASE["public_config"]["horizon"]:
        config["config_id"] = f"p3-c3-base-law-h{horizon}"
        config["status"] = "integration_diagnostic_only"
    return config


def opponent(name):
    spec = FIXTURE["opponents"][name]
    if spec["policy"] == "FixedAgent":
        return FixedAgent(**spec["arguments"])
    return RandomLegalAgent(**spec["arguments"])


def opponent_dist(name):
    oracle_opponent = FIXTURE["opponents"][name]["oracle_opponent"]
    if oracle_opponent == "uniform":
        return np.full(NID, 1 / NID)
    return np.eye(NID)[oracle_opponent]


def new_learner(total_decisions, **overrides):
    settings = {**load_planner_config(allow_draft=True), **overrides}
    decay = max(1, math.floor(0.8 * total_decisions))
    return ModelBasedAgent(**settings, **SCHEDULE, decay_decisions=decay)


# ------------------------------------------------------------------ fit log
FIT_FIELDS = (
    "case",
    "horizon",
    "opponent",
    "seed",
    "episode",
    "step",
    "decision",
    "terminal",
    "fit_reason",
    "fallback_rung",
    "fill_intercept_hat",
    "fill_sensitivity_hat",
    "p_arr_hat",
    "rho_hat",
    "n_fit_obs",
    "distinct_active_offsets",
    "replanned",
    "plan_version",
)


def fit_rows(rows, case, horizon, opp, seed, decision0):
    out = []
    for i, row in enumerate(rows):
        rec = row["dealers"][LEARNER]["q_update"]
        if rec is None or not rec["refit"]:
            continue
        out.append(
            {
                "case": case,
                "horizon": horizon,
                "opponent": opp,
                "seed": seed,
                "episode": row["episode"],
                "step": row["step"],
                "decision": decision0 + i + 1,
                "terminal": row["terminal"],
                "fit_reason": rec["fit_reason"],
                "fallback_rung": rec["fallback_rung"],
                "fill_intercept_hat": r6(rec["fill_intercept_hat"]),
                "fill_sensitivity_hat": r6(rec["fill_sensitivity_hat"]),
                "p_arr_hat": r6(rec["p_arr_hat"]),
                "rho_hat": r6(rec["rho_hat"]),
                "n_fit_obs": rec["n_fit_obs"],
                "distinct_active_offsets": " ".join(
                    map(str, rec["distinct_active_offsets"])
                ),
                "replanned": rec["replanned"],
                "plan_version": rec["plan_version"],
            }
        )
    return out


# --------------------------------------------------------------- gap scoring
def score(agent, config, opp, oracle):
    """Oracle, estimated-fill and learner values at the flat start state."""
    pub = config["public_config"]
    H = pub["horizon"]
    truth = demo.true_fill(config)
    pi_true = demo.opponent_tensor(opponent_dist(opp), H)
    plan = agent._plan_inputs
    fill_hat = plan["fill"]
    # Plan with the learner's estimated fills but the true opponent.
    _, Q_fill = backward(pub, fill_hat, pi_true)
    V_fill = demo.evaluate(pub, truth, pi_true, Q_fill)
    V_agent = demo.evaluate(pub, truth, pi_true, agent.Q)
    pi_hat = agent.opponent.tensor(plan["opponent_counts"])
    T_hat, T_true = outcome_tensor(pub, fill_hat), outcome_tensor(pub, truth)
    s = (H, 2, 2)
    v_star = oracle.value(0, 0, H)
    return {
        "V_star_oracle": v_star,
        "V_estimated_fills_true_opponent": V_fill[s],
        "V_learner_policy": V_agent[s],
        "V_believed": agent.V[s],
        "fill_estimation_loss": v_star - V_fill[s],
        "opponent_model_loss": V_fill[s] - V_agent[s],
        "planning_loss": v_star - V_agent[s],
        "prediction_gap": agent.V[s] - V_agent[s],
        "alpha_error": fill_hat["alpha"] - truth["alpha"],
        "beta_error": fill_hat["beta"] - truth["beta"],
        "p_arrival_error": fill_hat["p_arrival"] - truth["p_arrival"],
        "rho_error": fill_hat["p_buy"] - truth["p_buy"],
        # The fill model's logit at offset d is alpha - beta * d. With few
        # distinct quotes only some of these are pinned down by the data.
        **{
            f"logit_error_offset_{d}": (fill_hat["alpha"] - truth["alpha"])
            - (fill_hat["beta"] - truth["beta"]) * d
            for d in pub["offsets"]
        },
        "max_abs_outcome_probability_error": float(np.abs(T_hat - T_true).max()),
        "opponent_tv_at_start": 0.5 * float(np.abs(pi_hat[s] - pi_true[s]).sum()),
        "max_planning_loss_all_states": max(
            float((oracle_V(oracle, H)[h] - V_agent[h]).max()) for h in range(1, H + 1)
        ),
    }


def oracle_V(oracle, H):
    V = np.zeros((H + 1, 5, 5))
    for h in range(1, H + 1):
        for i in range(-2, 3):
            for j in range(-2, 3):
                V[h, i + 2, j + 2] = oracle.value(i, j, h)
    return V


def frozen_returns(agent, config, opp, seed, episodes):
    frozen = ModelBasedAgent(**_settings_of(agent))
    returns = [
        s["dealers"][LEARNER]["discounted_return"]
        for _, s in run_episodes(
            MarketEnvironment(),
            {LEARNER: frozen, RIVAL: opponent(opp)},
            config,
            run_id=f"p3c3-frozen-h{config['public_config']['horizon']}-{opp}",
            master_seed=seed,
            episodes=episodes,
            frozen={LEARNER: agent.model_state(), RIVAL: None},
        )
    ]
    unchanged = frozen.model_state() == agent.model_state()
    return returns, unchanged


def _settings_of(agent):
    s = agent.policy_settings()
    return {
        "start": s["start"],
        "end": s["end"],
        "decay_decisions": s["decay_decisions"],
        "kappa": s["kappa"],
        "zeta": s["zeta"],
        "K_fit": s["K_fit"],
        "estimator": s["estimator"],
    }


# ------------------------------------------------------------- main runs
def main_runs():
    gap_rows, fits, finals, checks = [], [], [], Counter()
    for H, points in CHECKPOINTS.items():
        config = short_config(H)
        for opp in OPPONENTS:
            oracle = Oracle(config, FIXTURE["opponents"][opp]["oracle_opponent"])
            # Cross-check: our planner with the true law equals the oracle.
            pi_true = demo.opponent_tensor(opponent_dist(opp), H)
            V_true, _ = backward(
                config["public_config"], demo.true_fill(config), pi_true
            )
            diff = float(np.abs(oracle_V(oracle, H)[1:] - V_true[1:]).max())
            checks["oracle_crosscheck_runs"] += 1
            checks["oracle_crosscheck_passed"] += diff <= TOL
            for seed in SEEDS:
                g, f, final = one_run(config, opp, seed, points, oracle)
                gap_rows += g
                fits += f
                finals.append(final)
    return gap_rows, fits, finals, dict(checks)


def one_run(config, opp, seed, points, oracle):
    H = config["public_config"]["horizon"]
    agent = new_learner(points[-1] * H)
    gaps, fits, block, decisions = [], [], [], 0
    stream = run_episodes(
        MarketEnvironment(),
        {LEARNER: agent, RIVAL: opponent(opp)},
        config,
        run_id=f"p3c3-train-h{H}-{opp}",
        master_seed=seed,
        episodes=points[-1],
    )
    for episode, (rows, summary) in enumerate(stream, start=1):
        rows = json.loads(json.dumps(rows))
        fits += fit_rows(rows, "main", H, opp, seed, decisions)
        decisions += len(rows)
        block.append(summary["dealers"][LEARNER]["discounted_return"])
        if episode not in points:
            continue
        s = score(agent, config, opp, oracle)
        returns, unchanged = frozen_returns(agent, config, opp, seed, EVAL_EPISODES[H])
        mean = statistics.fmean(returns)
        se = statistics.stdev(returns) / math.sqrt(len(returns))
        status = agent.fills.status
        gaps.append(
            {
                "horizon": H,
                "opponent": opp,
                "seed": seed,
                "training_episodes": episode,
                "decisions": decisions,
                "fit_reason": status["reason"],
                "fallback_rung": status["fallback_rung"],
                "plan_version": agent.replans,
                **{k: r6(v) for k, v in s.items()},
                "frozen_episodes": len(returns),
                "frozen_mean_return": r6(mean),
                "frozen_standard_error": r6(se),
                "frozen_z_vs_learner_value": r6((mean - s["V_learner_policy"]) / se)
                if se > 0
                else None,
                "frozen_model_unchanged": unchanged,
                "training_block_episodes": len(block),
                "training_block_mean_return": r6(statistics.fmean(block)),
                "training_block_standard_error": r6(
                    statistics.stdev(block) / math.sqrt(len(block))
                ),
                "online_gap": r6(s["V_learner_policy"] - statistics.fmean(block)),
            }
        )
        block = []
    d = agent.fills.diagnostics()
    final = {
        "case": "main",
        "horizon": H,
        "opponent": opp,
        "seed": seed,
        "decisions": decisions,
        "refits": len(fits),
        "reason_counts": dict(sorted(Counter(f["fit_reason"] for f in fits).items())),
        "rung_counts": {
            str(k): v for k, v in sorted(d["fallback_rung_counts"].items())
        },
        "plan_version": agent.replans,
    }
    return gaps, fits, final


# ---------------------------------------------------------- fallback cases
class ForcedQuoteAgent(ModelBasedAgent):
    """The real learner (update, fit, plan) with its quote forced to one id."""

    def __init__(self, forced_id, **kw):
        super().__init__(**kw)
        self.forced_id = forced_id

    def act(self, observation):
        super().act(observation)  # same random draws and checks
        return self.forced_id


def train_case(agent, config, opp, seed, episodes, case, before_episode=None):
    """Run through B's runner; ``before_episode(e)`` may change the setup."""
    H = config["public_config"]["horizon"]
    fits, rows_all, decisions = [], [], 0
    stream = run_episodes(
        MarketEnvironment(),
        {LEARNER: agent, RIVAL: opponent(opp)},
        config,
        run_id=f"p3c3-{case}",
        master_seed=seed,
        episodes=episodes,
    )
    for episode, (rows, _) in enumerate(stream, start=1):
        rows = json.loads(json.dumps(rows))
        fits += fit_rows(rows, case, H, opp, seed, decisions)
        decisions += len(rows)
        rows_all += rows
        if before_episode is not None:
            before_episode(episode)
    return fits, rows_all, decisions


def ladder_violations(fits, prior):
    """Refits that break the reviewed ladder (P1-C3 §9) in their own run.

    Accepted -> rung 0 with the new fit; otherwise rung 2 with the last accepted
    fit of the same run if there is one, else rung 3 with the prior.
    """
    bad, last = [], {}
    prior = [r6(x) for x in prior]
    for r in fits:
        run = (r["case"], r["horizon"], r["opponent"], r["seed"])
        theta = [r["fill_intercept_hat"], r["fill_sensitivity_hat"]]
        if r["fit_reason"] == "accepted":
            ok = r["fallback_rung"] == 0
            last[run] = theta
        elif run in last:
            ok = r["fallback_rung"] == 2 and theta == last[run]
        else:
            ok = r["fallback_rung"] == 3 and theta == prior
        if not ok:
            bad.append(r)
    return bad


def plan_theta(agent):
    f = agent._plan_inputs["fill"]
    return [f["alpha"], f["beta"]]


def fallback_cases():
    out, fits = [], []
    seed = SEEDS[0]
    prior = list(fill_module.grid_prior(BASE["public_config"]["offsets"]))

    def record(case, description, agent, f, decisions, expected, passed, extra=None):
        d = agent.fills.diagnostics()
        out.append(
            {
                "case": case,
                "description": description,
                "decisions": decisions,
                "refits": len(f),
                "reason_counts": dict(
                    sorted(Counter(r["fit_reason"] for r in f).items())
                ),
                "rung_counts": {
                    str(k): v for k, v in sorted(d["fallback_rung_counts"].items())
                },
                "expected": expected,
                "observed": extra or {},
                "passed": bool(passed),
            }
        )
        fits.extend(f)

    # 1. Low data: refit every 5 decisions, so early fits have < N_min = 20.
    agent = new_learner(500, K_fit=5)
    f, _, n = train_case(agent, BASE, "random_legal", seed, 10, "low_data")
    first = f[0]
    early = [r for r in f if r["n_fit_obs"] < 20]
    record(
        "low_data",
        "K_fit 5: refits before 20 choice observations",
        agent,
        f,
        n,
        "too_few_observations with rung 3 (prior) until N_min, then accepted fits",
        early
        and all(r["fit_reason"] == "too_few_observations" for r in early)
        and all(r["fallback_rung"] == 3 for r in early)
        and [first["fill_intercept_hat"], first["fill_sensitivity_hat"]]
        == [r6(x) for x in prior]
        and any(r["fit_reason"] == "accepted" for r in f),
        {
            "refits_below_N_min": len(early),
            "first_refit_theta": [
                first["fill_intercept_hat"],
                first["fill_sensitivity_hat"],
            ],
        },
    )

    # 2. One active offset: both dealers always quote id 4 (offset 2 each side).
    agent = ForcedQuoteAgent(
        4, **load_planner_config(allow_draft=True), **SCHEDULE, decay_decisions=400
    )
    f, _, n = train_case_fixed_rival(agent, 4, seed, 10, "one_offset")
    screened = [r for r in f if r["n_fit_obs"] >= 20]
    record(
        "one_offset",
        "learner quote forced to id 4 and rival fixed at id 4: one offset only",
        agent,
        f,
        n,
        "one_active_offset with rung 3 once N_min is reached; p and rho still estimated",
        screened
        and all(r["fit_reason"] == "one_active_offset" for r in screened)
        and all(r["fallback_rung"] == 3 for r in f)
        and plan_theta(agent) == prior
        and abs(agent.fills.p_arrival - 0.8) < 0.1,
        {
            "plan_theta": [r6(x) for x in plan_theta(agent)],
            "p_arr_hat": r6(agent.fills.p_arrival),
            "rho_hat": r6(agent.fills.p_buy),
        },
    )

    # 3. Out of bounds: beta bounds [0.05, 0.5] exclude the true sensitivity 1.
    agent = new_learner(
        500,
        estimator={
            **load_planner_config(allow_draft=True)["estimator"],
            "beta_bounds": [0.05, 0.5],
        },
    )
    f, _, n = train_case(agent, BASE, "random_legal", seed, 10, "out_of_bounds")
    tried = [r for r in f if r["fit_reason"] not in ("too_few_observations",)]
    record(
        "out_of_bounds",
        "estimator beta bounds [0.05, 0.5]; the data imply beta near 1",
        agent,
        f,
        n,
        "out_of_bounds rejections; rung 3 (prior) before any accepted fit, rung 2 "
        "(last accepted) after one",
        sum(r["fit_reason"] == "out_of_bounds" for r in tried) >= 10
        and not ladder_violations(f, prior),
        {
            "out_of_bounds_refits": sum(r["fit_reason"] == "out_of_bounds" for r in f),
            "rung_3_rejections": sum(
                r["fit_reason"] == "out_of_bounds" and r["fallback_rung"] == 3
                for r in f
            ),
            "rung_2_rejections": sum(
                r["fit_reason"] == "out_of_bounds" and r["fallback_rung"] == 2
                for r in f
            ),
            "plan_theta_at_end": [r6(x) for x in plan_theta(agent)],
        },
    )

    # 4-6. A failure after accepted fits: rung 2 keeps the last accepted fit.
    real_fit = fill_module.fit_mnl

    def raising(*a, **k):
        raise ArithmeticError("injected solver failure")

    def not_converged(*a, **k):
        fit = real_fit(*a, **k)
        return {**fit, "converged": False, "max_abs_gradient": 1.0}

    def non_finite(*a, **k):
        fit = real_fit(*a, **k)
        return {**fit, "theta": [float("nan"), 1.0]}

    for case, fault, reason in (
        ("solver_error", raising, "solver_error"),
        ("not_converged", not_converged, "not_converged"),
        ("non_finite", non_finite, "non_finite"),
    ):
        agent = new_learner(1000)
        accepted_before = {}

        def switch(episode, agent=agent, fault=fault, accepted_before=accepted_before):
            if episode == 10:
                accepted_before["theta"] = agent.fills.last_accepted.tolist()
                fill_module.fit_mnl = fault

        try:
            f, rows, n = train_case(agent, BASE, "random_legal", seed, 20, case, switch)
        finally:
            fill_module.fit_mnl = real_fit
        after = [r for r in f if r["episode"] >= 10]
        legal = all(
            r["dealers"][LEARNER]["action_id"] in r["dealers"][LEARNER]["legal_ids"]
            for r in rows
        )
        record(
            case,
            f"accepted fits for 10 episodes, then an injected {reason} fault",
            agent,
            f,
            n,
            f"{reason} with rung 2: the plan keeps the last accepted fit; play continues",
            after
            and all(r["fit_reason"] == reason for r in after)
            and all(r["fallback_rung"] == 2 for r in after)
            and plan_theta(agent) == accepted_before["theta"]
            and bool(np.all(np.isfinite(agent.Q)))
            and legal
            and len(rows) == 20 * 50,
            {
                "last_accepted_theta": [r6(x) for x in accepted_before["theta"]],
                "plan_theta_at_end": [r6(x) for x in plan_theta(agent)],
                "all_actions_legal": legal,
            },
        )

    # 7. Inventory bounds: A's limit scenarios against the random rival.
    for name in ("both_at_upper_limit", "both_at_lower_limit", "opposite_limits"):
        scenario = next(s for s in FIXTURE["scenarios"] if s["id"] == name)
        config = p3a1.scenario_config(BASE, scenario, 0)
        agent = new_learner(1000)
        f, rows, n = train_case(agent, config, "random_legal", seed, 20, name)
        Q = agent.Q[1:]
        alias_gap = max(
            float(np.abs(Q[:, i] - Q[:, i][..., CANON[i]]).max()) for i in (0, 4)
        )
        noncanon_counts = float(
            sum(agent.opponent.N[:, :, j][:, :, ~IS_CANON[j]].sum() for j in (0, 4))
        )
        at_bound = sum(abs(r["dealers"][LEARNER]["state"][0]) == 2 for r in rows)
        record(
            name,
            f"A's {name} start state, random rival, 20 episodes",
            agent,
            f,
            n,
            "legal actions only; aliases at the learner's bounds share values; "
            "rival counts at its bounds only on effective ids",
            alias_gap == 0.0 and noncanon_counts == 0.0 and at_bound > 0,
            {
                "decisions_at_learner_bound": at_bound,
                "max_alias_value_gap": alias_gap,
                "rival_counts_on_disabled_alias_ids": noncanon_counts,
            },
        )

    # 8. Terminal only: A's last_step scenario (H = 1), every step ends an episode.
    scenario = next(s for s in FIXTURE["scenarios"] if s["id"] == "last_step")
    config = p3a1.scenario_config(BASE, scenario, 0)
    episodes = 60
    agent = new_learner(episodes)
    f, rows, n = train_case(agent, config, "random_legal", seed, episodes, "last_step")
    zeta = agent.zeta
    expected_mass = sum(zeta**k for k in range(1, episodes + 1))
    mass = float(agent.opponent.N.sum())
    records = [r["dealers"][LEARNER]["q_update"] for r in rows]
    record(
        "last_step",
        "A's last_step start (H = 1): every decision is terminal",
        agent,
        f,
        n,
        "a refit at every episode end, one decay per episode, liquidation-only "
        "values at h = 1",
        len(f) == episodes
        and all(r["terminal"] for r in rows)
        and all(rec["refit"] for rec in records)
        and abs(mass - expected_mass) < 1e-9
        and agent.replans == 1 + sum(rec["replanned"] for rec in records),
        {
            "opponent_mass": r6(mass),
            "expected_mass_sum_zeta_k": r6(expected_mass),
            "plans": agent.replans,
        },
    )
    return out, fits


def train_case_fixed_rival(agent, rival_id, seed, episodes, case):
    fits, decisions = [], 0
    for episode, (rows, _) in enumerate(
        run_episodes(
            MarketEnvironment(),
            {LEARNER: agent, RIVAL: FixedAgent(rival_id)},
            BASE,
            run_id=f"p3c3-{case}",
            master_seed=seed,
            episodes=episodes,
        ),
        start=1,
    ):
        rows = json.loads(json.dumps(rows))
        fits += fit_rows(rows, case, 50, f"fixed_id_{rival_id}", seed, decisions)
        decisions += len(rows)
    return fits, None, decisions


# ------------------------------------------------------------ component costs
class TimedAgent(ModelBasedAgent):
    """The learner with timers around act, update, refits and plan rebuilds."""

    def reset(self, **kw):
        super().reset(**kw)
        self.times = self.__dict__.get("times") or {
            "act_ms": [],
            "update_ms": [],
            "refit_ms": [],
            "replan_ms": [],
        }
        refit = self.fills.refit

        def timed_refit():
            t = time.perf_counter()
            result = refit()
            self.times["refit_ms"].append(1000 * (time.perf_counter() - t))
            return result

        self.fills.refit = timed_refit

    def _plan(self):
        before, t = self.replans, time.perf_counter()
        result = super()._plan()
        if self.replans != before and self._ready:
            self.times["replan_ms"].append(1000 * (time.perf_counter() - t))
        return result

    def act(self, observation):
        t = time.perf_counter()
        action = super().act(observation)
        self.times["act_ms"].append(1000 * (time.perf_counter() - t))
        return action

    def update(self, observation, action_id, result):
        t = time.perf_counter()
        super().update(observation, action_id, result)
        self.times["update_ms"].append(1000 * (time.perf_counter() - t))


def stats(values):
    v = sorted(values)
    return {
        "n": len(v),
        "median_ms": round(statistics.median(v), 4),
        "mean_ms": round(statistics.fmean(v), 4),
        "p95_ms": round(v[min(len(v) - 1, int(0.95 * len(v)))], 4),
    }


def episode_ms(agents, config, episodes, seed, frozen=None):
    t = time.perf_counter()
    for _ in run_episodes(
        MarketEnvironment(),
        agents,
        config,
        run_id="p3c3-cost",
        master_seed=seed,
        episodes=episodes,
        frozen=frozen,
    ):
        pass
    return 1000 * (time.perf_counter() - t) / episodes


def component_costs(repeats=3):
    """Per-call costs on this machine, base config (H = 50), fixed-narrow rival."""
    episodes = 80
    agent = TimedAgent(
        **load_planner_config(allow_draft=True),
        **SCHEDULE,
        decay_decisions=math.floor(0.8 * episodes * 50),
    )
    for _ in run_episodes(
        MarketEnvironment(),
        {LEARNER: agent, RIVAL: FixedAgent(0)},
        BASE,
        run_id="p3c3-cost",
        master_seed=SEEDS[0],
        episodes=episodes,
    ):
        pass
    t = agent.times
    # U: update time minus the refits and rebuilds it contains, per step.
    # (The plan built during reset is not timed: it runs before _ready is set.)
    other = (sum(t["update_ms"]) - sum(t["refit_ms"]) - sum(t["replan_ms"])) / len(
        t["update_ms"]
    )
    saved = agent.model_state()
    fixed = []
    model = []
    frozen = []
    for r in range(repeats):
        fixed.append(
            episode_ms({LEARNER: FixedAgent(0), RIVAL: FixedAgent(0)}, BASE, 40, r)
        )
        model.append(
            episode_ms(
                {LEARNER: new_learner(40 * 50), RIVAL: FixedAgent(0)}, BASE, 40, r
            )
        )
        frozen.append(
            episode_ms(
                {LEARNER: ModelBasedAgent(**_settings_of(agent)), RIVAL: FixedAgent(0)},
                BASE,
                40,
                r,
                frozen={LEARNER: saved, RIVAL: None},
            )
        )
    return {
        "note": "Milliseconds on the machine that ran the script; not reproducible.",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "setup": "base config, H = 50, fixed-narrow rival, 80 training episodes",
        "refit_R": stats(t["refit_ms"]),
        "replan_P_rebuild_only": stats(t["replan_ms"]),
        "act_lookup_training": stats(t["act_ms"]),
        "update_total": stats(t["update_ms"]),
        "update_other_U_per_step_mean_ms": round(other, 4),
        "refits_per_episode": round(len(t["refit_ms"]) / episodes, 3),
        "plans_per_episode": round(len(t["replan_ms"]) / episodes, 3),
        "episode_ms_fixed_vs_fixed": [round(x, 3) for x in fixed],
        "episode_ms_model_training_vs_fixed": [round(x, 3) for x in model],
        "episode_ms_model_frozen_vs_fixed": [round(x, 3) for x in frozen],
        "model_overhead_ms_per_training_episode": round(
            statistics.median(model) - statistics.median(fixed), 3
        ),
        "model_overhead_ms_per_frozen_episode": round(
            statistics.median(frozen) - statistics.median(fixed), 3
        ),
        "reference_values_in_compute_budget_md": {
            "refit_ms": 0.225,
            "replan_ms": 1.421,
        },
    }


# ------------------------------------------------------------------ output
GAP_FIELDS = None


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: json.dumps(v, sort_keys=True)
                    if isinstance(v, (dict, list))
                    else v
                    for k, v in row.items()
                }
            )


def summarize(gaps, finals, checks, cases, fits):
    by = {}
    for r in gaps:
        key = (r["horizon"], r["opponent"], r["training_episodes"])
        by.setdefault(key, []).append(r)
    table = []
    for (H, opp, eps), rows in sorted(by.items()):
        mean = {
            k: r6(statistics.fmean(r[k] for r in rows))
            for k in (
                "V_star_oracle",
                "V_learner_policy",
                "V_believed",
                "fill_estimation_loss",
                "opponent_model_loss",
                "planning_loss",
                "prediction_gap",
                "online_gap",
                "max_abs_outcome_probability_error",
                "opponent_tv_at_start",
            )
        }
        table.append(
            {
                "horizon": H,
                "opponent": opp,
                "training_episodes": eps,
                "seeds": len(rows),
                **mean,
                "max_planning_loss_all_states_worst_seed": max(
                    r["max_planning_loss_all_states"] for r in rows
                ),
                "max_abs_frozen_z": max(
                    abs(r["frozen_z_vs_learner_value"]) for r in rows
                ),
            }
        )
    rungs, reasons = Counter(), Counter()
    for f in finals:
        rungs.update(f["rung_counts"])
        reasons.update(f["reason_counts"])
    return {
        "task": "P3-C3",
        "settings": {
            "seeds": list(SEEDS),
            "opponents": list(OPPONENTS),
            "checkpoints": {str(k): list(v) for k, v in CHECKPOINTS.items()},
            "evaluation_episodes": {str(k): v for k, v in EVAL_EPISODES.items()},
            "schedule": {**SCHEDULE, "decay": "floor(0.8 x total training decisions)"},
            "planner_config": load_planner_config(allow_draft=True),
            "start_state": [0, 0],
        },
        "checks": {
            **checks,
            "frozen_models_unchanged": all(r["frozen_model_unchanged"] for r in gaps),
            "max_abs_frozen_z": max(abs(r["frozen_z_vs_learner_value"]) for r in gaps),
            "min_planning_loss": min(r["planning_loss"] for r in gaps),
            "min_fill_estimation_loss": min(r["fill_estimation_loss"] for r in gaps),
            "fallback_cases_passed": sum(c["passed"] for c in cases),
            "refits_logged": len(fits),
            "ladder_rule_violations": len(
                ladder_violations(
                    fits, fill_module.grid_prior(BASE["public_config"]["offsets"])
                )
            ),
            "fallback_cases": len(cases),
        },
        "main_runs_fit_reasons": dict(sorted(reasons.items())),
        "main_runs_fallback_rungs": dict(sorted(rungs.items())),
        "mean_over_seeds": table,
    }


def fallback_rows(cases, finals):
    """Fallback cases, then the final counts of every main training run."""
    rows = [
        {
            "case": c["case"],
            "horizon": None,
            "opponent": None,
            "seed": SEEDS[0],
            "decisions": c["decisions"],
            "refits": c["refits"],
            "reason_counts": c["reason_counts"],
            "rung_counts": c["rung_counts"],
            "expected": c["expected"],
            "observed": c["observed"],
            "passed": c["passed"],
            "description": c["description"],
        }
        for c in cases
    ]
    return rows + [
        {
            "case": "main",
            "horizon": f["horizon"],
            "opponent": f["opponent"],
            "seed": f["seed"],
            "decisions": f["decisions"],
            "refits": f["refits"],
            "reason_counts": f["reason_counts"],
            "rung_counts": f["rung_counts"],
            "expected": "",
            "observed": {"plans": f["plan_version"]},
            "passed": "",
            "description": "final counts of a main training run",
        }
        for f in finals
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--only-costs", action="store_true")
    parser.add_argument("--no-costs", action="store_true")
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if not args.only_costs:
        gaps, fits, finals, checks = main_runs()
        cases, case_fits = fallback_cases()
        summary = summarize(gaps, finals, checks, cases, fits + case_fits)
        write_csv(out / "model_inventory_gap.csv", gaps)
        write_csv(out / "model_fit_log.csv", fits + case_fits)
        write_csv(out / "model_inventory_fallbacks.csv", fallback_rows(cases, finals))
        (out / "model_inventory_summary.json").write_text(
            json.dumps(summary, indent=1, allow_nan=False) + "\n", encoding="utf-8"
        )
        c = summary["checks"]
        print(
            f"oracle cross-check {c['oracle_crosscheck_passed']}/"
            f"{c['oracle_crosscheck_runs']}; frozen models unchanged "
            f"{c['frozen_models_unchanged']}; max |frozen z| {c['max_abs_frozen_z']}; "
            f"fallback cases {c['fallback_cases_passed']}/{c['fallback_cases']}; "
            f"ladder violations {c['ladder_rule_violations']} of {c['refits_logged']} refits"
        )
        for row in summary["mean_over_seeds"]:
            print(
                f"H{row['horizon']:>2} {row['opponent']:<12} {row['training_episodes']:>5} ep: "
                f"V* {row['V_star_oracle']:.4f}  learner {row['V_learner_policy']:.4f}  "
                f"fill loss {row['fill_estimation_loss']:.4f}  opp loss "
                f"{row['opponent_model_loss']:+.4f}  prediction gap "
                f"{row['prediction_gap']:+.4f}  online gap {row['online_gap']:+.4f}"
            )
        for case in cases:
            print(
                f"case {case['case']:<20} passed {case['passed']}  {case['reason_counts']}"
            )
    if not args.no_costs:
        costs = component_costs()
        (out / "model_component_costs.json").write_text(
            json.dumps(costs, indent=1) + "\n", encoding="utf-8"
        )
        print(
            "costs: refit median",
            costs["refit_R"]["median_ms"],
            "ms; replan median",
            costs["replan_P_rebuild_only"]["median_ms"],
            "ms; act median",
            costs["act_lookup_training"]["median_ms"],
            "ms; U",
            costs["update_other_U_per_step_mean_ms"],
            "ms",
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

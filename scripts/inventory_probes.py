"""P4-B2. Instrument the common runner without changing the learners or their inputs."""

import hashlib
import json
import math
import sys
from collections import Counter
from contextlib import contextmanager
from statistics import fmean
from time import perf_counter

import numpy as np
from run_pilots import ROOT, diagnostics

from qd2.agents.base import DEALERS
from qd2.agents.model_based import ModelBasedAgent, marginal, outcome_tensor
from qd2.agents.q_learning import QLearningAgent
from qd2.checkpoint import open_journal
from qd2.env import MarketEnvironment, load_config
from qd2.pilots import PHASES, coverage, policies, write_json
from qd2.runner import run_episodes
from qd2.seeds import AGENT, ENVIRONMENT, fingerprint

BASE = load_config(ROOT / "configs/base.json")
TIMERS = (
    "q_act",
    "q_update",
    "model_act",
    "model_update",
    "q_frozen_check",
    "fit",
    "plan",
    "env_step",
    "journal",
    "export",
)


def peak_mib():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 1024**2
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


@contextmanager
def elapsed(clock, name):
    start = perf_counter()
    try:
        yield
    finally:
        clock[name] += perf_counter() - start


def time_method(obj, method, clock, name):
    original = getattr(obj, method)

    def measured(*args, **kwargs):
        with elapsed(clock, name):
            answer = original(*args, **kwargs)
        clock[name + "_calls"] += 1
        return answer

    setattr(obj, method, measured)


class MeasuredModel(ModelBasedAgent):
    """Wrap each fresh estimator, including one built from a saved policy."""

    def update(self, observation, action_id, result):
        nested = self.clock["fit"] + self.clock["plan"]
        with elapsed(self.clock, "model_update"):
            super().update(observation, action_id, result)
        self.clock["model_update"] -= self.clock["fit"] + self.clock["plan"] - nested

    def _new_estimator(self):
        estimator = super()._new_estimator()
        time_method(estimator, "refit", self.clock, "fit")
        return estimator


def agents_for(row, clock=None, *, frozen=False):
    start, end = {"low": (0.10, 0.01), "high": (0.30, 0.05)}[row["exploration"]]
    schedule = dict(
        start=start, end=end, decay_decisions=row["training"] * row["horizon"] * 4 // 5
    )
    if row["kind"] == "smoke_test":
        # The entry fixture uses an 80-decision decay even for a single episode.
        schedule["decay_decisions"] = row["decay_decisions"]
    agents = {}
    for seat in DEALERS:
        if row[seat] == "Q":
            a = QLearningAgent(alpha=0.1, **schedule)
            if clock is not None:
                time_method(a, "act", clock, "q_act")
                time_method(
                    a, "update", clock, "q_frozen_check" if frozen else "q_update"
                )
        elif row[seat] == "Model":
            model = ModelBasedAgent if clock is None else MeasuredModel
            a = model(K_fit=row["K_fit"], kappa=0.5, zeta=0.99, **schedule)
            if clock is not None:
                a.clock = clock
                time_method(a, "_solve", clock, "plan")
                time_method(a, "act", clock, "model_act")
        else:
            raise ValueError("Expected a Q or Model learner")
        agents[seat] = a
    return agents


def identity(obj):
    """Both serialized state and the live, rebuilt planner cache matter."""
    state = obj.snapshot()
    expected = ENVIRONMENT if isinstance(obj, MarketEnvironment) else AGENT
    if set(state["rng"]) != set(expected):
        raise ValueError("Incomplete RNG snapshot")
    result = dict(state=fingerprint(state))
    if isinstance(obj, ModelBasedAgent):
        result.update(
            version=obj.replans,
            key=fingerprint(obj._key),
            values=hashlib.sha256(obj.V.tobytes() + obj.Q.tobytes()).hexdigest(),
        )
    return result


def check_restore(obj, expected, clock):
    original = obj.restore

    def checked(saved):
        with elapsed(clock, "restore"):
            result = original(saved)
        if identity(obj) != expected:
            raise ValueError("Incorrect restored state, streams or planner cache")
        clock["checked"] += 1
        return result

    obj.restore = checked


def rollout(row, env, agents, journal, frozen, market):
    return run_episodes(
        env,
        agents,
        market,
        run_id=row["run_id"],
        master_seed=row["master_seed"],
        episodes=row["training" if frozen is None else "frozen_evaluation"],
        journal=journal,
        frozen=frozen,
        swap_of=row["swap_of"] or None,
    )


def signature(env, agents, journal):
    return dict(
        completed=journal.count,
        chain=journal.chain,
        environment=identity(env),
        **{d: identity(a) for d, a in agents.items()},
    )


def restart_check(row, phase, path, source, frozen, target, market, step):
    """Cut inside the last episode. Resume into new, uninstrumented learners."""
    cut = (row[phase] - 1) * 50 + step
    clock = Counter()
    prefix = {}

    for resume in (False, True):
        env, agents = MarketEnvironment(), agents_for(row)
        if resume:
            check_restore(env, prefix["environment"], clock)
            for d in DEALERS:
                check_restore(agents[d], prefix[d], clock)
        with open_journal(
            path,
            source=source,
            every=50,
            stop_after=None if resume else cut,
            resume=resume,
        ) as journal:
            if resume:
                time_method(journal, "load", clock, "load")
            for _ in rollout(row, env, agents, journal, frozen, market):
                pass
            if not resume:
                prefix = signature(env, agents, journal)
                if prefix["completed"] != cut:
                    raise ValueError("Did not reach the requested cut")
            else:
                restored = signature(env, agents, journal)
    if clock["checked"] != 3 or restored != target:
        raise ValueError("Restored trajectory, summaries or final state differ")
    return dict(
        run_id=row["run_id"],
        phase=phase,
        cut=cut,
        completed=restored["completed"],
        journal_load_s=clock["load"],
        state_restore_s=clock["restore"],
        rng_streams=2 * len(AGENT) + len(ENVIRONMENT),
        prefix_sha256=fingerprint(prefix),
        history_sha256=restored["chain"],
        final_sha256=fingerprint(restored),
        status="pass",
    )


def prediction_scores(agent, rows):
    """Frozen five-way outcome forecasts conditional on own state and submitted ID.

    Average over the opponent model before scoring. The actual rival ID and
    realized winner never enter the predicted probabilities.
    """
    inputs = agent._plan_inputs
    tensor = outcome_tensor(agent.public_config, inputs["fill"])
    pi = agent.opponent.tensor(inputs["opponent_counts"])
    probs = {h: marginal(tensor, pi[h]) for h in range(1, 51)}
    brier, losses = [], []
    for r in rows:
        own = r["dealers"][agent.dealer_id]
        q, rival, h = own["state"]
        p = probs[h][q + 2, rival + 2, own["action_id"]]
        fb = r["feedback"]
        winner = fb["outcome"]
        outcome = 4
        if winner in DEALERS:
            outcome = 2 * int(fb["order_side"] == "sell") + int(
                winner != agent.dealer_id
            )
        if not np.all(p >= 0) or not math.isclose(float(p.sum()), 1) or p[outcome] <= 0:
            raise ValueError("Invalid forecast or impossible observed outcome")
        losses.append(-math.log(p[outcome]))
        brier.append(float(p @ p - 2 * p[outcome] + 1))
    middle = len(rows) // 2
    first, last = fmean(brier[:middle]), fmean(brier[middle:])
    return dict(
        log_loss=fmean(losses),
        brier=fmean(brier),
        brier_first=first,
        brier_last=last,
        brier_change=last - first,
    )


def refit_drift(rows, seat):
    """Average TV change on all 81 joint quotes at neutral inventory, holding quotes fixed."""
    last, changes = None, []
    for r in rows:
        update = r["dealers"][seat]["q_update"]
        if update["refit"]:
            now = outcome_tensor(BASE["public_config"], update["plan_fill"])[2, 2]
            if last is not None:
                changes.append(float(np.abs(now - last).sum(axis=-1).mean() / 2))
            last = now
    if not changes:
        return {}
    return dict(refit_tv_mean=fmean(changes), refit_tv_last=changes[-1])


def summarize_phase(row, phase, rows, agents, seen):
    stats = {
        d: coverage(
            rows,
            d,
            BASE["public_config"]["offsets"],
            phase == "training" and row[d] == "Model",
        )
        for d in DEALERS
    }
    details = dict(kind=row["kind"], coverage={phase: stats})
    for record in diagnostics(row, details):
        d = record["seat"]
        actions = [
            (tuple(s["state"]), s["action_id"]) for s in (r["dealers"][d] for r in rows)
        ]
        missing = ""
        scores = {}
        if phase == "training":
            seen[d] = set(actions)
            if row[d] == "Model":
                scores = refit_drift(rows, d)
        else:
            missing = sum(a not in seen[d] for a in actions)
            if row[d] == "Model":
                scores = prediction_scores(agents[d], rows)
        yield dict(
            **record,
            conditional_id_coverage=record["state_actions"] / (9 * record["states"]),
            eval_steps_unseen_in_train=missing,
            **{
                k: scores.get(k, "")
                for k in (
                    "refit_tv_mean",
                    "refit_tv_last",
                    "log_loss",
                    "brier",
                    "brier_first",
                    "brier_last",
                    "brier_change",
                )
            },
        )


def profile(row, dest, source, recovery=True, *, smoke=None):
    """One complete run. Recovery replays are separate from timing and sample size."""
    if (smoke is not None) != (row["kind"] == "smoke_test"):
        raise ValueError("Only entry smoke cases may vary the starting inventory")
    market, cuts = (BASE, [37]) if smoke is None else smoke
    if row["environment_sha256"] != fingerprint(market) or row["horizon"] != 50:
        raise ValueError("Expected the unchanged inventory market")
    dest.mkdir()
    frozen, seen = None, {}
    phases, diagnostics_rows, signatures = [], [], {}
    started = perf_counter()
    with (
        (dest / "raw.jsonl").open("x", encoding="utf-8") as raw,
        (dest / "summary.jsonl").open("x", encoding="utf-8") as summaries,
    ):
        for phase in PHASES:
            clock = Counter()
            start = perf_counter()
            env, agents = (
                MarketEnvironment(),
                agents_for(row, clock, frozen=frozen is not None),
            )
            time_method(env, "step", clock, "env_step")
            records = []
            with open_journal(
                dest / f"{phase}.sqlite", source=source, every=50
            ) as journal:
                time_method(journal, "append", clock, "journal")
                for steps, summary in rollout(
                    row, env, agents, journal, frozen, market
                ):
                    with elapsed(clock, "export"):
                        for step in steps:
                            write_json(raw, step)
                        write_json(summaries, summary)
                    records.extend(steps)
                with elapsed(clock, "export"):
                    raw.flush()
                    summaries.flush()
                    if frozen is None:
                        frozen = policies(agents)
                        with (dest / "policies.json").open("x", encoding="utf-8") as f:
                            write_json(f, frozen)
            wall = perf_counter() - start
            if len(records) != row[phase] * 50 or journal.count != len(records):
                raise ValueError("Incomplete phase")
            signatures[phase] = signature(env, agents, journal)
            if phase == "frozen_evaluation" and (
                fingerprint(policies(agents)) != fingerprint(frozen)
                or any(
                    s["exploration_flag"]
                    or s["epsilon"] != 0
                    or s["q_update"] is not None
                    for r in records
                    for s in r["dealers"].values()
                )
            ):
                raise ValueError("Frozen evaluation explored or changed a learner")
            with elapsed(clock, "analysis"):
                diagnostics_rows.extend(
                    summarize_phase(row, phase, records, agents, seen)
                )
            phases.append(
                dict(
                    phase=phase,
                    wall_s=wall,
                    **{k + "_s": clock[k] for k in TIMERS},
                    remaining_s=wall - sum(clock[k] for k in TIMERS),
                    analysis_s=clock["analysis"],
                    fits=clock["fit_calls"],
                    planner_calls=clock["plan_calls"],
                    history_sha256=journal.chain,
                )
            )
    timing = dict(
        **row,
        training_s=phases[0]["wall_s"],
        evaluation_s=phases[1]["wall_s"],
        **{
            field: sum(p[field] for p in phases)
            for field in phases[0]
            if field not in ("phase", "history_sha256")
        },
        full_s=perf_counter() - started,
        peak_mib=peak_mib(),
        output_bytes=sum(p.stat().st_size for p in dest.iterdir()),
        result_sha256=fingerprint(signatures),
        policy_sha256=fingerprint(frozen),
    )
    checks = []
    if recovery:
        for phase in PHASES:
            for step in cuts:
                name = f"restart-{phase}" + (f"-{step}" if smoke else "")
                checks.append(
                    restart_check(
                        row,
                        phase,
                        dest / f"{name}.sqlite",
                        source,
                        None if phase == "training" else frozen,
                        signatures[phase],
                        market,
                        step,
                    )
                )
    return dict(timing=timing, phases=phases, coverage=diagnostics_rows, restart=checks)


def verify_exports(dest, run):
    """Compare the exported ordered logs to the independently resumed hash chains."""
    t = run["timing"]
    if (
        fingerprint(json.loads((dest / "policies.json").read_text("utf-8")))
        != t["policy_sha256"]
    ):
        raise ValueError("Policy export mismatch")
    with (
        (dest / "raw.jsonl").open(encoding="utf-8") as raw,
        (dest / "summary.jsonl").open(encoding="utf-8") as summaries,
    ):
        for phase in PHASES:
            chain = ""
            for episode in range(t[phase]):
                for step in range(t["horizon"]):
                    line = raw.readline().rstrip("\n")
                    if not line:
                        raise ValueError("Truncated step log")
                    r = json.loads(line)
                    terminal = step == t["horizon"] - 1
                    if (
                        r["run_id"],
                        r["mode"],
                        r["episode"],
                        r["step"],
                        r["terminal"],
                    ) != (t["run_id"], phase, episode, step, terminal):
                        raise ValueError("Wrong run, phase or step order")
                    if phase == "frozen_evaluation" and any(
                        s["exploration_flag"]
                        or s["epsilon"] != 0
                        or s["q_update"] is not None
                        for s in r["dealers"].values()
                    ):
                        raise ValueError("Invalid frozen record")
                    summary = summaries.readline().rstrip("\n") if terminal else None
                    chain = fingerprint([chain, line, summary])
            expected = [
                p["history_sha256"]
                for p in run["phases"] + run["restart"]
                if p["phase"] == phase
            ]
            if len(expected) < 2 or set(expected) != {chain}:
                raise ValueError("Export differs from uninterrupted or resumed history")
        if raw.readline() or summaries.readline():
            raise ValueError("Extra step or summary")

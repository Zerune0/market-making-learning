"""Time diagnostic A1 workloads and price the six cells without running the matrix."""

import argparse
import csv
import json
import math
import os
import platform
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

from run_experiment import ROOT, run_episodes, setup_case, source_hash

from qd2.agents.base import DEALERS
from qd2.checkpoint import open_journal
from qd2.env import MarketEnvironment, load_config
from qd2.planning import solve
from qd2.seeds import fingerprint, seed_bundle

sys.path.insert(0, str(ROOT / "docs/design"))
from planner_reference import PlannerAgent  # noqa: E402

SEED = 20261224
BASE = load_config(ROOT / "configs/base.json")
DRAFT = json.loads((ROOT / "configs/experiment_draft.json").read_text(encoding="utf-8"))
H = BASE["public_config"]["horizon"]
K = DRAFT["model_reference"]["K_fit"]
# Sensitivity inputs only. Keep production counts and availability unresolved.
Q_STEP = 0.000050
LOOKUP = 0.000010
SNAPSHOT_EXTRA = 0.005
ANALYSIS = 1800
RESERVE = DRAFT["rerun_reserve_fraction"]


def digest():
    return fingerprint(
        [
            source_hash(),
            *(
                (ROOT / f).read_text(encoding="utf-8")
                for f in (
                    "scripts/benchmark_b.py",
                    "src/qd2/planning.py",
                    "docs/design/planner_reference.py",
                )
            ),
        ]
    )


def peak_mib():
    try:
        import resource
    except ImportError:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024**2 if sys.platform == "darwin" else 1024)


class TimedPlanner(PlannerAgent):
    """Instrument C's reference on public packets only. No learner persistence."""

    last_exploration = False

    def __init__(self):
        super().__init__(K_fit=K)
        self.fit_s = self.plan_s = self.act_update_s = 0.0
        self.fits = self.plans = self.fallbacks = 0

    def _refit(self):
        start = perf_counter()
        super()._refit()
        self.fit_s += perf_counter() - start
        self.fits += 1
        self.fallbacks += int(self.fallback)

    def _replan(self):
        start = perf_counter()
        super()._replan()
        self.plan_s += perf_counter() - start
        self.plans += 1

    def act(self, observation):
        start = perf_counter()
        action = super().act(observation)
        self.act_update_s += perf_counter() - start
        return action

    def update(self, observation, action_id, result):
        start = perf_counter()
        super().update(observation, action_id, result)
        self.act_update_s += perf_counter() - start


def market_only(n):
    env = MarketEnvironment()
    actions = dict.fromkeys(DEALERS, 4)
    start = perf_counter()
    for ep in range(n):
        env.reset(
            seed_bundle(SEED, "timing", "training", "environment", episode=ep), BASE
        )
        for _ in range(H):
            env.step(actions)
    return perf_counter() - start


def batch(kind, n, job=0):
    """Each job owns its files and all streams. Time through close and flush."""
    model = kind == "reference"
    env, cfg, agents, _ = setup_case(BASE, "fixed")
    if model:
        agents = {d: TimedPlanner() for d in DEALERS}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        journal = (
            open_journal(path / "run.db", source=VERSION, every=H)
            if kind == "durable"
            else nullcontext()
        )
        log = (
            (path / "log.jsonl").open("w", encoding="utf-8", newline="\n")
            if kind != "fixed"
            else nullcontext()
        )
        start = perf_counter()
        with journal as db, log as stream:
            for rows, total in run_episodes(
                env,
                agents,
                cfg,
                run_id="timing",
                master_seed=SEED + job,
                episodes=n,
                journal=db,
            ):
                if stream:
                    for row in (*rows, total):
                        stream.write(
                            json.dumps(row, allow_nan=False, sort_keys=True) + "\n"
                        )
        elapsed = perf_counter() - start
        stats = dict(
            seconds=elapsed,
            bytes_written=sum(f.stat().st_size for f in path.iterdir()),
            peak_mib=peak_mib(),
            pid=os.getpid(),
        )
    if model:
        for field in ("fits", "plans", "fallbacks", "fit_s", "plan_s", "act_update_s"):
            stats[field] = sum(getattr(a, field) for a in agents.values())
    return stats


VERSION = digest()


def concurrent(kind, n, workers):
    # Equal total work. Warm each pool before the timed jobs.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(batch, [kind] * workers, [1] * workers))
        start = perf_counter()
        jobs = list(pool.map(batch, [kind] * 4, [n] * 4, range(4)))
        elapsed = perf_counter() - start
    if len({j["pid"] for j in jobs}) != workers:
        raise RuntimeError("Worker count not observed. Increase the batch length.")
    return dict(seconds=elapsed, peak_mib=max(j["peak_mib"] for j in jobs))


def measure(n, repeats):
    if not peak_mib():
        raise RuntimeError("Worker peak RSS measurement requires macOS or Linux")
    rows = []

    def record(kind, seconds, units, unit, workers=1, episodes=0, peak=None, **extra):
        rows.append(
            dict(
                component=kind,
                workers=workers,
                episodes=episodes,
                joint_steps=H * episodes,
                unit=unit,
                units=units,
                wall_s=seconds,
                seconds_per_unit=seconds / units,
                peak_mib_per_process=peak or peak_mib(),
                **extra,
            )
        )

    market_only(1)
    for kind in ("fixed", "json", "durable", "reference"):
        batch(kind, 1)
    solve(BASE, opponent_policy=4)
    for i in range(repeats):
        start = perf_counter()
        solve(BASE, opponent_policy=4)
        record("oracle", perf_counter() - start, 1, "solve")
        record("environment", market_only(n), n, "episode", episodes=n)
        for kind in ("fixed", "json", "durable", "reference"):
            obs = batch(kind, n)
            record(
                kind,
                obs["seconds"],
                n,
                "episode",
                episodes=n,
                bytes_written=obs["bytes_written"],
            )
            if kind == "reference":
                record(
                    "refit",
                    obs["fit_s"],
                    obs["fits"],
                    "refresh",
                    episodes=n,
                    fallbacks=obs["fallbacks"],
                )
                record("replan", obs["plan_s"], obs["plans"], "refresh", episodes=n)
                other = obs["act_update_s"] - obs["fit_s"] - obs["plan_s"]
                record("model_other", other, 2 * n * H, "dealer_step", episodes=n)
        for kind in ("durable", "reference"):
            for workers in (1, 2) if i % 2 == 0 else (2, 1):
                obs = concurrent(kind, n, workers)
                record(
                    f"pool_{kind}",
                    obs["seconds"],
                    4 * n,
                    "episode",
                    workers,
                    4 * n,
                    obs["peak_mib"],
                )
    for i, row in enumerate(rows):
        row.update(
            repeat=1 + i // (len(rows) // repeats),
            seed=SEED,
            horizon=H,
            platform=platform.platform(),
            python=platform.python_version(),
            source_sha256=VERSION,
            base_sha256=fingerprint(BASE),
            draft_sha256=fingerprint(DRAFT),
        )
    return rows


def components(rows):
    def cost(kind, workers=1):
        return median(
            r["seconds_per_unit"]
            for r in rows
            if r["component"] == kind and r["workers"] == workers
        )

    ratios = [cost(k) / cost(k, 2) for k in ("pool_durable", "pool_reference")]
    # Choose one process when the two-process pool slows either workload.
    workers = 1 if min(ratios) <= 1 else min(2, *ratios)
    return dict(
        fixed_s=cost("fixed"),
        env_s=cost("environment"),
        oracle_s=cost("oracle"),
        json_s=cost("json"),
        durable_s=cost("durable"),
        fit_s=cost("refit"),
        plan_s=cost("replan"),
        other_s=cost("model_other"),
        peak_mib=max(r["peak_mib_per_process"] for r in rows),
        bytes_per_episode=max(
            r["bytes_written"] / r["episodes"]
            for r in rows
            if r["component"] == "durable"
        ),
        k_fixed=ratios[0],
        k_reference=ratios[1],
        effective_workers=workers,
    )


def handoff_costs(data):
    """Reduce the pinned H=50 handoffs to seconds. Never add them to runner time."""
    env = data["A3"]["rows"]
    if (
        len(env) != 3
        or {r["repeat"] for r in env} != {"1", "2", "3"}
        or any(
            int(r["horizon"]) != H or int(r["measured_steps"]) != H * int(r["episodes"])
            for r in env
        )
    ):
        raise ValueError("Incomplete A3 measurements")

    def positive(row, key):
        x = float(row[key])
        if not math.isfinite(x) or x <= 0:
            raise ValueError(f"Invalid timing for {key}")
        return x

    costs = {
        "measured_a3_step_s": median(positive(r, "seconds_per_step") for r in env),
        "measured_a3_loop_s_per_ep": median(
            positive(r, "loop_seconds") / int(r["episodes"]) for r in env
        ),
    }
    for input_name, host in (("C3_original", "windows"), ("C3_review", "mac")):
        rows = data[input_name]["rows"]
        if len(rows) != 2 or {r["opponent"] for r in rows} != {"4", "uniform"}:
            raise ValueError("Incomplete C3 measurements")
        for r in rows:
            if (
                int(r["horizon"]) != H
                or int(r["states"]) != 25
                or int(r["inventory_bound"]) != 2
                or int(r["actions"]) != 9
                or r["passed"] != "True"
                or r["policy_identical"] != "True"
                or not 0 <= float(r["max_abs_q_diff"]) <= 1e-12
            ):
                raise ValueError("Unverified C3 measurement")
            if host == "mac" and (
                r["base_config_sha256"] != fingerprint(BASE)
                or r["ties_identical"] != "True"
                or not 0 <= float(r["max_abs_v_diff"]) <= 1e-12
            ):
                raise ValueError("C3 review does not match the study")
            opponent = "fixed" if r["opponent"] == "4" else "uniform"
            for method in ("cached", "uncached"):
                costs[f"measured_c3_{host}_{opponent}_{method}_s"] = positive(
                    r, f"{method}_solve_seconds"
                )
    return costs


def forecast(c, train, evaluate, available=None):
    if any(type(n) is not int or n <= 0 for n in (train, evaluate)) or (
        available is not None and (not math.isfinite(available) or available <= 0)
    ):
        raise ValueError(
            "Use positive integer episode counts and positive machine hours"
        )
    if RESERVE < 0.30 or K <= 0 or H % K:
        raise ValueError("Recheck reserve or count refreshes for this horizon")
    path = ROOT / "results/performance/b_handoff_timing.json"
    handoffs = handoff_costs(json.loads(path.read_text(encoding="utf-8")))
    runs = DRAFT["independent_runs_per_cell"]
    io = max(0, c["durable_s"] - c["fixed_s"], c["json_s"] - c["fixed_s"])
    steps = train * H
    ev_steps = evaluate * H
    rows = []
    for pair in DRAFT["pairings"]:
        models = pair.split("-").count("Model")
        refreshes = steps // K * models
        extra_q = steps * (2 - models) * Q_STEP
        model_s = refreshes * (c["fit_s"] + c["plan_s"]) + steps * models * c["other_s"]
        training = train * c["fixed_s"] + model_s + extra_q
        evaluation = (
            evaluate * c["fixed_s"] + ev_steps * 2 * LOOKUP + models * c["plan_s"]
        )
        storage = (train + evaluate) * (io + SNAPSHOT_EXTRA)
        serial = runs * (training + evaluation + storage)
        hours = (serial / c["effective_workers"] + ANALYSIS) / 3600
        for level in DRAFT["exploration"]:
            rows.append(
                dict(
                    pairing=pair,
                    exploration=level,
                    planned_runs=runs,
                    horizon=H,
                    model_dealers=models,
                    fit_plan_interval=K if models else None,
                    scenario_train_steps_per_run=steps,
                    scenario_eval_steps_per_run=ev_steps,
                    model_refreshes_per_run=refreshes,
                    **handoffs,
                    measured_env_s_per_ep=c["env_s"],
                    measured_uncached_id4_s=c["oracle_s"],
                    measured_fixed_s_per_ep=c["fixed_s"],
                    measured_fixed_json_s_per_ep=c["json_s"],
                    measured_fixed_json_db_s_per_ep=c["durable_s"],
                    derived_io_s_per_ep=io,
                    measured_refit_s=c["fit_s"],
                    measured_replan_s=c["plan_s"],
                    measured_reference_other_s_per_dealer_step=c["other_s"],
                    assumed_q_s_per_dealer_step=Q_STEP,
                    assumed_eval_lookup_s=LOOKUP,
                    assumed_extra_snapshot_s_per_ep=SNAPSHOT_EXTRA,
                    estimated_q_s_per_run=extra_q,
                    estimated_model_s_per_run=model_s,
                    estimated_training_s_per_run=training,
                    estimated_eval_s_per_run=evaluation,
                    estimated_io_s_per_run=storage,
                    assumed_analysis_s_per_cell=ANALYSIS,
                    measured_peak_mib_per_process=c["peak_mib"],
                    measured_fixed_speedup=c["k_fixed"],
                    measured_reference_speedup=c["k_reference"],
                    effective_workers=c["effective_workers"],
                    estimated_log_gib_per_cell=runs
                    * (train + evaluate)
                    * c["bytes_per_episode"]
                    / 2**30,
                    confirmed_machine_hours=available,
                    window_ceiling_h=96,
                    estimated_wall_h_per_cell=hours,
                    reserve=RESERVE,
                    estimated_reserved_h_per_cell=hours * (1 + RESERVE),
                    missing="production learners, frozen evaluation, pilot counts, sustained capacity"
                    + (", machine allocation" if available is None else ""),
                    status="uncertain",
                )
            )
    total = math.fsum(r["estimated_reserved_h_per_cell"] for r in rows)
    # Replace only the replan cost in each sensitivity scenario. The initial
    # frozen plan is additional. These are diagnostic workloads on B's host.
    total_plans = sum(
        r["planned_runs"] * (r["model_refreshes_per_run"] + r["model_dealers"])
        for r in rows
    )
    for row in rows:
        row["estimated_matrix_h_including_reserve"] = total
        row["estimated_matrix_h_before_reserve"] = total / (1 + RESERVE)
        row["estimated_rerun_reserve_h"] = total * RESERVE / (1 + RESERVE)
        for opponent in ("fixed", "uniform"):
            delta = handoffs[f"measured_c3_mac_{opponent}_cached_s"] - c["plan_s"]
            row[f"diagnostic_matrix_h_c3_{opponent}_with_reserve"] = total + (
                total_plans * delta * (1 + RESERVE) / (3600 * c["effective_workers"])
            )
        if total > min(96, available if available is not None else 96):
            row["status"] = "fail_scenario"
    return rows


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/local_budget")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--evaluate", type=int, default=100)
    parser.add_argument("--available-hours", type=float)
    args = parser.parse_args()
    if min(args.episodes, args.repeats) < 1:
        parser.error("Use positive measurement lengths")
    if min(args.train, args.evaluate) < 1 or (
        args.available_hours is not None
        and (not math.isfinite(args.available_hours) or args.available_hours <= 0)
    ):
        parser.error("Scenario counts and available hours must be positive and finite")
    timing = measure(args.episodes, args.repeats)
    costs = components(timing)
    budget = forecast(costs, args.train, args.evaluate, args.available_hours)
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "b_component_timing.csv", timing)
    save(args.output / "compute_budget_v0.csv", budget)
    print(costs)
    print(
        budget[0]["status"], budget[0]["estimated_matrix_h_including_reserve"], "hours"
    )

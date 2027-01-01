"""P4-C1: held-out execution-prediction diagnostics and direct Bellman checks.

    python analysis/prediction_diagnostics.py                     # default sources
    python analysis/prediction_diagnostics.py --pilot results/pilots/b0a1 --label pilot_batch_0

Sources
-------
- ``fixed_opponent``: generated here. The model learner trains for 80 episodes
  (H = 50, base config) against each of A's P3-A1 fixed opponents with three
  seeds, through B's runner. Two held-out record sets follow, each with fresh
  run IDs and therefore fresh random streams:
    * ``frozen_evaluation``: 100 episodes of the frozen learner (its own quotes);
    * ``probe``: 100 episodes with the learner's seat played by a uniformly
      random legal quoter against the same opponent, so that quotes, sides and
      inventories the learner rarely chooses are also evaluated.
- Any of B's P4-B1 attempt folders or zip bundles (``--pilot``). Training rows
  are the fit data; ``frozen_evaluation`` rows are the held-out set. By default
  B's committed eight-run preflight bundle is included, labelled
  ``p4b1_preflight``. It is a pipeline check, not the pilot batch.

Separation
----------
Predictions use only the learner's frozen checkpoint (its fill estimator and
opponent model), restored as the agent itself would be. The simulator's true
probabilities come from the simulator's own event law (``qd2.env._events``)
and are computed only here, after the fact. For every model seat the
estimator's saved counts are rebuilt from that run's training rows alone and
must match exactly; adding the held-out rows must break the match.

Outputs (``results/pilots`` or ``--output-dir``)
------------------------------------------------
- ``prediction_metrics.csv``: long format, one metric per row (see ``FIELDS``).
- ``prediction_calibration.svg``, ``prediction_error_by_quote.svg``,
  ``prediction_error_by_inventory.svg``, ``fit_fallbacks.svg``.
"""

import argparse
import copy
import csv
import io
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qd2.agents.baselines import FixedAgent, RandomLegalAgent  # noqa: E402
from qd2.agents.model_based import CHECKPOINT_SCHEMA, ModelBasedAgent  # noqa: E402
from qd2.env import MarketEnvironment, _events, _quotes  # noqa: E402
from qd2.models.fill import extract  # noqa: E402
from qd2.oracle import Oracle  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402
from qd2.seeds import seed_bundle  # noqa: E402

OUT = ROOT / "results/pilots"
PREFLIGHT = ROOT / "results/examples/p4_b1_preflight.zip"
BASE = json.loads((ROOT / "configs/base.json").read_text(encoding="utf-8"))
FIXTURE = json.loads((ROOT / "fixtures/fixed_opponents.json").read_text("utf-8"))
SEEDS = (2026123001, 2026123002, 2026123003)
OPPONENTS = ("fixed_narrow", "fixed_wide", "random_legal")
TRAIN_EPISODES, FROZEN_EPISODES, PROBE_EPISODES = 80, 100, 100
SCHEDULE = {"start": 0.3, "end": 0.05}
SPARSE_N = 20  # cells with fewer records are flagged as sparse
BINS = np.linspace(0, 1, 51)  # calibration bins of width 0.02
BELLMAN_STATES = 6  # states checked per model seat
BELLMAN_TOL = 1e-12  # recursion residual allowed (rounding only)
DEALERS = ("dealer_0", "dealer_1")
OUTCOME_KEYS = ("no_arrival",) + tuple(
    (side, who) for side in ("buy", "sell") for who in ("own", "rival", "no_trade")
)
QUOTE_SIDE = {"buy": "ask", "sell": "bid"}  # a buying customer lifts the ask
FIELDS = (
    "source",
    "cohort",
    "record_set",
    "group",
    "group_value",
    "metric",
    "estimate",
    "n",
    "ci_low",
    "ci_high",
    "clusters",
    "cluster_unit",
    "design_effect",
    "sparse",
)


def r6(x):
    return None if x is None else round(float(x), 6)


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def cluster_variance(values, clusters):
    """Cluster-robust (sandwich) variance of a mean, and the number of clusters.

    Uses the G / (G - 1) small-sample factor; None with fewer than two
    clusters. Pooled rows cluster by training run: every held-out record of a
    run is scored against the same fitted model, and periods in one episode
    also share an inventory path, so neither periods nor episodes of one run
    are independent. Per-run rows (one model) cluster by episode.
    """
    x = np.asarray(values, float)
    groups = defaultdict(float)
    mean = x.mean()
    for v, c in zip(x, clusters):
        groups[c] += v - mean
    G, n = len(groups), len(x)
    if G < 2:
        return None, G
    return G / (G - 1) * sum(r * r for r in groups.values()) / (n * n), G


def critical(G):
    """Two-sided 95% critical value for a clustered mean with G clusters."""
    from scipy.stats import t

    return float(t.ppf(0.975, G - 1)) if G < 30 else 1.96


def mean_ci(values, clusters):
    """Mean with an episode-clustered 95% interval (never narrower than i.i.d.)."""
    mean = float(np.mean(values))
    var, G = cluster_variance(values, clusters)
    if var is None:
        return mean, None, None, G, None
    n = len(values)
    iid = np.var(values, ddof=1) / n if n > 1 else 0.0
    deff = var / iid if iid > 0 else None
    # Never narrower than the independent interval (a measured design effect
    # below 1 is sampling noise here, not evidence of negative correlation).
    half = max(critical(G) * math.sqrt(var), 1.96 * math.sqrt(iid))
    return mean, mean - half, mean + half, G, deff


def proportion_ci(successes, clusters):
    """Observed rate with a Wilson interval on the episode-effective sample size.

    The design effect (clustered variance / binomial variance) shrinks n, and
    never below 1 so the interval is never narrower than plain Wilson.
    """
    y = np.asarray(successes, float)
    n = len(y)
    p = y.mean()
    var, G = cluster_variance(y, clusters)
    if var is None:
        return p, None, None, G, None
    binom = p * (1 - p) / n
    deff = max(1.0, var / binom) if binom > 0 else 1.0
    n_eff = n / deff
    lo, hi = wilson(p * n_eff, n_eff, z=max(1.96, critical(G)))
    return p, lo, hi, G, deff


def other(d):
    return DEALERS[1 - DEALERS.index(d)]


# --------------------------------------------------------------- run sources
def opponent_agent(name):
    spec = FIXTURE["opponents"][name]
    cls = FixedAgent if spec["policy"] == "FixedAgent" else RandomLegalAgent
    return cls(**spec["arguments"])


def _play(agents, config, run_id, seed, episodes, frozen=None):
    rows = []
    for episode, _ in run_episodes(
        MarketEnvironment(),
        agents,
        config,
        run_id=run_id,
        master_seed=seed,
        episodes=episodes,
        frozen=frozen,
    ):
        rows += episode
    return json.loads(json.dumps(rows))


def generate_fixed_opponent_runs():
    """Train against each fixed opponent, then build two held-out record sets."""
    from qd2.agents.model_based import load_planner_config

    runs = []
    settings = load_planner_config(allow_draft=True)
    decay = math.floor(0.8 * TRAIN_EPISODES * BASE["public_config"]["horizon"])

    def learner():
        return ModelBasedAgent(**settings, **SCHEDULE, decay_decisions=decay)

    for opp in OPPONENTS:
        for seed in SEEDS:
            ids = {
                "training": f"p4c1-train-{opp}",
                "frozen_evaluation": f"p4c1-heldout-{opp}",
                "probe": f"p4c1-probe-{opp}",
            }
            agent = learner()
            training = _play(
                {"dealer_0": agent, "dealer_1": opponent_agent(opp)},
                BASE,
                ids["training"],
                seed,
                TRAIN_EPISODES,
            )
            model = agent.model_state()

            def held_out(phase, opp=opp, seed=seed, model=model, ids=ids):
                if phase == "frozen_evaluation":
                    return _play(
                        {"dealer_0": learner(), "dealer_1": opponent_agent(opp)},
                        BASE,
                        ids[phase],
                        seed,
                        FROZEN_EPISODES,
                        frozen={"dealer_0": copy.deepcopy(model), "dealer_1": None},
                    )
                return _play(
                    {"dealer_0": RandomLegalAgent(), "dealer_1": opponent_agent(opp)},
                    BASE,
                    ids[phase],
                    seed,
                    PROBE_EPISODES,
                )

            run_id = f"p4c1-{opp}-{seed}"
            runs.append(
                {
                    "source": "fixed_opponent",
                    "cohort": opp,
                    "run_id": run_id,
                    "stream": run_id,
                    "config": BASE,
                    "oracle_opponent": FIXTURE["opponents"][opp]["oracle_opponent"],
                    "models": {"dealer_0": model},
                    "policies": {"dealer_0": model},
                    "metadata": {"status": "complete", "frozen_verified": True},
                    "phases": {
                        "training": {
                            "run_id": ids["training"],
                            "mode": "training",
                            "episodes": TRAIN_EPISODES,
                        },
                        "frozen_evaluation": {
                            "run_id": ids["frozen_evaluation"],
                            "mode": "frozen_evaluation",
                            "episodes": FROZEN_EPISODES,
                            "frozen": True,
                        },
                        # The probe seat is a random quoter, not the learner.
                        "probe": {
                            "run_id": ids["probe"],
                            "mode": "training",
                            "episodes": PROBE_EPISODES,
                        },
                    },
                    "sets": {
                        "training": training,
                        "frozen_evaluation": held_out("frozen_evaluation"),
                        "probe": held_out("probe"),
                    },
                    "other_rows": [],
                    "replay": held_out,
                }
            )
    return runs


def _read_runs(files, source):
    """Runs from a mapping of relative path -> text, in B's P4-B1 layout."""
    folders = sorted({p.rsplit("/", 1)[0] for p in files if p.endswith("/raw.jsonl")})
    runs = []
    for folder in folders:
        rows = [json.loads(line) for line in files[f"{folder}/raw.jsonl"].splitlines()]
        settings = json.loads(files[f"{folder}/settings.json"])
        policies = json.loads(files[f"{folder}/policies.json"])
        metadata = json.loads(files.get(f"{folder}/metadata.json", "{}"))
        models = {
            d: p
            for d, p in policies.items()
            if isinstance(p, dict) and p.get("schema") == CHECKPOINT_SCHEMA
        }
        config = settings["environment"]
        plan = settings.get("plan", {})
        run_id = folder.rsplit("/", 1)[-1]
        runs.append(
            {
                "source": source,
                "cohort": plan.get("scenario", "unknown")
                .replace("_diagnostic", "")
                .replace("_smoke", ""),
                "run_id": run_id,
                # A seat swap replays its original's random streams, so the two
                # runs are one cluster, not two independent observations.
                "stream": settings.get("stream_id", run_id),
                "config": config,
                "plan": plan,
                "metadata": metadata,
                "policies": policies,
                "oracle_opponent": None,  # rivals learn: no fixed best response
                "models": models,
                "phases": {
                    "training": {
                        "run_id": run_id,
                        "mode": "training",
                        "episodes": plan.get("training"),
                    },
                    "frozen_evaluation": {
                        "run_id": run_id,
                        "mode": "frozen_evaluation",
                        "episodes": plan.get("frozen_evaluation"),
                        "frozen": True,
                    },
                },
                "sets": {
                    "training": [r for r in rows if r.get("mode") == "training"],
                    "frozen_evaluation": [
                        r for r in rows if r.get("mode") == "frozen_evaluation"
                    ],
                },
                "other_rows": [
                    r
                    for r in rows
                    if r.get("mode") not in ("training", "frozen_evaluation")
                ],
                "replay": "b_pilot",
            }
        )
    manifest = files.get("./manifest.csv")
    if manifest is not None:
        listed = list(csv.DictReader(io.StringIO(manifest)))
        found = {r["run_id"] for r in runs}
        for row in listed:
            if (
                "Model" in (row.get("dealer_0"), row.get("dealer_1"))
                and row["run_id"] not in found
            ):
                runs.append(
                    {
                        "source": source,
                        "run_id": row["run_id"],
                        "missing": True,
                        "manifest": row,
                    }
                )
        for run in runs:
            run.setdefault(
                "manifest",
                next((r for r in listed if r["run_id"] == run["run_id"]), None),
            )
    return runs


def load_pilot(path, source):
    """B's attempt folder (``results/pilots/<attempt>``) or a zip of one."""
    path = Path(path)
    keep = (".jsonl", ".json", ".csv")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            files = {
                n: z.read(n).decode("utf-8") for n in z.namelist() if n.endswith(keep)
            }
    else:
        files = {
            str(p.relative_to(path)).replace("\\", "/"): p.read_text("utf-8")
            for p in path.rglob("*")
            if p.suffix in keep and p.is_file()
        }
    files = {("./" + k if "/" not in k else k): v for k, v in files.items()}
    return _read_runs(files, source)


# ------------------------------------------------------------ integrity checks
def validate_all(runs):
    """{source/run_id: problems} for every run that cannot be used.

    Two loaded runs with the same source and run ID would be counted twice
    and could hide each other's problems, so the identity must be unique.
    """
    out = defaultdict(list)
    seen = Counter(f"{run['source']}/{run['run_id']}" for run in runs)
    for key, count in seen.items():
        if count > 1:
            out[key].append(f"{count} loaded runs share this source and run ID")
    for run in runs:
        issues = validate_run(run)
        if issues:
            out[f"{run['source']}/{run['run_id']}"] += issues
    return dict(out)


def _replay(run, phase):
    """Re-simulate a held-out phase from the saved policies and seeds."""
    if run["replay"] == "b_pilot":
        from qd2.pilots import STATIC, agents_for

        row = run["plan"]
        static = row["scenario"] == STATIC
        out = []
        for rows, _ in run_episodes(
            MarketEnvironment(allow_unapproved_fixture=static),
            agents_for(row),
            run["config"],
            run_id=row["run_id"],
            master_seed=row["master_seed"],
            episodes=row["frozen_evaluation"],
            frozen=copy.deepcopy(run["policies"]),
            static_source=BASE if static else None,
            swap_of=row["swap_of"] or None,
        ):
            out += rows
        return json.loads(json.dumps(out))
    return run["replay"](phase)


def _same(a, b, tol=1e-9):
    """Equal rows, allowing float differences in the last bits between machines."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def validate_run(run):
    """Every reason this run's records cannot be used; empty if none."""
    if run.get("missing"):
        return ["listed in the manifest but its folder is missing"]
    problems = []
    meta = run.get("metadata", {})
    if meta.get("status", "complete") != "complete":
        problems.append(f"run status is {meta.get('status')!r}, not 'complete'")
    if meta and meta.get("frozen_verified") is not True:
        problems.append("the runner did not verify the frozen evaluation")
    manifest = run.get("manifest")
    if manifest and manifest.get("status", "complete") != "complete":
        problems.append(f"manifest status is {manifest.get('status')!r}")
    if run.get("other_rows"):
        problems.append(f"{len(run['other_rows'])} rows have an unknown phase")
    horizon = run["config"]["public_config"]["horizon"]
    for phase, spec in run["phases"].items():
        rows = run["sets"][phase]
        episodes = spec["episodes"]
        if not isinstance(episodes, int) or episodes < 1:
            problems.append(f"{phase}: expected episode count unknown")
            continue
        if len(rows) != episodes * horizon:
            problems.append(f"{phase}: {len(rows)} rows, expected {episodes * horizon}")
        keys = [(r.get("episode"), r.get("step")) for r in rows]
        if len(set(keys)) != len(keys):
            problems.append(
                f"{phase}: {len(keys) - len(set(keys))} duplicate (episode, step) keys"
            )
        if set(keys) != {(e, t) for e in range(episodes) for t in range(horizon)}:
            problems.append(
                f"{phase}: episode/step keys are not complete and contiguous"
            )
        if any(r.get("run_id") != spec["run_id"] for r in rows):
            problems.append(f"{phase}: rows from another run")
        if any(r.get("mode") != spec["mode"] for r in rows):
            problems.append(f"{phase}: rows recorded in another phase")
        if any(r.get("terminal") != (r.get("step") == horizon - 1) for r in rows):
            problems.append(f"{phase}: terminal flags do not end each episode")
        if spec.get("frozen"):
            # Frozen learners play greedily: epsilon 0, no exploration and no
            # update. A non-learning baseline (A's fixed opponents, including
            # the uniformly random quoter) follows its own fixed rule and must
            # only never update.
            learners = {d for d, p in run.get("policies", {}).items() if p}

            def broken(info, learner):
                if info.get("q_update") is not None:
                    return True
                return learner and (
                    info.get("epsilon") != 0 or bool(info.get("exploration_flag"))
                )

            bad = sum(
                1
                for r in rows
                for d in DEALERS
                if broken(r["dealers"][d], d in learners)
            )
            if bad:
                problems.append(f"{phase}: {bad} dealer-steps explored or updated")
    for dealer in run["models"]:
        if any(
            not isinstance(r["dealers"][dealer].get("q_update"), dict)
            or "refit" not in r["dealers"][dealer]["q_update"]
            for r in run["sets"]["training"]
        ):
            problems.append(f"training: {dealer} lacks model update records")
    if not problems:
        # Provenance: held-out rows must be exactly what the saved policies,
        # environment and seeds produce.
        for phase, spec in run["phases"].items():
            if phase != "training" and not _same(
                _replay(run, phase), run["sets"][phase]
            ):
                problems.append(
                    f"{phase}: rows differ from a replay of the saved policies"
                )
    return problems


# ----------------------------------------------------------------- the model
def frozen_learner(model_state):
    """The learner exactly as frozen evaluation restores it (no truth inside)."""
    s = model_state["settings"]
    public = model_state["public_config"]
    agent = ModelBasedAgent(
        start=s["start"],
        end=s["end"],
        decay_decisions=s["decay_decisions"],
        kappa=s["kappa"],
        zeta=s["zeta"],
        K_fit=s["K_fit"],
        estimator=s["estimator"],
        allow_unapproved_fixture=public["approved_for_integration"] is not True,
    )
    dealer = model_state["dealer_id"]
    agent.reset(
        dealer_id=dealer,
        public_config=public,
        seed_bundle=seed_bundle(0, "p4c1-diagnostic", "frozen_evaluation", dealer),
        mode="frozen_evaluation",
        checkpoint=copy.deepcopy(model_state),
    )
    return agent


def predicted_outcomes(agent, feedback):
    """Learner's own one-period outcome distribution for the realized quotes."""
    d, r = agent.dealer_id, other(agent.dealer_id)
    q, m = feedback["realized_quotes"], feedback["action_masks"]
    return agent.fills.predict_period(q[d], q[r], m[d], m[r])


def true_outcomes(config, feedback, dealer):
    """Evaluator only: the simulator's own event law for the realized quotes."""
    quotes = {}
    for d in DEALERS:
        rq, mask = feedback["realized_quotes"][d], feedback["action_masks"][d]
        quotes[d] = {
            "bid_offset": rq["bid_offset"],
            "ask_offset": rq["ask_offset"],
            "bid_price": rq["bid_price"] if mask["bid"] else None,
            "ask_price": rq["ask_price"] if mask["ask"] else None,
        }
    out = dict.fromkeys(OUTCOME_KEYS, 0.0)
    for p, event in _events(config, quotes):
        out[outcome_key(event, dealer)] += p
    return out


def outcome_key(event, dealer):
    if not event["opportunity_occurred"]:
        return "no_arrival"
    who = event["outcome"]
    who = "own" if who == dealer else "no_trade" if who == "no_trade" else "rival"
    return (event["order_side"], who)


# ---------------------------------------------------------------- leak check
def counts_from_rows(rows, dealer):
    """The estimator's counts rebuilt from a set of A2 feedback packets."""
    counts = Counter()
    cells = Counter()
    for row in rows:
        view = extract(row["feedback"], dealer)
        counts["n_periods"] += 1
        counts["decisions"] += 1
        if view["arrived"]:
            counts["n_arrivals"] += 1
            counts["n_buys"] += view["side"] == "buy"
            if view["choice"] is None:
                counts["n_forced"] += 1
            else:
                cells[(view["choice"][0], view["choice"][1])] += 1
    keys = ("n_periods", "n_arrivals", "n_buys", "n_forced", "decisions")
    return {k: counts[k] for k in keys}, sorted(
        ([list(k[0]), k[1], v] for k, v in cells.items()), key=str
    )


def leak_check(run, dealer):
    saved = run["models"][dealer]["fills"]
    saved_counts, saved_cells = saved["counts"], saved["cells"]
    training = counts_from_rows(run["sets"]["training"], dealer)
    heldout = [r for name, s in run["sets"].items() if name != "training" for r in s]
    with_heldout = counts_from_rows(run["sets"]["training"] + heldout, dealer)
    train_ids = {
        (r["run_id"], r["mode"], r["episode"]) for r in run["sets"]["training"]
    }
    held_ids = {(r["run_id"], r["mode"], r["episode"]) for r in heldout}
    return {
        "fit_counts_equal_training_only": training == (saved_counts, saved_cells),
        "fit_counts_equal_with_heldout": with_heldout == (saved_counts, saved_cells),
        "shared_episode_ids": len(train_ids & held_ids),
        "training_records": len(run["sets"]["training"]),
        "heldout_records": len(heldout),
    }


# ---------------------------------------------------------- record evaluation
def evaluate_records(run, dealer, agent, record_set):
    out = []
    for row in run["sets"][record_set]:
        fb = row["feedback"]
        pred = predicted_outcomes(agent, fb)
        true = true_outcomes(run["config"], fb, dealer)
        observed = outcome_key(fb, dealer)
        q_self, q_opp, h = row["dealers"][dealer]["state"]
        episode = (run["stream"], record_set, row["episode"])
        rec = {
            "run": run["stream"],
            "episode": episode,
            "q_self": q_self,
            "h": h,
            "observed": observed,
            "pred": pred,
            "true": true,
            "tv": 0.5 * sum(abs(pred[k] - true[k]) for k in OUTCOME_KEYS),
            "ll_pred": -math.log(max(pred[observed], 1e-15)),
            "ll_true": -math.log(max(true[observed], 1e-15)),
            "p_own_pred": pred[("buy", "own")] + pred[("sell", "own")],
            "p_own_true": true[("buy", "own")] + true[("sell", "own")],
            "own_fill": observed in (("buy", "own"), ("sell", "own")),
            "choice": None,
        }
        side = fb["order_side"]
        if fb["opportunity_occurred"] and fb["action_masks"][dealer][QUOTE_SIDE[side]]:
            # Conditional on an arrival on a side where the dealer quoted.
            s = QUOTE_SIDE[side]
            rival = other(dealer)
            given_pred = sum(pred[(side, w)] for w in ("own", "rival", "no_trade"))
            given_true = sum(true[(side, w)] for w in ("own", "rival", "no_trade"))
            rival_offset = (
                fb["realized_quotes"][rival][s + "_offset"]
                if fb["action_masks"][rival][s]
                else "off"
            )
            rec["choice"] = {
                "run": run["stream"],
                "episode": episode,
                "side": s,
                "own_offset": fb["realized_quotes"][dealer][s + "_offset"],
                "rival_offset": rival_offset,
                "pred": pred[(side, "own")] / given_pred,
                "true": true[(side, "own")] / given_true,
                "won": observed == (side, "own"),
            }
        out.append(rec)
    return out


def summary_rows(records, base, unit="run"):
    """Metrics for one record set; intervals cluster by ``unit`` (run or episode)."""
    rows = []

    def add(group, value, metric, estimate, n, ci=None):
        lo, hi, clusters, deff = ci if ci is not None else (None, None, None, None)
        rows.append(
            {
                **base,
                "group": group,
                "group_value": value,
                "metric": metric,
                "estimate": r6(estimate),
                "n": n,
                "ci_low": r6(lo),
                "ci_high": r6(hi),
                "clusters": clusters,
                "cluster_unit": unit if clusters is not None else None,
                "design_effect": r6(deff),
                "sparse": n < SPARSE_N or (clusters is not None and clusters < 2),
            }
        )

    def mean_row(group, value, metric, items, f):
        m, lo, hi, G, deff = mean_ci([f(x) for x in items], [x[unit] for x in items])
        add(group, value, metric, m, len(items), (lo, hi, G, deff))

    def rate_row(group, value, metric, items, f):
        p, lo, hi, G, deff = proportion_ci(
            [bool(f(x)) for x in items], [x[unit] for x in items]
        )
        add(group, value, metric, p, len(items), (lo, hi, G, deff))

    n = len(records)
    if n == 0:
        return rows
    fills = sum(r["own_fill"] for r in records)
    add("all", "", "records", n, n, (None, None, len({r[unit] for r in records}), None))
    add("all", "", "arrivals", sum(r["observed"] != "no_arrival" for r in records), n)
    add("all", "", "own_fills", fills, n)
    mean_row("all", "", "mean_total_variation_pred_vs_true", records, lambda r: r["tv"])
    mean_row("all", "", "log_loss_pred", records, lambda r: r["ll_pred"])
    mean_row("all", "", "log_loss_true", records, lambda r: r["ll_true"])
    mean_row(
        "all",
        "",
        "excess_log_loss_pred_minus_true",
        records,
        lambda r: r["ll_pred"] - r["ll_true"],
    )
    mean_row(
        "all",
        "",
        "brier_own_fill_pred",
        records,
        lambda r: (r["p_own_pred"] - r["own_fill"]) ** 2,
    )
    mean_row(
        "all",
        "",
        "brier_own_fill_true",
        records,
        lambda r: (r["p_own_true"] - r["own_fill"]) ** 2,
    )
    rate_row("all", "", "observed_own_fill_rate", records, lambda r: r["own_fill"])
    mean_row("all", "", "mean_predicted_own_fill", records, lambda r: r["p_own_pred"])
    mean_row("all", "", "mean_true_own_fill", records, lambda r: r["p_own_true"])
    # The common mistake: "always no fill" is highly accurate and useless.
    add("all", "", "accuracy_always_predict_no_own_fill", 1 - fills / n, n)
    add(
        "all",
        "",
        "own_fill_recall_at_0.5",
        (sum(r["own_fill"] and r["p_own_pred"] >= 0.5 for r in records) / fills)
        if fills
        else None,
        fills,
    )

    choices = [r["choice"] for r in records if r["choice"] is not None]

    def choice_rows(group, value, cs, full=True):
        rate_row(
            group, value, "observed_own_fill_given_arrival", cs, lambda c: c["won"]
        )
        if full:
            mean_row(
                group,
                value,
                "mean_predicted_own_fill_given_arrival",
                cs,
                lambda c: c["pred"],
            )
        mean_row(
            group, value, "mean_true_own_fill_given_arrival", cs, lambda c: c["true"]
        )
        mean_row(
            group,
            value,
            "mean_error_pred_minus_true",
            cs,
            lambda c: c["pred"] - c["true"],
        )
        if full:
            mean_row(
                group,
                value,
                "mean_abs_error_pred_minus_true",
                cs,
                lambda c: abs(c["pred"] - c["true"]),
            )

    def by(group, key, full=True):
        cells = defaultdict(list)
        for c in choices:
            cells[key(c)].append(c)
        for value in sorted(cells, key=str):
            choice_rows(group, value, cells[value], full)

    by("all_choices", lambda c: "")
    by("side", lambda c: c["side"])
    by("own_offset", lambda c: f"{c['side']} {c['own_offset']}")
    by(
        "quote_pair",
        lambda c: f"{c['side']} own {c['own_offset']} rival {c['rival_offset']}",
    )
    inventory = defaultdict(list)
    for r in records:
        if r["choice"] is not None:
            inventory[r["q_self"]].append(r["choice"])
    for q in sorted(inventory):
        choice_rows("own_inventory", q, inventory[q], full=False)
    # Calibration of the conditional own-fill probability.
    for i in range(len(BINS) - 1):
        lo_edge, hi_edge = BINS[i], BINS[i + 1]
        last = i == len(BINS) - 2
        cs = [
            c
            for c in choices
            if lo_edge <= c["pred"] < hi_edge or (last and c["pred"] == 1)
        ]
        if not cs:
            continue
        value = f"{lo_edge:.2f}-{hi_edge:.2f}"
        rate_row(
            "calibration_bin",
            value,
            "observed_own_fill_given_arrival",
            cs,
            lambda c: c["won"],
        )
        mean_row(
            "calibration_bin",
            value,
            "mean_predicted_own_fill_given_arrival",
            cs,
            lambda c: c["pred"],
        )
        mean_row(
            "calibration_bin",
            value,
            "mean_true_own_fill_given_arrival",
            cs,
            lambda c: c["true"],
        )
    return rows


def per_run_rows(records, base):
    """Headline metrics per random stream (a run plus its seat swap), by episode.

    Pooled rows average over streams; these show the spread between seeds.
    """
    out = []
    for run in sorted({r["run"] for r in records}):
        mine = [r for r in records if r["run"] == run]
        choices = [r["choice"] for r in mine if r["choice"] is not None]
        for metric, items, f, kind in (
            (
                "excess_log_loss_pred_minus_true",
                mine,
                lambda r: r["ll_pred"] - r["ll_true"],
                "mean",
            ),
            (
                "mean_error_pred_minus_true",
                choices,
                lambda c: c["pred"] - c["true"],
                "mean",
            ),
            (
                "mean_abs_error_pred_minus_true",
                choices,
                lambda c: abs(c["pred"] - c["true"]),
                "mean",
            ),
            ("observed_own_fill_given_arrival", choices, lambda c: c["won"], "rate"),
            ("mean_true_own_fill_given_arrival", choices, lambda c: c["true"], "mean"),
        ):
            if not items:
                continue
            fn = mean_ci if kind == "mean" else proportion_ci
            est, lo, hi, G, deff = fn(
                [f(x) for x in items], [x["episode"] for x in items]
            )
            out.append(
                {
                    **base,
                    "group": "per_run",
                    "group_value": run,
                    "metric": metric,
                    "estimate": r6(est),
                    "n": len(items),
                    "ci_low": r6(lo),
                    "ci_high": r6(hi),
                    "clusters": G,
                    "cluster_unit": "episode",
                    "design_effect": r6(deff),
                    "sparse": len(items) < SPARSE_N or G < 2,
                }
            )
    return out


# ------------------------------------------------------------- fit fallbacks
def fallback_counts(run, dealer):
    reasons, rungs = Counter(), Counter()
    for row in run["sets"]["training"]:
        rec = row["dealers"][dealer]["q_update"]
        if rec and rec.get("refit"):
            reasons[rec["fit_reason"]] += 1
            rungs[rec["fallback_rung"]] += 1
    return reasons, rungs


# ------------------------------------------------------------ Bellman checks
def direct_q(agent, config, q1, q2, h):
    """One Bellman step from the simulator's own quote and event code.

    Uses the learner's estimated fill law and predicted rival distribution
    (its plan inputs) and its own V at h-1, but none of its transition or
    reward code. Price moves are left out because the planner, like the
    contract (P1-C3 §8.1), uses E[ΔS] = 0.
    """
    pub = config["public_config"]
    d, r = agent.dealer_id, other(agent.dealer_id)
    fill = agent._plan_inputs["fill"]
    belief = copy.deepcopy(config)
    belief["simulator_private"].update(
        fill_intercept=fill["alpha"],
        fill_sensitivity=fill["beta"],
        arrival_probability=fill["p_arrival"],
        customer_buy_probability=fill["p_buy"],
    )
    rival = agent.opponent.tensor(agent._plan_inputs["opponent_counts"])[
        h, q1 + 2, q2 + 2
    ]
    state = {"inventories": {d: q1, r: q2}, "time_remaining": h, "reference_price": 100}
    lam, fee, liq, gamma = (
        pub["inventory_penalty"],
        pub["fee"],
        pub["liquidation_cost"],
        pub["gamma"],
    )
    out = np.zeros(9)
    for a1 in range(9):
        for a2 in range(9):
            if rival[a2] == 0:
                continue
            quotes = _quotes(belief, state, {d: a1, r: a2})
            for p, event in _events(belief, quotes):
                n1, n2, cash = q1, q2, 0.0
                if event["opportunity_occurred"] and event["outcome"] != "no_trade":
                    side = QUOTE_SIDE[event["order_side"]]
                    step = -1 if side == "ask" else 1  # selling to a buyer lowers q
                    if event["outcome"] == d:
                        n1 += step
                        cash = quotes[d][side + "_offset"] - fee
                    else:
                        n2 += step
                reward = cash - lam * n1 * n1 - (liq * abs(n1) if h == 1 else 0.0)
                future = agent.V[h - 1, n1 + 2, n2 + 2] if h > 1 else 0.0
                out[a1] += rival[a2] * p * (reward + gamma * future)
    return out


def bellman_checks(run, dealer, agent):
    """A few held-out states: recursion check and, for fixed rivals, oracle loss."""
    seen = {}
    for row in run["sets"]["frozen_evaluation"]:
        info = row["dealers"][dealer]
        key = tuple(info["state"])
        seen.setdefault(key, info["action_id"])
    states = sorted(seen, key=lambda s: (-abs(s[0]), s[2], s))
    pick = list(dict.fromkeys(states[:2] + states[:: max(1, len(states) // 4)]))
    pick = sorted(pick[:BELLMAN_STATES])
    oracle = (
        Oracle(run["config"], run["oracle_opponent"])
        if run["oracle_opponent"] is not None
        else None
    )
    out = []
    for q1, q2, h in pick:
        q_agent = agent.Q[h, q1 + 2, q2 + 2]
        q_direct = direct_q(agent, run["config"], q1, q2, h)
        action = seen[(q1, q2, h)]
        greedy = [a for a in range(9) if q_direct[a] >= q_direct.max() - 1e-12]
        row = {
            "state": f"{q1},{q2},{h}",
            "action": action,
            "max_abs_q_agent_minus_direct": float(np.abs(q_agent - q_direct).max()),
            "q_agent_matches_direct_within_1e-12": bool(
                np.abs(q_agent - q_direct).max() <= BELLMAN_TOL
            ),
            "action_greedy_under_direct": action in greedy,
        }
        if oracle is not None:
            q_star = np.array(oracle.q_values(q1, q2, h))
            row["oracle_loss_of_action"] = float(q_star.max() - q_star[action])
            row["value_error_of_action"] = float(q_agent[action] - q_star[action])
        out.append(row)
    return out


# ------------------------------------------------------------------ analysis
def analyze(runs):
    metrics, records_by = [], defaultdict(list)
    checks = {"leak": [], "bellman": [], "fallbacks": defaultdict(Counter)}
    for run in runs:
        for dealer, model in run["models"].items():
            agent = frozen_learner(model)
            leak = leak_check(run, dealer)
            checks["leak"].append(
                {
                    "source": run["source"],
                    "cohort": run["cohort"],
                    "run_id": run["run_id"],
                    "dealer": dealer,
                    **leak,
                }
            )
            reasons, _ = fallback_counts(run, dealer)
            checks["fallbacks"][(run["source"], run["cohort"])].update(reasons)
            for name in run["sets"]:
                if name == "training":
                    continue
                key = (run["source"], run["cohort"], name)
                records_by[key] += evaluate_records(run, dealer, agent, name)
            for b in bellman_checks(run, dealer, agent):
                checks["bellman"].append(
                    {
                        "source": run["source"],
                        "cohort": run["cohort"],
                        "run_id": run["run_id"],
                        "dealer": dealer,
                        **b,
                    }
                )
    for (source, cohort, name), recs in sorted(records_by.items()):
        base = {"source": source, "cohort": cohort, "record_set": name}
        metrics += summary_rows(recs, base)
        metrics += per_run_rows(recs, base)
    for (source, cohort), reasons in sorted(checks["fallbacks"].items()):
        total = sum(reasons.values())
        for reason in sorted(reasons):
            metrics.append(
                {
                    "source": source,
                    "cohort": cohort,
                    "record_set": "training",
                    "group": "fit_reason",
                    "group_value": reason,
                    "metric": "share_of_refits",
                    "estimate": r6(reasons[reason] / total),
                    "n": total,
                    "ci_low": None,
                    "ci_high": None,
                    "clusters": None,
                    "cluster_unit": None,
                    "design_effect": None,
                    "sparse": total < SPARSE_N,
                }
            )
    for c in checks["leak"]:
        # Run IDs can repeat across sources (a rerun batch), so keep the
        # source recorded with the check rather than looking the run up.
        run = c
        for metric in (
            "fit_counts_equal_training_only",
            "fit_counts_equal_with_heldout",
            "shared_episode_ids",
        ):
            metrics.append(
                {
                    "source": run["source"],
                    "cohort": run["cohort"],
                    "record_set": "heldout_vs_training",
                    "group": "leak_check",
                    "group_value": f"{c['run_id']} {c['dealer']}",
                    "metric": metric,
                    "estimate": int(c[metric]),
                    "n": c["heldout_records"],
                    "ci_low": None,
                    "ci_high": None,
                    "clusters": None,
                    "cluster_unit": None,
                    "design_effect": None,
                    "sparse": False,
                }
            )
    for b in checks["bellman"]:
        for metric in (
            "max_abs_q_agent_minus_direct",
            "q_agent_matches_direct_within_1e-12",
            "action_greedy_under_direct",
            "oracle_loss_of_action",
            "value_error_of_action",
        ):
            if metric in b:
                metrics.append(
                    {
                        "source": b["source"],
                        "cohort": b["cohort"],
                        "record_set": "frozen_evaluation",
                        "group": "bellman_check",
                        "group_value": f"{b['run_id']} {b['dealer']} state {b['state']} action {b['action']}",
                        "metric": metric,
                        # Residuals keep full precision: rounding to six
                        # decimals would turn a 1e-8 recursion error into 0.
                        "estimate": repr(b[metric])
                        if metric == "max_abs_q_agent_minus_direct"
                        else int(b[metric])
                        if isinstance(b[metric], bool)
                        else r6(b[metric]),
                        "n": 1,
                        "ci_low": None,
                        "ci_high": None,
                        "clusters": None,
                        "cluster_unit": None,
                        "design_effect": None,
                        "sparse": False,
                    }
                )
    return metrics, checks, records_by


# --------------------------------------------------------------------- plots
def _metric(metrics, **where):
    return [m for m in metrics if all(m[k] == v for k, v in where.items())]


def plot_all(metrics, records_by, checks, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["svg.hashsalt"] = "p4c1"
    plt.rcParams["svg.fonttype"] = "none"  # keep labels as searchable text
    sources = sorted({k[0] for k in records_by})
    sets = [k for k in records_by]

    # 1. Calibration of P(own fill | arrival on a quoted side).
    cols = 4
    nrows = math.ceil(len(sets) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(14, 3.6 * nrows), squeeze=False)
    for ax in axes.flat[len(sets) :]:
        ax.set_visible(False)
    for ax, (source, cohort, name) in zip(axes.flat, sorted(sets)):
        rows = _metric(
            metrics,
            source=source,
            cohort=cohort,
            record_set=name,
            group="calibration_bin",
        )
        bins = sorted({r["group_value"] for r in rows})
        for b in bins:
            get = {r["metric"]: r for r in rows if r["group_value"] == b}
            obs = get["observed_own_fill_given_arrival"]
            x = get["mean_predicted_own_fill_given_arrival"]["estimate"]
            colour = "0.6" if obs["sparse"] else "C0"
            ax.errorbar(
                x,
                obs["estimate"],
                yerr=None
                if obs["ci_low"] is None
                else [
                    [obs["estimate"] - obs["ci_low"]],
                    [obs["ci_high"] - obs["estimate"]],
                ],
                fmt="o",
                color=colour,
                ms=4,
            )
            ax.plot(
                x, get["mean_true_own_fill_given_arrival"]["estimate"], "x", color="C3"
            )
        top = min(
            1.0,
            0.05
            + max(
                [r["ci_high"] for r in rows if r["ci_high"] is not None]
                + [r["estimate"] for r in rows],
                default=1.0,
            ),
        )
        ax.plot([0, top], [0, top], "k:", lw=0.8)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_title(f"{source}\n{cohort}, {name}", fontsize=8)
        ax.set_xlabel("predicted P(own fill | arrival, quoted side)", fontsize=7)
    for row_axes in axes:
        row_axes[0].set_ylabel(
            "observed (o, 95% CI clustered by run)\nand true (x)", fontsize=8
        )
    fig.suptitle(
        "Held-out calibration of the learner's fill model (grey: fewer than 20 records)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "prediction_calibration.svg", metadata={"Date": None})
    plt.close(fig)

    # 2. Error by own quote offset and side.
    fig, axes = plt.subplots(
        len(sources), 1, figsize=(12, 3.2 * len(sources)), squeeze=False
    )
    for ax, source in zip(axes[:, 0], sources):
        rows = _metric(
            metrics,
            source=source,
            group="own_offset",
            metric="mean_error_pred_minus_true",
        )
        labels = sorted({r["group_value"] for r in rows})
        series = sorted({(r["cohort"], r["record_set"]) for r in rows})
        width = 0.8 / max(1, len(series))
        labelled = set()
        labelled_dots = False
        for i, (cohort, name) in enumerate(series):
            for j, label in enumerate(labels):
                hit = [
                    r
                    for r in rows
                    if r["cohort"] == cohort
                    and r["record_set"] == name
                    and r["group_value"] == label
                ]
                if hit:
                    r = hit[0]
                    ax.bar(
                        j + i * width,
                        r["estimate"],
                        width,
                        color=f"C{i}",
                        alpha=0.35 if r["sparse"] else 1.0,
                        label=f"{cohort}, {name}"
                        if (cohort, name) not in labelled
                        else None,
                    )
                    labelled.add((cohort, name))
                    # One dot per training run: pooled bars can hide seeds
                    # that disagree in sign.
                    seeds = defaultdict(list)
                    for rec in records_by.get((source, cohort, name), []):
                        c = rec["choice"]
                        if c is not None and f"{c['side']} {c['own_offset']}" == label:
                            seeds[rec["run"]].append(c["pred"] - c["true"])
                    ax.plot(
                        [j + i * width] * len(seeds),
                        [float(np.mean(v)) for v in seeds.values()],
                        "k.",
                        ms=3,
                        label="single run" if not labelled_dots else None,
                    )
                    labelled_dots = True
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks([j + 0.4 - width / 2 for j in range(len(labels))])
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("predicted - true\nP(own fill | arrival)", fontsize=8)
        ax.set_title(
            f"{source}: error by own quoted offset and side (bars: pooled; dots: single runs; pale: < 20 records)",
            fontsize=9,
        )
        ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out / "prediction_error_by_quote.svg", metadata={"Date": None})
    plt.close(fig)

    # 3. Error by own inventory.
    fig, axes = plt.subplots(
        len(sources), 1, figsize=(10, 3.2 * len(sources)), squeeze=False
    )
    for ax, source in zip(axes[:, 0], sources):
        rows = _metric(metrics, source=source, group="own_inventory")
        series = sorted({(r["cohort"], r["record_set"]) for r in rows})
        for i, (cohort, name) in enumerate(series):
            mine = [
                r for r in rows if r["cohort"] == cohort and r["record_set"] == name
            ]
            qs = sorted({r["group_value"] for r in mine})
            err = [
                next(
                    r
                    for r in mine
                    if r["group_value"] == q
                    and r["metric"] == "mean_error_pred_minus_true"
                )
                for q in qs
            ]
            ax.plot(
                [q + 0.05 * i for q in qs],
                [e["estimate"] for e in err],
                "o-",
                color=f"C{i}",
                label=f"{cohort}, {name}",
                ms=4,
            )
            for q, e in zip(qs, err):
                if e["sparse"]:
                    ax.plot(
                        q + 0.05 * i,
                        e["estimate"],
                        "o",
                        mfc="white",
                        color=f"C{i}",
                        ms=6,
                    )
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("own inventory before the trade")
        ax.set_xticks(range(-2, 3))
        ax.set_ylabel("predicted - true\nP(own fill | arrival)", fontsize=8)
        ax.set_title(
            f"{source}: error by inventory (open markers: < 20 records)", fontsize=9
        )
        ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out / "prediction_error_by_inventory.svg", metadata={"Date": None})
    plt.close(fig)

    # 4. Fit fallback frequency.
    fig, ax = plt.subplots(figsize=(10, 3.5))
    groups = sorted(checks["fallbacks"])
    reasons = sorted({k for c in checks["fallbacks"].values() for k in c})
    bottom = np.zeros(len(groups))
    for i, reason in enumerate(reasons):
        shares = np.array(
            [
                checks["fallbacks"][g][reason]
                / max(1, sum(checks["fallbacks"][g].values()))
                for g in groups
            ]
        )
        ax.bar(range(len(groups)), shares, bottom=bottom, color=f"C{i}", label=reason)
        bottom += shares
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(
        [
            f"{s}\n{c}\n({sum(checks['fallbacks'][(s, c)].values())} refits)"
            for s, c in groups
        ],
        fontsize=7,
    )
    ax.set_ylabel("share of refits")
    ax.set_title(
        "Fit outcome at each training refit (accepted = rung 0; others fall back)",
        fontsize=9,
    )
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out / "fit_fallbacks.svg", metadata={"Date": None})
    plt.close(fig)


def write_metrics(path, metrics):
    with path.open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument(
        "--pilot", action="append", default=[], help="B attempt folder or zip"
    )
    parser.add_argument(
        "--label", action="append", default=[], help="label per --pilot"
    )
    parser.add_argument("--no-fixed-opponent", action="store_true")
    parser.add_argument("--no-preflight", action="store_true")
    args = parser.parse_args(argv)
    runs = []
    if not args.no_fixed_opponent:
        runs += generate_fixed_opponent_runs()
    if not args.no_preflight:
        runs += load_pilot(PREFLIGHT, "p4b1_preflight")
    labels = args.label + [
        f"pilot_{i}" for i in range(len(args.label), len(args.pilot))
    ]
    for path, label in zip(args.pilot, labels):
        runs += load_pilot(path, label)
    problems = validate_all(runs)
    if problems:
        # Fail fast: no metrics or plots are published from unusable records.
        print("integrity checks failed; nothing was written:", file=sys.stderr)
        for run_id, issues in problems.items():
            for issue in issues:
                print(f"  {run_id}: {issue}", file=sys.stderr)
        return 1
    print(f"integrity: {len(runs)} runs passed every check, including replay")
    metrics, checks, records_by = analyze(runs)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_metrics(out / "prediction_metrics.csv", metrics)
    plot_all(metrics, records_by, checks, out)
    leaks = checks["leak"]
    bell = checks["bellman"]
    print(
        f"leak check: {sum(c['fit_counts_equal_training_only'] for c in leaks)}/{len(leaks)} "
        f"model seats fit exactly the training rows; "
        f"{sum(c['fit_counts_equal_with_heldout'] for c in leaks)} also match with held-out rows; "
        f"{sum(c['shared_episode_ids'] for c in leaks)} shared episode IDs"
    )
    print(
        f"bellman: {len(bell)} states, max |Q_agent - Q_direct| "
        f"{max(b['max_abs_q_agent_minus_direct'] for b in bell):.2e}, "
        f"{sum(b['action_greedy_under_direct'] for b in bell)}/{len(bell)} actions greedy"
    )
    for (source, cohort, name), recs in sorted(records_by.items()):
        ex = np.mean([r["ll_pred"] - r["ll_true"] for r in recs])
        ch = [r["choice"] for r in recs if r["choice"]]
        print(
            f"{source:<15} {cohort:<13} {name:<17} records {len(recs):>6}  "
            f"excess log loss {ex:+.4f}  mean |error| P(own|arrival) "
            f"{np.mean([abs(c['pred'] - c['true']) for c in ch]) if ch else float('nan'):.4f}"
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

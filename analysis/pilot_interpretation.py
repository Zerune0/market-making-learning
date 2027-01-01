"""P4-C2: pilot interpretation tables, figures and model-planning diagnostics.

    python scripts/rehearse_pilots.py                      # rehearsal bundle
    python analysis/pilot_interpretation.py --pilot results/pilots/crehearsal1 --label c_rehearsal
    python analysis/pilot_interpretation.py --pilot results/pilots/<attempt> --label pilot_batch_0

Every source first passes P4-C1's integrity checks (status, counts, keys,
frozen invariants and a replay of the frozen evaluation); any failure writes
nothing and exits 1. All values describe the **frozen evaluation** phase,
attributed by learner (Model or Q), never by seat.

Outputs (``results/pilots/interpretation/<label>`` or ``--output-dir``)
----------------------------------------------------------------------
- ``pilot_summary.csv``: one row per run and seat: raw and penalized returns,
  quotes, executions, inventory occupancy, state coverage during training,
  and for model seats fill-prediction error, fit fallbacks, value-prediction
  gap, Bellman residual and the known-versus-estimated decision comparison.
- ``pilot_comparisons.csv``: Model minus Q in each mixed run, paired by
  frozen episode, with episode standard errors.
- ``pilot_pooled_comparisons.csv``: Model minus Q pooled over seeds, one
  value per random stream (a run and its seat swap are one stream), with a
  t interval over streams and the number of streams favouring Model.
- ``pilot_seed_level.csv``: the seat rows averaged to one row per seed,
  pairing and learner (what the figures plot).
- ``pilot_transition_checks.csv``: every model seat's transition rows and
  masks, and its worst-predicted held-out transitions.
- ``pilot_returns.svg``, ``pilot_inventory.svg``, ``pilot_quotes_executions.svg``,
  ``pilot_mechanism_checks.svg``: seed-level figures (one point per seed);
  the returns figure shows raw profit and penalized return.
"""

import argparse
import csv
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import prediction_diagnostics as p4c1  # noqa: E402

from qd2.agents.model_based import (  # noqa: E402
    OUTCOMES,
    backward,
    marginal,
    outcome_tensor,
    transition_rows,
)

OUT = ROOT / "results/pilots"
DEALERS = p4c1.DEALERS
MARKETS = {"no_inventory_diagnostic": "no inventory", "inventory_smoke": "inventory"}
SUMMARY_KEYS = (
    "profit",
    "reward_sum",
    "discounted_return",
    "quoted_spread",
    "executed_spread",
    "fills",
    "mean_q2",
    "boundary_occupancy",
)
WORST_TRANSITIONS = 3  # per model seat
TOL = 1e-12


def r6(x):
    return (
        None
        if x is None or (isinstance(x, float) and math.isnan(x))
        else round(float(x), 6) + 0.0  # no "-0.0"
    )


def mean_se(values):
    v = np.array([x for x in values if x is not None], float)
    if len(v) == 0:
        return None, None, 0
    se = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None
    return float(v.mean()), se, len(v)


# ------------------------------------------------------------------ loading
def _files(path):
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            return {
                n: z.read(n).decode("utf-8")
                for n in z.namelist()
                if n.endswith("summary.jsonl")
            }
    return {
        str(p.relative_to(path)).replace("\\", "/"): p.read_text("utf-8")
        for p in path.rglob("summary.jsonl")
    }


def load(path, label):
    """P4-C1's runs plus each run's episode summaries."""
    runs = p4c1.load_pilot(path, label)
    summaries = {}
    for name, text in _files(path).items():
        summaries[name.rsplit("/", 2)[-2]] = [
            json.loads(line) for line in text.splitlines()
        ]
    for run in runs:
        run["summaries"] = summaries.get(run["run_id"], [])
    return runs


def _recomputed(rows, dealer):
    """The summary values this analysis uses, rebuilt from raw rows."""
    steps = [r["dealers"][dealer] for r in rows]
    q = [x["q_after_execution"] for x in steps]
    return {
        "profit": math.fsum(x["profit"] for x in steps),
        "reward_sum": math.fsum(x["reward"] for x in steps),
        "fills": sum(bool(x["fill"]) for x in steps),
        "mean_q2": sum(v * v for v in q) / len(q),
        "boundary_occupancy": sum(abs(v) == 2 for v in q) / len(q),
    }


def check_summaries(run):
    """Summaries must match the validated raw rows: one per episode and phase,
    and their profit, reward, fills and inventory values recomputed from the
    rows (tolerance 1e-9 relative)."""
    problems = []
    for phase, spec in run["phases"].items():
        got = [s for s in run["summaries"] if s["mode"] == spec["mode"]]
        if sorted(s["episode"] for s in got) != list(range(spec["episodes"] or 0)):
            problems.append(f"{phase}: episode summaries do not match the rows")
            continue
        by_episode = {}
        for r in run["sets"][phase]:
            by_episode.setdefault(r["episode"], []).append(r)
        for s in got:
            rows = by_episode.get(s["episode"], [])
            for dealer in DEALERS:
                for key, value in _recomputed(rows, dealer).items():
                    saved = s["dealers"][dealer][key]
                    if not math.isclose(saved, value, rel_tol=1e-9, abs_tol=1e-9):
                        problems.append(
                            f"{phase} episode {s['episode']} {dealer}: summary "
                            f"{key} {saved} != {value} from the raw rows"
                        )
                        break
    return problems


# ----------------------------------------------------------- per-seat values
def inventory_occupancy(rows, dealer):
    counts = Counter(r["dealers"][dealer]["state"][0] for r in rows)
    n = sum(counts.values())
    return {q: counts[q] / n for q in range(-2, 3)}


def coverage(rows, dealer, horizon):
    """Training coverage: (q_self, q_opp, h) states and (state, action) pairs
    seen, steps at the own inventory limit, and own fills (the fill-fit data)."""
    states = Counter(tuple(r["dealers"][dealer]["state"]) for r in rows)
    pairs = {
        (tuple(r["dealers"][dealer]["state"]), r["dealers"][dealer]["effective_id"])
        for r in rows
    }
    total = 25 * horizon
    limit = sum(v for s, v in states.items() if abs(s[0]) == 2)
    return {
        "states_visited_share": len(states) / total,
        "states_visited_10_plus_share": sum(v >= 10 for v in states.values()) / total,
        "state_action_pairs_seen": len(pairs),
        "training_steps_at_own_limit_share": limit / max(1, sum(states.values())),
        "training_fills": sum(bool(r["dealers"][dealer]["fill"]) for r in rows),
    }


def true_fill(config):
    s = config["simulator_private"]
    return {
        "alpha": s["fill_intercept"],
        "beta": s["fill_sensitivity"],
        "p_arrival": s["arrival_probability"],
        "p_buy": s["customer_buy_probability"],
    }


def decision_comparison(agent, config, rows):
    """Known fill law vs estimated, same opponent belief, at visited states.

    The rival learns, so there is no fixed true opponent: both plans use the
    learner's own opponent belief. The comparison isolates the fill estimate.
    """
    pub = config["public_config"]
    belief = agent.opponent.tensor(agent._plan_inputs["opponent_counts"])
    _, q_known = backward(pub, true_fill(config), belief)
    seen = {}
    for r in rows:
        info = r["dealers"][agent.dealer_id]
        seen.setdefault(tuple(info["state"]), info["action_id"])
    agree, losses, examples = 0, [], []
    for (q1, q2, h), action in sorted(seen.items()):
        known = q_known[h, q1 + 2, q2 + 2]
        est = agent.Q[h, q1 + 2, q2 + 2]
        best_known = set(np.flatnonzero(known >= known.max() - TOL))
        best_est = set(np.flatnonzero(est >= est.max() - TOL))
        agree += bool(best_known & best_est)
        loss = float(known.max() - known[action])
        losses.append(loss)
        examples.append((loss, (q1, q2, h), action, known, est))
    # Round before ranking: equal losses differ by ~1e-17 across machines.
    worst = max(examples, key=lambda e: (round(e[0], 12), e[1]))
    return {
        "decision_states": len(seen),
        "decision_agreement_share": agree / len(seen),
        "known_model_loss_mean": float(np.mean(losses)),
        "known_model_loss_max": max(losses),
        "worst": worst,
    }


def transition_check(agent, config):
    """Row sums and masks of the plan's transitions at every time step."""
    pub = config["public_config"]
    fill = agent._plan_inputs["fill"]
    pi = agent.opponent.tensor(agent._plan_inputs["opponent_counts"])
    T = outcome_tensor(pub, fill)
    masked = {
        "own_buys": (4, None),
        "own_sells": (0, None),
        "rival_buys": (None, 4),
        "rival_sells": (None, 0),
    }
    worst, rows_checked, violations = 0.0, 0, 0
    for h in range(1, pub["horizon"] + 1):
        P = marginal(T, pi[h])
        rows = transition_rows(pub, fill, pi, h)
        worst = max(worst, max(abs(sum(r["next"].values()) - 1) for r in rows))
        rows_checked += len(rows)
        for name, (i, j) in masked.items():
            o = OUTCOMES.index(name)
            block = P[i, :, :, o] if i is not None else P[:, j, :, o]
            violations += int(np.count_nonzero(block))
    return {
        "transition_rows": rows_checked,
        "max_abs_row_sum_minus_1": worst,
        "masked_outcomes_with_positive_probability": violations,
    }


def seat_rows(run):
    plan, config = run["plan"], run["config"]
    horizon = config["public_config"]["horizon"]
    frozen = run["sets"]["frozen_evaluation"]
    training = run["sets"]["training"]
    episodes = [s for s in run["summaries"] if s["mode"] == "frozen_evaluation"]
    out, transitions = [], []
    for dealer in DEALERS:
        learner = plan[dealer]
        row = {
            "source": run["source"],
            "market": MARKETS.get(plan["scenario"], plan["scenario"]),
            "pairing": plan["pairing"],
            "swap": bool(plan["swap_of"]),
            "seed_batch": plan["batch"],
            "run_id": run["run_id"],
            "stream": run["stream"],
            "seat": dealer,
            "learner": learner,
            "rival": plan[p4c1.other(dealer)],
            "training_episodes": plan["training"],
            "frozen_episodes": len(episodes),
        }
        for key in SUMMARY_KEYS:
            m, se, n = mean_se(s["dealers"][dealer][key] for s in episodes)
            row[f"{key}_mean"], row[f"{key}_se"] = r6(m), r6(se)
            if key == "executed_spread":
                row["episodes_with_fills"] = n
        occ = inventory_occupancy(frozen, dealer)
        for q in range(-2, 3):
            row[f"inventory_share_{q}"] = r6(occ[q])
        for key, value in coverage(training, dealer, horizon).items():
            row[key] = value if isinstance(value, int) else r6(value)
        keys = (
            "fill_abs_error_mean",
            "fill_error_mean",
            "excess_log_loss",
            "fit_fallback_share",
            "believed_start_value",
            "value_prediction_gap",
            "bellman_max_residual",
            "decision_states",
            "decision_agreement_share",
            "known_model_loss_mean",
            "known_model_loss_max",
        )
        row.update(dict.fromkeys(keys))
        if dealer in run["models"]:
            agent = p4c1.frozen_learner(run["models"][dealer])
            recs = p4c1.evaluate_records(run, dealer, agent, "frozen_evaluation")
            choices = [r["choice"] for r in recs if r["choice"]]
            reasons, _ = p4c1.fallback_counts(run, dealer)
            total = sum(reasons.values())
            dec = decision_comparison(agent, config, frozen)
            believed = float(agent.V[horizon, 2, 2])
            realized, _, _ = mean_se(
                s["dealers"][dealer]["discounted_return"] for s in episodes
            )
            start_flat = all(
                tuple(r["dealers"][dealer]["state"][:2]) == (0, 0)
                for r in frozen
                if r["step"] == 0
            )
            row.update(
                fill_abs_error_mean=r6(
                    np.mean([abs(c["pred"] - c["true"]) for c in choices])
                )
                if choices
                else None,
                fill_error_mean=r6(np.mean([c["pred"] - c["true"] for c in choices]))
                if choices
                else None,
                excess_log_loss=r6(
                    np.mean([r["ll_pred"] - r["ll_true"] for r in recs])
                ),
                fit_fallback_share=r6(1 - reasons.get("accepted", 0) / total)
                if total
                else None,
                believed_start_value=r6(believed),
                value_prediction_gap=r6(believed - realized) if start_flat else None,
                bellman_max_residual=repr(
                    max(
                        b["max_abs_q_agent_minus_direct"]
                        for b in p4c1.bellman_checks(run, dealer, agent)
                    )
                ),
                decision_states=dec["decision_states"],
                decision_agreement_share=r6(dec["decision_agreement_share"]),
                known_model_loss_mean=r6(dec["known_model_loss_mean"]),
                known_model_loss_max=r6(dec["known_model_loss_max"]),
            )
            tc = transition_check(agent, config)
            loss, state, action, known, est = dec["worst"]
            transitions.append(
                {
                    "source": run["source"],
                    "run_id": run["run_id"],
                    "seat": dealer,
                    "check": "plan_transitions",
                    "detail": f"{tc['transition_rows']} rows",
                    "value": repr(tc["max_abs_row_sum_minus_1"]),
                    "masked_outcomes_with_positive_probability": tc[
                        "masked_outcomes_with_positive_probability"
                    ],
                }
            )
            transitions.append(
                {
                    "source": run["source"],
                    "run_id": run["run_id"],
                    "seat": dealer,
                    "check": "largest_known_model_decision_loss",
                    "detail": (
                        f"state {state} action {action}; known Q "
                        f"{[round(float(x), 4) for x in known]}; estimated Q "
                        f"{[round(float(x), 4) for x in est]}"
                    ),
                    "value": r6(loss),
                    "masked_outcomes_with_positive_probability": None,
                }
            )
            ranked = sorted(  # ties (common) broken by time, not float noise
                recs, key=lambda r: (-round(r["tv"], 12), r["episode"], -r["h"])
            )
            for rec in ranked[:WORST_TRANSITIONS]:
                transitions.append(
                    {
                        "source": run["source"],
                        "run_id": run["run_id"],
                        "seat": dealer,
                        "check": "worst_predicted_transition",
                        "detail": (
                            f"q_self {rec['q_self']} h {rec['h']}; predicted P(own fill) "
                            f"{rec['p_own_pred']:.4f}, true {rec['p_own_true']:.4f}"
                        ),
                        "value": r6(rec["tv"]),
                        "masked_outcomes_with_positive_probability": None,
                    }
                )
        illegal = sum(
            r["dealers"][dealer]["action_id"] not in r["dealers"][dealer]["legal_ids"]
            for r in frozen + training
        )
        row["illegal_actions"] = illegal
        out.append(row)
    return out, transitions


def paired_comparison(run):
    """Model minus Q in a mixed run, paired by frozen episode."""
    plan = run["plan"]
    seats = {plan[d]: d for d in DEALERS}
    if set(seats) != {"Model", "Q"}:
        return None
    episodes = [s for s in run["summaries"] if s["mode"] == "frozen_evaluation"]
    row = {
        "source": run["source"],
        "market": MARKETS.get(plan["scenario"], plan["scenario"]),
        "run_id": run["run_id"],
        "stream": run["stream"],
        "swap": bool(plan["swap_of"]),
        "seed_batch": plan["batch"],
        "model_seat": seats["Model"],
        "episodes": len(episodes),
    }
    for key in COMPARED:
        m, se, n = mean_se(_episode_diffs(run, key))
        row[f"model_minus_q_{key}"], row[f"model_minus_q_{key}_se"] = r6(m), r6(se)
        row[f"model_minus_q_{key}_n"] = n
    return row


COMPARED = (
    "profit",
    "reward_sum",
    "quoted_spread",
    "executed_spread",
    "fills",
    "mean_q2",
    "boundary_occupancy",
)


def _episode_diffs(run, key):
    plan = run["plan"]
    seats = {plan[d]: d for d in DEALERS}
    return [
        s["dealers"][seats["Model"]][key] - s["dealers"][seats["Q"]][key]
        for s in run["summaries"]
        if s["mode"] == "frozen_evaluation"
        and s["dealers"][seats["Model"]][key] is not None
        and s["dealers"][seats["Q"]][key] is not None
    ]


def pooled_comparisons(runs):
    """Model minus Q pooled over seeds, one value per random stream.

    A run and its seat swap share a stream (same seed), so they are averaged
    into one value first; the interval is a t interval over streams (G - 1
    degrees of freedom). With three streams it is wide by design: the pilot
    reports the direction of each seed, not a significance claim.
    """
    out = []
    mixed = [r for r in runs if {r["plan"][d] for d in DEALERS} == {"Model", "Q"}]
    for source in sorted({r["source"] for r in mixed}):
        for market in sorted({r["plan"]["scenario"] for r in mixed}):
            group = [
                r
                for r in mixed
                if r["source"] == source and r["plan"]["scenario"] == market
            ]
            if not group:
                continue
            for key in COMPARED:
                streams = {}
                for r in group:
                    d = _episode_diffs(r, key)
                    if d:
                        streams.setdefault(r["stream"], []).append(float(np.mean(d)))
                values = [float(np.mean(v)) for _, v in sorted(streams.items())]
                G = len(values)
                mean = float(np.mean(values)) if values else None
                se = float(np.std(values, ddof=1) / math.sqrt(G)) if G > 1 else None
                half = p4c1.critical(G) * se if se is not None else None
                out.append(
                    {
                        "source": source,
                        "market": MARKETS.get(market, market),
                        "quantity": f"model_minus_q_{key}",
                        "streams": G,
                        "runs": len(group),
                        "stream_values": " ".join(f"{v:+.6f}" for v in values),
                        "mean": r6(mean),
                        "se_over_streams": r6(se),
                        "ci95_low": r6(mean - half) if half is not None else None,
                        "ci95_high": r6(mean + half) if half is not None else None,
                        "positive_streams": sum(v > 0 for v in values),
                    }
                )
    return out


# -------------------------------------------------------------------- plots
SEED_METRICS = (
    "profit_mean",
    "reward_sum_mean",
    "quoted_spread_mean",
    "executed_spread_mean",
    "fills_mean",
    "mean_q2_mean",
    "boundary_occupancy_mean",
) + tuple(f"inventory_share_{q}" for q in range(-2, 3))


def seed_rows(seats):
    """One row per seed, pairing (a swap is its own group) and learner.

    In Q-Q and Model-Model both seats belong to one learner and one seed, so
    they are averaged: the figures then show one point per seed, and the
    swap of a mixed run stays separate. Executed spread averages only seats
    that filled; ``seats`` says how many seats went into each row.
    """
    groups = {}
    for s in seats:
        key = (
            s["source"],
            s["market"],
            s["pairing"] + (" (swap)" if s["swap"] else ""),
            s["learner"],
            s["seed_batch"],
        )
        groups.setdefault(key, []).append(s)
    out = []
    for (source, market, pairing, learner, seed), group in groups.items():
        row = {
            "source": source,
            "market": market,
            "pairing": pairing,
            "learner": learner,
            "seed_batch": seed,
            "seats": len(group),
        }
        for metric in SEED_METRICS:
            values = [g[metric] for g in group if g[metric] is not None]
            row[metric] = r6(np.mean(values)) if values else None
        out.append(row)
    return out


def plots(seeds, comparisons, out, label):
    """Seed-level figures: takes ``seed_rows`` output, never seat rows."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["svg.hashsalt"] = "p4c2"
    plt.rcParams["svg.fonttype"] = "none"
    tag = f"{label}: provisional pilot interpretation, frozen evaluation"
    note = (
        "one dot per seed (in Q-Q and Model-Model the two seats of a seed are "
        "averaged); blue Model, orange Q; bar = mean over seeds"
    )
    markets = [
        m for m in ("no inventory", "inventory") if any(s["market"] == m for s in seeds)
    ]

    def groups(market):
        keys = []
        for s in seeds:
            k = (s["pairing"], s["learner"])
            if s["market"] == market and k not in keys:
                keys.append(k)
        return keys

    def values(market, pairing, learner, metric):
        return [
            s[metric]
            for s in seeds
            if s["market"] == market
            and s["pairing"] == pairing
            and s["learner"] == learner
            and s[metric] is not None
        ]

    def panel(ax, market, metric, ylabel, zero=True):
        keys = groups(market)
        for i, (pairing, learner) in enumerate(keys):
            vals = values(market, pairing, learner, metric)
            colour = "C0" if learner == "Model" else "C1"
            ax.plot([i] * len(vals), vals, "o", color=colour, alpha=0.8, ms=5)
            if vals:
                ax.plot(
                    [i - 0.25, i + 0.25], [np.mean(vals)] * 2, "-", color=colour, lw=2
                )
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([f"{p}\n{lrn}" for p, lrn in keys], fontsize=6)
        ax.set_ylabel(ylabel, fontsize=8)
        if zero:
            ax.axhline(0, color="k", lw=0.5)

    def grid(rows, name, title, zero=True, height=3.6):
        fig, axes = plt.subplots(
            len(rows),
            len(markets),
            figsize=(6 * len(markets), height * len(rows) + 0.6),
            squeeze=False,
        )
        for r, (metric, ylabel) in enumerate(rows):
            for c, market in enumerate(markets):
                panel(axes[r][c], market, metric, ylabel, zero)
                if r == 0:
                    axes[r][c].set_title(f"{market} market", fontsize=9)
        fig.suptitle(f"{title}\n{tag}\n{note}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / name, metadata={"Date": None})
        plt.close(fig)

    grid(
        (
            ("profit_mean", "raw profit per episode"),
            ("reward_sum_mean", "penalized return per episode"),
        ),
        "pilot_returns.svg",
        "Raw profit and penalized return by pairing and learner",
    )
    grid(
        (
            ("quoted_spread_mean", "quoted spread"),
            ("executed_spread_mean", "executed spread (episodes with fills)"),
            ("fills_mean", "fills per episode"),
        ),
        "pilot_quotes_executions.svg",
        "Quotes and executions by pairing and learner",
        zero=False,
        height=2.6,
    )
    # Inventory occupancy: one line per seed.
    fig, ax = plt.subplots(figsize=(9, 3.8))
    keys = groups("inventory")
    for i, (pairing, learner) in enumerate(keys):
        for s in seeds:
            if (s["market"], s["pairing"], s["learner"]) != (
                "inventory",
                pairing,
                learner,
            ):
                continue
            ax.plot(
                np.arange(-2, 3) + 6 * i,
                [s[f"inventory_share_{q}"] for q in range(-2, 3)],
                "-o",
                ms=3,
                color="C0" if learner == "Model" else "C1",
                alpha=0.7,
            )
        ax.text(
            6 * i,
            -0.2,
            f"{pairing}: {learner}",
            ha="center",
            fontsize=8,
            transform=ax.get_xaxis_transform(),
        )
    ax.set_xticks([q + 6 * i for i in range(len(keys)) for q in range(-2, 3)])
    ax.set_xticklabels([str(q) for _ in keys for q in range(-2, 3)], fontsize=6)
    ax.set_ylabel("share of frozen periods", fontsize=8)
    ax.set_title(
        "Inventory occupancy (own inventory -2..2), one line per seed "
        f"(two seats of a seed averaged in Q-Q and Model-Model)\n{tag}",
        fontsize=8,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24)
    fig.savefig(out / "pilot_inventory.svg", metadata={"Date": None})
    plt.close(fig)
    # Mechanism checks: Model - Q return gap against candidate explanations.
    inv = [c for c in comparisons if c["market"] == "inventory"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (key, xlabel) in zip(
        axes,
        (
            ("model_minus_q_mean_q2", "Model - Q mean q^2 (inventory risk)"),
            ("model_minus_q_executed_spread", "Model - Q executed spread"),
            ("model_minus_q_fills", "Model - Q fills per episode"),
        ),
    ):
        for c in inv:
            ax.errorbar(
                c[key],
                c["model_minus_q_reward_sum"],
                xerr=c[f"{key}_se"],
                yerr=c["model_minus_q_reward_sum_se"],
                fmt="o",
                color="C2",
            )
            ax.annotate(
                f"seed {c['seed_batch']}",
                (c[key], c["model_minus_q_reward_sum"]),
                fontsize=7,
            )
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel(xlabel, fontsize=8)
    axes[0].set_ylabel("Model - Q penalized return\nper episode (± 1 SE)", fontsize=8)
    fig.suptitle(
        f"Inventory market: does the return gap coincide with a mechanism?\n{tag}",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "pilot_mechanism_checks.svg", metadata={"Date": None})
    plt.close(fig)


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


NOISE = ("bellman_max_residual",)  # unrounded float residuals, ~1e-16 per machine


def fingerprint(path):
    """sha256 of a CSV without its unrounded residual fields (which differ by
    ~1e-16 across machines); line endings do not matter."""
    import hashlib

    digest = hashlib.sha256()
    for row in csv.DictReader(path.open(encoding="utf-8", newline="")):
        if row.get("check") == "plan_transitions":
            row["value"] = ""
        digest.update(
            ",".join(v for k, v in row.items() if k not in NOISE).encode() + b"\n"
        )
    return digest.hexdigest()[:16]


def analyze(runs):
    seats, comparisons, transitions = [], [], []
    for run in sorted(runs, key=lambda r: (r["source"], r["run_id"])):
        s, t = seat_rows(run)
        seats += s
        transitions += t
        c = paired_comparison(run)
        if c:
            comparisons.append(c)
    return seats, comparisons, transitions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--pilot", action="append", required=True, help="B attempt folder or zip"
    )
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument(
        "--output-dir", type=Path, help="default results/pilots/interpretation/<label>"
    )
    args = parser.parse_args(argv)
    labels = args.label + [
        f"pilot_{i}" for i in range(len(args.label), len(args.pilot))
    ]
    runs = []
    for path, label in zip(args.pilot, labels):
        runs += load(path, label)
    problems = p4c1.validate_all(runs)
    for run in runs:
        if not run.get("missing"):
            extra = check_summaries(run)
            if extra:
                problems.setdefault(f"{run['source']}/{run['run_id']}", []).extend(
                    extra
                )
    if problems:
        print("integrity checks failed; nothing was written:", file=sys.stderr)
        for key, issues in problems.items():
            for issue in issues:
                print(f"  {key}: {issue}", file=sys.stderr)
        return 1
    seats, comparisons, transitions = analyze(runs)
    out = args.output_dir or OUT / "interpretation" / "+".join(sorted(set(labels)))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "pilot_summary.csv", seats)
    write(out / "pilot_comparisons.csv", comparisons)
    write(out / "pilot_transition_checks.csv", transitions)
    write(out / "pilot_pooled_comparisons.csv", pooled_comparisons(runs))
    seeds = seed_rows(seats)
    write(out / "pilot_seed_level.csv", seeds)
    plots(seeds, comparisons, out, " + ".join(sorted(set(labels))))
    print(
        f"integrity: {len(runs)} runs passed; {len(seats)} seats, {len(comparisons)} mixed runs"
    )
    for c in comparisons:
        print(
            f"{c['market']:<12} seed {c['seed_batch']} {'swap ' if c['swap'] else '     '}"
            f"Model-Q penalized {c['model_minus_q_reward_sum']:+.3f} (SE {c['model_minus_q_reward_sum_se']}) "
            f"raw {c['model_minus_q_profit']:+.3f}  mean q2 {c['model_minus_q_mean_q2']:+.3f}"
        )
    for name in sorted(p.name for p in out.glob("pilot_*.csv")):
        print(f"fingerprint {name}: {fingerprint(out / name)}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

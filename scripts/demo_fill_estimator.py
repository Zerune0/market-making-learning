"""P3-C1 demonstration of the online fill estimator (src/qd2/models/fill.py).

Five parts, all written to results/validation/fill_estimator_demo.json:

A. Informative synthetic data. A2-format packets drawn from a *synthetic* law
   (alpha 0.3, beta 0.8, chosen here, not the simulator's) with random legal
   quotes and inventories, so offsets vary. The fit is compared with the
   synthetic truth and with two baselines on held-out data.
B. Low variation. The same law, but every quote at offset 2 (not identified),
   and a run where only 4% of quotes differ (identified, but wide).
C. Runner logs. B's runner on A's simulator (base config), a random-legal
   learner against each of A's P3-A1 fixed opponents, plus a fixed learner
   against a fixed opponent. The estimator reads each log row's ``feedback``.
   **Diagnostic only:** this script reads the true law from configs/base.json to
   score predictions afterwards; the estimator never sees it.
D. Failure cases: each documented fallback reason, with what the estimator used.
E. Robustness (P3-C1 review): a solver exception and a non-finite fit both fall
   back, every checkpoint is strict JSON, and incompatible checkpoints are
   rejected while the current estimator stays unchanged.

    python scripts/demo_fill_estimator.py
"""

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.agents.base import DEALERS  # noqa: E402
from qd2.agents.baselines import FixedAgent, RandomLegalAgent  # noqa: E402
from qd2.env import MarketEnvironment  # noqa: E402
from qd2.models.fill import FillEstimator, choice_probabilities  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402

OUTPUT = ROOT / "results/validation/fill_estimator_demo.json"
SYNTH = {"alpha": 0.3, "beta": 0.8, "p_arrival": 0.8, "p_buy": 0.5}
SEED = 20261227
BASE = json.loads((ROOT / "configs/base.json").read_text(encoding="utf-8"))
PUBLIC = BASE["public_config"]
OFFSETS = PUBLIC["offsets"]
# One or two active dealers. Side and dealer labels do not affect the maximum.
QUOTE_GRID = [(a,) for a in OFFSETS] + [(a, b) for a in OFFSETS for b in OFFSETS]


def r6(x):
    return round(float(x), 6)


# ------------------------------------------------------------- synthetic packets
def synthetic_packet(rng, ids, inventories):
    """One A2 feedback packet from the synthetic law (dealer_0 = own)."""
    masks = {
        d: {"bid": inventories[d] < 2, "ask": inventories[d] > -2} for d in DEALERS
    }
    quotes = {
        d: {
            "bid_offset": OFFSETS[ids[d] // 3],
            "ask_offset": OFFSETS[ids[d] % 3],
        }
        for d in DEALERS
    }
    packet = {
        "action_masks": masks,
        "realized_quotes": quotes,
        "opportunity_occurred": False,
        "order_side": None,
        "outcome": None,
    }
    if rng.random() >= SYNTH["p_arrival"]:
        return packet
    side = "buy" if rng.random() < SYNTH["p_buy"] else "sell"
    q = "ask" if side == "buy" else "bid"
    p = choice_probabilities(
        (SYNTH["alpha"], SYNTH["beta"]),
        [quotes[d][q + "_offset"] for d in DEALERS],
        [masks[d][q] for d in DEALERS],
    )
    u, winner = rng.random(), "no_trade"
    if u < p[0]:
        winner = "dealer_0"
    elif u < p[0] + p[1]:
        winner = "dealer_1"
    packet.update(opportunity_occurred=True, order_side=side, outcome=winner)
    return packet


def synthetic_stream(n, seed, vary=True, share_varied=1.0):
    rng = random.Random(seed)
    for _ in range(n):
        if vary and rng.random() < share_varied:
            ids = {d: rng.randrange(9) for d in DEALERS}
        else:
            ids = {d: 4 for d in DEALERS}  # offset 2 on both sides
        inventories = {d: rng.randint(-2, 2) for d in DEALERS}
        yield synthetic_packet(rng, ids, inventories)


def fit_stream(packets, **kwargs):
    est = FillEstimator(PUBLIC, "dealer_0", **kwargs)
    for packet in packets:
        est.observe(packet)
    est.refit()
    return est


def max_choice_error(theta, alpha, beta, quotes=QUOTE_GRID):
    worst = 0.0
    for offsets in quotes:
        enabled = [True] * len(offsets)
        fitted = choice_probabilities(theta, offsets, enabled)
        truth = choice_probabilities((alpha, beta), offsets, enabled)
        worst = max(worst, max(abs(x - y) for x, y in zip(fitted, truth)))
    return worst


def frequency_baseline_loss(train, test):
    """Held-out loss of a model that ignores quotes: outcome shares by #active."""
    counts = {}
    for (ds, y), c in train.items():
        key = len(ds)
        slot = counts.setdefault(key, [1.0] * (key + 1))  # add-one smoothing
        slot[-1 if y is None else y] += c
    total, n = 0.0, 0
    for (ds, y), c in test.items():
        slot = counts.get(len(ds), [1.0] * (len(ds) + 1))
        total -= c * math.log(slot[-1 if y is None else y] / sum(slot))
        n += c
    return total / n


# ------------------------------------------------------------------- part A
def part_a():
    train = fit_stream(synthetic_stream(3000, SEED))
    test = fit_stream(synthetic_stream(3000, SEED + 1))
    test_cells = test.fit_cells()
    s = train.status
    return {
        "synthetic_law": SYNTH,
        "training_periods": 3000,
        "status": s["status"],
        "reason": s["reason"],
        "choice_observations": s["n_fit_obs"],
        "fitted_alpha": r6(s["fitted_theta"][0]),
        "fitted_beta": r6(s["fitted_theta"][1]),
        "approx_se": [r6(x) for x in s["approx_se"]],
        "p_arrival_hat": r6(train.p_arrival),
        "p_buy_hat": r6(train.p_buy),
        "max_abs_choice_error_vs_synthetic_truth": r6(
            max_choice_error(train.theta, SYNTH["alpha"], SYNTH["beta"])
        ),
        "held_out_choice_log_loss": {
            "fitted": r6(train.choice_log_loss(test_cells)),
            "prior": r6(train.choice_log_loss(test_cells, train.prior)),
            "outcome_frequencies_ignoring_quotes": r6(
                frequency_baseline_loss(train.cells, test.cells)
            ),
            "synthetic_truth": r6(
                train.choice_log_loss(test_cells, (SYNTH["alpha"], SYNTH["beta"]))
            ),
        },
    }


# ------------------------------------------------------------------- part B
def part_b():
    constant = fit_stream(synthetic_stream(3000, SEED + 2, vary=False))
    sparse = fit_stream(synthetic_stream(600, SEED + 3, share_varied=0.04))
    at2 = choice_probabilities(constant.theta, (2, 2), (True, True))
    truth2 = choice_probabilities((SYNTH["alpha"], SYNTH["beta"]), (2, 2), (1, 1))
    return {
        "all_quotes_offset_2": {
            "choice_observations": constant.status["n_fit_obs"],
            "distinct_active_offsets": constant.status["distinct_active_offsets"],
            "status": constant.status["status"],
            "reason": constant.status["reason"],
            "fallback_rung": constant.status["fallback_rung"],
            "theta_used": [r6(x) for x in constant.theta],
            "note": "sensitivity cannot be identified when every offset is 2; the "
            "estimator keeps the grid prior instead of inventing a slope",
            "prior_vs_truth_at_offset_2_pair": {
                "used": [r6(x) for x in at2],
                "synthetic_truth": [r6(x) for x in truth2],
            },
        },
        "four_percent_varied": {
            "choice_observations": sparse.status["n_fit_obs"],
            "status": sparse.status["status"],
            "reason": sparse.status["reason"],
            "fitted_theta": [r6(x) for x in sparse.status["fitted_theta"]],
            "approx_se": [r6(x) for x in sparse.status["approx_se"]],
            "note": "accepted, but the slope's standard error is several times the "
            "informative run's; report the uncertainty, do not claim exact recovery",
        },
    }


# ------------------------------------------------------------------- part C
def part_c(episodes=40):
    truth = BASE["simulator_private"]  # scoring only, never given to the estimator
    t_alpha = truth["fill_intercept"] - math.log(truth["outside_weight"])
    t_beta = truth["fill_sensitivity"]
    matchups = {
        "random_legal_vs_fixed_narrow": (RandomLegalAgent(), FixedAgent(0)),
        "random_legal_vs_fixed_wide": (RandomLegalAgent(), FixedAgent(8)),
        "random_legal_vs_random_legal": (RandomLegalAgent(), RandomLegalAgent()),
        "fixed_mid_vs_fixed_narrow": (FixedAgent(4), FixedAgent(0)),
        "fixed_mid_vs_fixed_mid": (FixedAgent(4), FixedAgent(4)),
    }
    out = {}
    for name, (learner, opponent) in matchups.items():
        est = FillEstimator(PUBLIC, "dealer_0")
        refits = 0
        for rows, _ in run_episodes(
            MarketEnvironment(),
            {"dealer_0": learner, "dealer_1": opponent},
            BASE,
            run_id=f"p3c1-{name}",
            master_seed=SEED,
            episodes=episodes,
        ):
            for row in rows:
                refits += est.observe(row["feedback"], row["terminal"]) is not None
        s = est.status
        diagnostics = est.diagnostics()
        observed = {ds for ds, _, _ in est.fit_cells()}
        out[name] = {
            "periods": est.n_periods,
            "refits": refits,
            "fallback_rung_counts": diagnostics["fallback_rung_counts"],
            "choice_observations": diagnostics["n_fit_obs"],
            "distinct_active_offsets": diagnostics["distinct_active_offsets"],
            "status": s["status"],
            "reason": diagnostics["fit_reason"],
            "theta_used": [r6(x) for x in est.theta],
            "approx_se": [r6(x) for x in s.get("approx_se", [])] or None,
            "p_arrival_hat": r6(est.p_arrival),
            "p_buy_hat": r6(est.p_buy),
            "diagnostic_max_abs_choice_error_vs_true_law": r6(
                max_choice_error(est.theta, t_alpha, t_beta)
            ),
            "diagnostic_max_abs_choice_error_observed": (
                r6(max_choice_error(est.theta, t_alpha, t_beta, observed))
                if observed
                else None
            ),
        }
    return {
        "config": "configs/base.json",
        "episodes_per_matchup": episodes,
        "diagnostic_true_law_for_scoring": {"alpha": t_alpha, "beta": t_beta},
        "matchups": out,
    }


# ------------------------------------------------------------------- part D
def part_d():
    def case(label, cells, prior_fit=None):
        est = FillEstimator(PUBLIC, "dealer_0")
        if prior_fit is not None:  # establish an accepted fit first (rung 2 case)
            est.cells = dict(prior_fit)
            est.refit()
        est.cells = dict(cells)
        rec = est.refit()
        return {
            "case": label,
            "cells": [[list(ds), y, c] for (ds, y), c in cells.items()],
            "reason": rec["reason"],
            "status": rec["status"],
            "fallback_rung": rec["fallback_rung"],
            "fitted_theta": [r6(x) for x in rec.get("fitted_theta", [])] or None,
            "theta_used": [r6(x) for x in rec["theta_used"]],
            "all_probabilities_finite": all(
                math.isfinite(p)
                for p in choice_probabilities(est.theta, (1, 3), (True, True))
            ),
        }

    good = {((1,), 0): 14, ((1,), None): 10, ((3,), 0): 5, ((3,), None): 15}
    return [
        case("too few observations", {((1,), 0): 4, ((3,), None): 5}),
        case(
            "one active offset",
            {((2,), 0): 12, ((2,), None): 18, ((2, 2), 1): 9},
        ),
        case(
            "wider quotes fill more (slope out of bounds)",
            {((1,), 0): 2, ((1,), None): 28, ((3,), 0): 25, ((3,), None): 5},
        ),
        case(
            "out of bounds after an accepted fit (keeps last accepted)",
            {((1,), 0): 2, ((1,), None): 28, ((3,), 0): 25, ((3,), None): 5},
            prior_fit=good,
        ),
    ]


# ------------------------------------------------------------------- part E
def part_e():
    from unittest import mock

    import numpy as np

    import qd2.models.fill as fill

    def strict(state):
        return json.loads(json.dumps(state, allow_nan=False))

    def informative(seed=SEED + 4, n=200):
        est = FillEstimator(PUBLIC, "dealer_0")
        for p in synthetic_stream(n, seed):
            est.observe(p)
        return est

    out = {}

    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError("Singular matrix")

    est = informative()
    accepted = [r6(x) for x in est.theta]
    with mock.patch.object(fill.np.linalg, "solve", singular):
        rec = est.refit()
    out["solver_exception"] = {
        "reason": rec["reason"],
        "fallback_rung": rec["fallback_rung"],
        "solver_error": rec["solver_error"],
        "theta_used": [r6(x) for x in rec["theta_used"]],
        "previous_accepted_theta": accepted,
        "snapshot_strict_json": bool(strict(est.snapshot())),
    }

    def nan_fit(*args, **kwargs):
        return {
            "theta": np.array([math.nan, math.inf]),
            "converged": True,
            "iterations": 3,
            "max_abs_gradient": math.nan,
            "log_likelihood": -math.inf,
            "approx_se": [math.inf, math.nan],
        }

    est = informative()
    with mock.patch.object(fill, "fit_mnl", nan_fit):
        rec = est.refit()
    restored = FillEstimator(PUBLIC, "dealer_0")
    restored.restore(strict(est.snapshot()))
    out["non_finite_fit"] = {
        "reason": rec["reason"],
        "fallback_rung": rec["fallback_rung"],
        "recorded_fitted_theta": rec["fitted_theta"],
        "recorded_approx_se": rec["approx_se"],
        "theta_used": [r6(x) for x in rec["theta_used"]],
        "snapshot_strict_json_round_trip": restored.snapshot() == est.snapshot(),
    }

    source = informative()
    rejected = {}
    for label, target in (
        ("other dealer", FillEstimator(PUBLIC, "dealer_1")),
        ("different K_fit", FillEstimator(PUBLIC, "dealer_0", K_fit=7)),
        ("different prior", FillEstimator(PUBLIC, "dealer_0", prior=(0.0, 1.0))),
    ):
        before = strict(target.snapshot())
        try:
            target.restore(source.snapshot())
            message = None
        except ValueError as error:
            message = str(error)
        rejected[label] = {
            "rejected": message is not None,
            "message": message,
            "target_unchanged": strict(target.snapshot()) == before,
        }
    out["incompatible_restores"] = rejected
    return out


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    result = {
        "task": "P3-C1",
        "estimator": "qd2.models.fill.FillEstimator",
        "settings": {
            "lam_reg": 0.01,
            "N_min": 20,
            "beta_bounds": [0.05, 10.0],
            "intercept_max": 5.0,
            "K_fit": 25,
            "prior": "alpha 0, beta = log 2 / (max offset - min offset)",
        },
        "A_informative_synthetic": part_a(),
        "B_low_variation": part_b(),
        "C_runner_logs_fixed_opponents": part_c(),
        "D_failure_cases": part_d(),
        "E_robustness": part_e(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    a = result["A_informative_synthetic"]
    print(
        f"A: alpha {a['fitted_alpha']} beta {a['fitted_beta']} (synthetic 0.3, 0.8), "
        f"held-out loss {a['held_out_choice_log_loss']}"
    )
    b = result["B_low_variation"]
    print(
        f"B: constant quotes -> {b['all_quotes_offset_2']['reason']}; "
        f"4% varied -> beta {b['four_percent_varied']['fitted_theta'][1]} "
        f"± {b['four_percent_varied']['approx_se'][1]}"
    )
    for name, m in result["C_runner_logs_fixed_opponents"]["matchups"].items():
        print(
            f"C: {name:<30} {m['status']:<9} {m['reason']:<20} theta {m['theta_used']}"
            f" grid max {m['diagnostic_max_abs_choice_error_vs_true_law']}"
            f" observed max {m['diagnostic_max_abs_choice_error_observed']}"
        )
    for d in result["D_failure_cases"]:
        print(f"D: {d['case']:<58} -> {d['reason']}, rung {d['fallback_rung']}")
    e = result["E_robustness"]
    print(
        f"E: solver exception -> {e['solver_exception']['reason']} rung "
        f"{e['solver_exception']['fallback_rung']}; NaN fit -> "
        f"{e['non_finite_fit']['reason']}, strict-JSON round trip "
        f"{e['non_finite_fit']['snapshot_strict_json_round_trip']}"
    )
    for label, r in e["incompatible_restores"].items():
        print(
            f"E: restore from {label:<16} rejected={r['rejected']} "
            f"unchanged={r['target_unchanged']}"
        )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()

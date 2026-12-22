"""P1-C3 worked fit and planning examples for docs/design/model_planner.md section 8.

Reuses C2's reference code (docs/design/planner_reference.py); adds no estimator or
planner logic of its own except an exact fixed-policy evaluator. Count tables are
hand-written illustrative inputs, not simulated or experimental data.

The planning example uses the public subset of configs/debug.json. The final block
labelled "oracle_only" reads simulator_private from the same file, only to show how
the P3-C3 gap report separates prediction error from planning loss. That block is a
diagnostic and is never an agent input.

    python scripts/p1_c3_examples.py --output results/validation/p1_c3_spec_examples.json
"""

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "c_reference", ROOT / "docs/design/planner_reference.py"
)
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

LAM_REG, N_MIN, BETA_BOUNDS, INTERCEPT_MAX = 1e-2, 20, (0.05, 10.0), 5.0

# Each cell: (active offsets in ego-then-rival order, winner position or None, count).
FIT_CASES = {
    "F1_accepted": {
        "note": "Mixed single- and two-dealer opportunities over offsets 1, 2, 3",
        "cells": [
            ((1,), 0, 14),
            ((1,), None, 10),
            ((3,), 0, 5),
            ((3,), None, 15),
            ((1, 3), 0, 9),
            ((1, 3), 1, 2),
            ((1, 3), None, 7),
            ((2, 2), 0, 4),
            ((2, 2), 1, 4),
            ((2, 2), None, 8),
        ],
    },
    "F2_one_offset": {
        "note": "Enough opportunities, but every active quote used offset 2",
        "cells": [
            ((2,), 0, 12),
            ((2,), None, 18),
            ((2, 2), 0, 5),
            ((2, 2), 1, 6),
            ((2, 2), None, 9),
        ],
    },
    "F3_too_few": {
        "note": "Two offsets but only 12 informative opportunities",
        "cells": [((1,), 0, 4), ((1,), None, 3), ((3,), 0, 1), ((3,), None, 4)],
    },
    "F4_out_of_bounds": {
        "note": "Wider quotes fill more often than narrow ones (implausible slope)",
        "cells": [((1,), 0, 2), ((1,), None, 28), ((3,), 0, 25), ((3,), None, 5)],
    },
}

# Period counters that accompany F1 (all periods, arrivals, customer buys).
F1_COUNTS = {"n_steps": 100, "n_arr": 80, "n_buy": 41, "n_both_disabled": 2}


def public_prior(offsets):
    return (0.0, math.log(2) / (offsets[-1] - offsets[0]))


def screen_and_fit(cells, prior):
    """Same acceptance rule as PlannerAgent._refit; returns a JSON-ready record."""
    n_obs = sum(c for _, _, c in cells)
    offsets = sorted({d for ds, _, _ in cells for d in ds})
    rec = {"n_fit_obs": n_obs, "distinct_active_offsets": offsets}
    if n_obs < N_MIN:
        return {**rec, "solver_run": False, "accepted": False, "reason": "n_lt_N_min"}
    if len(offsets) < 2:
        return {
            **rec,
            "solver_run": False,
            "accepted": False,
            "reason": "one_active_offset",
        }
    th, converged = C.fit_mnl(cells, prior, LAM_REG)
    lo, hi = BETA_BOUNDS
    in_bounds = bool(lo <= th[1] <= hi and abs(th[0]) <= INTERCEPT_MAX)
    reason = (
        "accepted"
        if converged and in_bounds
        else ("not_converged" if not converged else "out_of_bounds")
    )
    return {
        **rec,
        "solver_run": True,
        "converged": bool(converged),
        "fill_intercept_hat": round(float(th[0]), 6),
        "fill_sensitivity_hat": round(float(th[1]), 6),
        "accepted": reason == "accepted",
        "reason": reason,
    }


def evaluate_policy(cfg, fill, pol, pi_opp=None):
    """Exact value of a fixed deterministic policy pol[h, q1, q2] under `fill`."""
    H, g = cfg["horizon"], cfg["gamma"]
    base, R = C.build_base(cfg, fill), C.build_rewards(cfg)
    V = np.zeros((H + 1, 5, 5))
    uni = np.broadcast_to(C.uniform_rival()[None], (5, 5, C.NID))
    for h in range(1, H + 1):
        pi = pi_opp[h] if pi_opp is not None else uni
        Pm = np.einsum("ijl,ijklo->ijko", pi, base)
        Vn = V[h - 1][C.NEXT[..., 0], C.NEXT[..., 1]]
        r = R[1 if h == 1 else 0]
        q = np.einsum("ijko,ijko->ijk", Pm, r[:, None] + g * Vn[:, :, None, :])
        V[h] = np.take_along_axis(q, pol[h][..., None], axis=2)[..., 0]
    return V


def offsets_of(cfg, a, q):
    bid_on, ask_on = C.side_enabled(q)
    off = cfg["offsets"]
    bid = f"{off[a // 3]}" if bid_on else "off"
    ask = f"{off[a % 3]}" if ask_on else "off"
    return f"{bid}/{ask}"


def policy_rows(cfg, pol, h):
    """Greedy quotes at rival inventory 0 for each own inventory, written bid/ask."""
    return {str(q): offsets_of(cfg, int(pol[h, q + 2, 2]), q) for q in range(-2, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    envelope = json.loads((ROOT / "configs/debug.json").read_text())
    cfg = envelope["public_config"]
    prior = public_prior(cfg["offsets"])

    fits = {}
    last_good = None
    for name, case in FIT_CASES.items():
        rec = screen_and_fit(case["cells"], prior)
        if rec["accepted"]:
            used, fallback = (rec["fill_intercept_hat"], rec["fill_sensitivity_hat"]), 0
            last_good = used
        elif last_good is not None:
            used, fallback = last_good, 2
        else:
            used, fallback = prior, 3
        fits[name] = {
            "note": case["note"],
            "cells": [[list(ds), y, c] for ds, y, c in case["cells"]],
            **rec,
            "fallback_rung": fallback,
            "theta_used": [round(float(x), 6) for x in used],
        }
    # F2/F3 are also reported as cold-start cases (no accepted fit yet).
    for name in ("F2_one_offset", "F3_too_few"):
        fits[name]["cold_start_theta_used"] = [round(float(x), 6) for x in prior]

    k = F1_COUNTS
    p_hat = (k["n_arr"] + 1) / (k["n_steps"] + 2)
    rho_hat = (k["n_buy"] + 1) / (k["n_arr"] + 2)
    f1 = fits["F1_accepted"]
    est_fill = {
        "fill_intercept": f1["fill_intercept_hat"],
        "fill_sensitivity": f1["fill_sensitivity_hat"],
        "arrival_probability": p_hat,
        "buy_share": rho_hat,
    }
    V_est, Q_est, pol_est, _ = C.plan(cfg, est_fill)
    H = cfg["horizon"]
    planning = {
        "public_config_source": "configs/debug.json public_config",
        "opponent_model": "cold-start uniform over effective rival ids",
        "inputs": {
            **{key: round(v, 6) for key, v in est_fill.items()},
            "counts": k,
        },
        "V_H_flat": round(float(V_est[H, 2, 2]), 6),
        "Q_H_flat_by_id": [round(float(x), 6) for x in Q_est[H, 2, 2]],
        "greedy_quotes_rival_flat": {
            f"h={h}": policy_rows(cfg, pol_est, h) for h in range(1, H + 1)
        },
    }

    priv = envelope["simulator_private"]
    true_fill = {
        "fill_intercept": priv["fill_intercept"] - math.log(priv["outside_weight"]),
        "fill_sensitivity": priv["fill_sensitivity"],
        "arrival_probability": priv["arrival_probability"],
        "buy_share": priv["customer_buy_probability"],
    }
    V_star, _, pol_star, _ = C.plan(cfg, true_fill)
    V_est_true = evaluate_policy(cfg, true_fill, pol_est)
    oracle = {
        "label": "oracle_only diagnostic; simulator_private is never an agent input",
        "true_fill_in_C_parameterization": true_fill,
        "V_star_H_flat": round(float(V_star[H, 2, 2]), 6),
        "true_value_of_estimated_policy_H_flat": round(float(V_est_true[H, 2, 2]), 6),
        "planning_loss_H_flat": round(float(V_star[H, 2, 2] - V_est_true[H, 2, 2]), 6),
        "model_predicted_value_H_flat": planning["V_H_flat"],
        "prediction_gap_H_flat": round(float(V_est[H, 2, 2] - V_est_true[H, 2, 2]), 6),
        "oracle_quotes_rival_flat": {
            f"h={h}": policy_rows(cfg, pol_star, h) for h in range(1, H + 1)
        },
    }
    out = {
        "version": "p1-c3-examples-v1",
        "source": "scripts/p1_c3_examples.py using docs/design/planner_reference.py",
        "settings": {
            "lam_reg": LAM_REG,
            "N_min": N_MIN,
            "beta_bounds": list(BETA_BOUNDS),
            "intercept_max": INTERCEPT_MAX,
            "prior": [round(x, 6) for x in prior],
        },
        "fits": fits,
        "planning": planning,
        "oracle_only": oracle,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

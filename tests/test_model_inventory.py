"""P3-C3 checks: end-to-end model-based inventory runs, fallbacks and oracle gaps."""

import csv
import importlib.util
import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

spec = importlib.util.spec_from_file_location(
    "run_model_inventory", ROOT / "scripts/run_model_inventory.py"
)
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)

from qd2.agents.baselines import FixedAgent  # noqa: E402
from qd2.env import MarketEnvironment  # noqa: E402
from qd2.oracle import Oracle  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402

VALIDATION = ROOT / "results/validation"


def saved_rows(name):
    with (VALIDATION / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def as_csv_rows(rows):
    """Rows as the script writes them, read back as strings."""
    buffer = io.StringIO()
    fields = list(rows[0])
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                for k, v in row.items()
            }
        )
    return list(csv.DictReader(io.StringIO(buffer.getvalue())))


def _close(a, b, tol=2e-6):
    """Equal, allowing small cross-platform differences in rounded floats.

    Counts, reasons, rungs and flags must match exactly. Non-integer numbers
    (rounded to 6 decimals) are compared with an absolute tolerance of 2e-6: a
    value that rounds the other way on another machine differs by 1e-6.
    """
    if isinstance(a, str) and isinstance(b, str):
        if a == b:
            return True
        for parse in (json.loads, float):
            try:
                return _close(parse(a), parse(b), tol)
            except (ValueError, TypeError):
                continue
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool):
            return a == b
        return abs(a - b) <= tol
    return a == b


def assert_rows_match(new, saved):
    assert len(new) == len(saved)
    for i, (x, y) in enumerate(zip(new, saved)):
        assert x.keys() == y.keys(), i
        bad = {k: (x[k], y[k]) for k in x if not _close(x[k], y[k])}
        assert not bad, (i, bad)


SUMMARY = json.loads((VALIDATION / "model_inventory_summary.json").read_text())
GAPS = saved_rows("model_inventory_gap.csv")
FITS = saved_rows("model_fit_log.csv")
FALLBACKS = saved_rows("model_inventory_fallbacks.csv")


# ------------------------------------------------------------- reproduction
def test_fallback_cases_reproduce_exactly():
    cases, fits = inventory.fallback_cases()
    rows = as_csv_rows(inventory.fallback_rows(cases, []))
    assert_rows_match(rows, FALLBACKS[: len(rows)])
    assert_rows_match(as_csv_rows(fits), [r for r in FITS if r["case"] != "main"])


def test_sample_main_runs_reproduce_exactly():
    # One run per horizon; the full table takes about 90 s to rebuild.
    for H, opp, seed in (
        (3, "fixed_wide", inventory.SEEDS[0]),
        (50, "fixed_narrow", inventory.SEEDS[1]),
    ):
        config = inventory.short_config(H)
        oracle = Oracle(config, inventory.FIXTURE["opponents"][opp]["oracle_opponent"])
        gaps, fits, _ = inventory.one_run(
            config, opp, seed, inventory.CHECKPOINTS[H], oracle
        )
        key = (str(H), opp, str(seed))
        assert_rows_match(
            as_csv_rows(gaps),
            [r for r in GAPS if (r["horizon"], r["opponent"], r["seed"]) == key],
        )
        assert_rows_match(
            as_csv_rows(fits),
            [
                r
                for r in FITS
                if r["case"] == "main"
                and (r["horizon"], r["opponent"], r["seed"]) == key
            ],
        )


# ------------------------------------------------------------- saved claims
def test_saved_checks_hold():
    c = SUMMARY["checks"]
    assert c["oracle_crosscheck_passed"] == c["oracle_crosscheck_runs"] == 6
    assert c["frozen_models_unchanged"] is True
    assert c["max_abs_frozen_z"] < 4  # frozen returns agree with the computed value
    assert c["fallback_cases_passed"] == c["fallback_cases"] == 10
    assert c["ladder_rule_violations"] == 0
    assert c["refits_logged"] == len(FITS)
    assert c["min_planning_loss"] >= -1e-9 and c["min_fill_estimation_loss"] >= -1e-9


def test_every_main_run_completed_and_gaps_decompose():
    assert len(GAPS) == 2 * 3 * 3 * 3  # horizons x opponents x seeds x lengths
    for r in GAPS:
        assert int(r["decisions"]) == int(r["training_episodes"]) * int(r["horizon"])
        total = float(r["fill_estimation_loss"]) + float(r["opponent_model_loss"])
        assert math.isclose(total, float(r["planning_loss"]), abs_tol=2e-6)
        gap = float(r["V_believed"]) - float(r["V_learner_policy"])
        assert math.isclose(gap, float(r["prediction_gap"]), abs_tol=2e-6)
        assert r["frozen_model_unchanged"] == "True"
    mains = [r for r in FALLBACKS if r["case"] == "main"]
    assert len(mains) == 2 * 3 * 3


def test_identification_finding_is_in_the_evidence():
    # Against the always-tightest rival at H = 3, the offset-1 logit is learned
    # much better than the offset-3 logit: an accepted fit is not a learned law.
    rows = [r for r in GAPS if r["horizon"] == "3" and r["opponent"] == "fixed_narrow"]
    worst1 = max(abs(float(r["logit_error_offset_1"])) for r in rows)
    worst3 = max(abs(float(r["logit_error_offset_3"])) for r in rows)
    assert worst1 < 0.25 and worst3 > 5
    assert all(r["fit_reason"] == "accepted" for r in rows)


def test_every_fallback_path_was_invoked():
    reasons = {r["fit_reason"] for r in FITS}
    assert reasons == {
        "accepted",
        "too_few_observations",
        "one_active_offset",
        "out_of_bounds",
        "solver_error",
        "not_converged",
        "non_finite",
    }
    assert {r["fallback_rung"] for r in FITS} == {"0", "2", "3"}


def test_ladder_check_catches_a_wrong_rung():
    prior = inventory.fill_module.grid_prior([1, 2, 3])
    good = [r for r in FITS if r["case"] == "out_of_bounds"]
    rows = [
        {
            **r,
            "fallback_rung": int(r["fallback_rung"]),
            "fill_intercept_hat": float(r["fill_intercept_hat"]),
            "fill_sensitivity_hat": float(r["fill_sensitivity_hat"]),
        }
        for r in good
    ]
    assert inventory.ladder_violations(rows, prior) == []
    broken = [dict(r) for r in rows]
    i = next(k for k, r in enumerate(broken) if r["fallback_rung"] == 2)
    broken[i]["fallback_rung"] = 3  # wrong: a fit was accepted earlier
    assert len(inventory.ladder_violations(broken, prior)) == 1


def test_learner_holds_no_true_parameters():
    agent = inventory.new_learner(100)
    for _ in run_episodes(
        MarketEnvironment(),
        {"dealer_0": agent, "dealer_1": FixedAgent(0)},
        inventory.BASE,
        run_id="p3c3-leak",
        master_seed=1,
        episodes=2,
    ):
        pass
    text = json.dumps(agent.snapshot())
    for word in (
        "simulator_private",
        "arrival_probability",
        "customer_buy_probability",
        "fill_sensitivity",
        "fill_intercept",
        "outside_weight",
    ):
        assert word not in text


def test_row_comparison_allows_only_small_float_differences():
    row = {"fit_reason": "accepted", "fallback_rung": "0", "theta": "0.360431"}
    assert _close(row, {**row, "theta": "0.360432"})
    assert not _close(row, {**row, "theta": "0.360441"})
    assert not _close(row, {**row, "fit_reason": "not_converged"})
    assert not _close(row, {**row, "fallback_rung": "2"})
    assert not _close({"c": '{"accepted": 3}'}, {"c": '{"accepted": 4}'})
    assert _close({"c": '{"theta": [0.1, 0.2]}'}, {"c": '{"theta": [0.100001, 0.2]}'})


def test_cost_file_has_every_component():
    costs = json.loads((VALIDATION / "model_component_costs.json").read_text())
    for key in ("refit_R", "replan_P_rebuild_only", "act_lookup_training"):
        assert costs[key]["n"] > 0 and costs[key]["median_ms"] > 0
    assert costs["refits_per_episode"] == costs["plans_per_episode"] == 2.0
    assert costs["update_other_U_per_step_mean_ms"] > 0

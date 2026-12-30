"""P4-C1 checks: held-out separation, evaluator-only truth, Bellman checks, plots."""

import copy
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location(
    "prediction_diagnostics", ROOT / "analysis/prediction_diagnostics.py"
)
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)

PILOTS = ROOT / "results/pilots"
with (PILOTS / "prediction_metrics.csv").open(encoding="utf-8", newline="") as f:
    METRICS = list(csv.DictReader(f))
PREFLIGHT = diag.load_pilot(diag.PREFLIGHT, "p4b1_preflight")


def rows(**where):
    return [m for m in METRICS if all(m[k] == v for k, v in where.items())]


def close(a, b, tol=2e-6):
    """Exact for labels and counts; floats within 2e-6 (cross-platform)."""
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def as_strings(metrics):
    out = []
    for m in metrics:
        out.append({k: "" if v is None else str(v) for k, v in m.items()})
    return out


# ------------------------------------------------------------- reproduction
def test_preflight_metrics_reproduce():
    metrics, _, _ = diag.analyze(PREFLIGHT)
    saved = rows(source="p4b1_preflight")
    new = as_strings(metrics)
    assert len(new) == len(saved)
    for x, y in zip(new, saved):
        assert all(close(x[k], y[k]) for k in diag.FIELDS), (x, y)


def test_one_fixed_opponent_run_reproduces_its_checks(monkeypatch):
    # Metrics pool three seeds, but leak and Bellman rows are per run.
    monkeypatch.setattr(diag, "OPPONENTS", ("fixed_wide",))
    monkeypatch.setattr(diag, "SEEDS", diag.SEEDS[:1])
    runs = diag.generate_fixed_opponent_runs()
    metrics, _, _ = diag.analyze(runs)
    run_id = runs[0]["run_id"]
    new = [
        m for m in as_strings(metrics) if m["group"] in ("leak_check", "bellman_check")
    ]
    saved = [
        m
        for m in METRICS
        if m["group"] in ("leak_check", "bellman_check")
        and m["group_value"].startswith(run_id + " ")
    ]
    assert len(new) == len(saved) > 0
    for x, y in zip(new, saved):
        assert all(close(x[k], y[k]) for k in diag.FIELDS), (x, y)


# ------------------------------------------------- held-out records never fit
def test_every_model_fit_used_exactly_its_training_rows():
    leak = rows(group="leak_check")
    seats = {m["group_value"] for m in leak}
    assert len(seats) == 17  # 9 fixed-opponent seats + 8 preflight model seats
    for seat in seats:
        got = {m["metric"]: m["estimate"] for m in leak if m["group_value"] == seat}
        assert got["fit_counts_equal_training_only"] == "1", seat
        assert got["fit_counts_equal_with_heldout"] == "0", seat
        assert got["shared_episode_ids"] == "0", seat


def test_leak_check_catches_held_out_rows_in_the_fit():
    run = copy.deepcopy(next(r for r in PREFLIGHT if r["cohort"] == "inventory"))
    dealer = next(iter(run["models"]))
    clean = diag.leak_check(run, dealer)
    assert clean["fit_counts_equal_training_only"]
    # Pretend the fit had also seen the held-out rows.
    counts, cells = diag.counts_from_rows(
        run["sets"]["training"] + run["sets"]["frozen_evaluation"], dealer
    )
    run["models"][dealer]["fills"]["counts"] = counts
    run["models"][dealer]["fills"]["cells"] = cells
    leaked = diag.leak_check(run, dealer)
    assert not leaked["fit_counts_equal_training_only"]
    assert leaked["fit_counts_equal_with_heldout"]


# ------------------------------------------------ truth stays in the evaluator
def test_predictions_do_not_depend_on_the_true_law():
    run = next(r for r in PREFLIGHT if r["cohort"] == "inventory")
    dealer = next(iter(run["models"]))
    agent = diag.frozen_learner(run["models"][dealer])
    row = run["sets"]["frozen_evaluation"][3]
    before = diag.predicted_outcomes(agent, row["feedback"])
    other = copy.deepcopy(run["config"])
    other["simulator_private"].update(fill_intercept=2.0, arrival_probability=0.3)
    assert diag.predicted_outcomes(agent, row["feedback"]) == before
    assert diag.true_outcomes(other, row["feedback"], dealer) != diag.true_outcomes(
        run["config"], row["feedback"], dealer
    )
    text = json.dumps(run["models"][dealer])
    for word in ("simulator_private", "arrival_probability", "fill_sensitivity"):
        assert word not in text


def test_true_outcomes_are_a_distribution_and_match_observed_rates():
    run = next(r for r in PREFLIGHT if r["cohort"] == "inventory")
    dealer = next(iter(run["models"]))
    for row in run["sets"]["frozen_evaluation"]:
        true = diag.true_outcomes(run["config"], row["feedback"], dealer)
        assert math.isclose(sum(true.values()), 1.0, abs_tol=1e-12)
        assert true[diag.outcome_key(row["feedback"], dealer)] > 0
    # Large fixed-opponent sets: observed own-fill rate vs mean true probability.
    for name in ("frozen_evaluation", "probe"):
        for cohort in diag.OPPONENTS:
            got = {
                m["metric"]: m
                for m in rows(
                    source="fixed_opponent", cohort=cohort, record_set=name, group="all"
                )
            }
            n = int(got["records"]["n"])
            obs = float(got["observed_own_fill_rate"]["estimate"])
            true = float(got["mean_true_own_fill"]["estimate"])
            assert abs(obs - true) / math.sqrt(true * (1 - true) / n) < 4


def test_no_fill_accuracy_is_reported_but_not_mistaken_for_skill():
    # About 90% of held-out periods have no own fill; the CSV shows that
    # accuracy next to log loss and calibration so it cannot hide a bad model.
    acc = rows(group="all", metric="accuracy_always_predict_no_own_fill")
    assert all(float(m["estimate"]) > 0.85 for m in acc if int(m["n"]) > 1000)
    assert rows(metric="excess_log_loss_pred_minus_true")
    assert rows(group="calibration_bin")


# --------------------------------------------------------- Bellman checks
def test_saved_bellman_checks_separate_estimation_from_recursion():
    bell = rows(group="bellman_check")
    diffs = [
        float(m["estimate"])
        for m in bell
        if m["metric"] == "max_abs_q_agent_minus_direct"
    ]
    greedy = [
        m["estimate"] for m in bell if m["metric"] == "action_greedy_under_direct"
    ]
    losses = [
        float(m["estimate"]) for m in bell if m["metric"] == "oracle_loss_of_action"
    ]
    assert len(diffs) == len(greedy) == 81 and max(diffs) < 1e-12
    assert set(greedy) == {"1"}
    assert len(losses) == 53 and min(losses) >= 0 and max(losses) < 1e-4


def test_direct_bellman_check_detects_a_recursion_bug():
    run = next(r for r in PREFLIGHT if r["cohort"] == "inventory")
    dealer = next(iter(run["models"]))
    agent = diag.frozen_learner(run["models"][dealer])
    q1, q2, h = 0, 0, 10
    good = diag.direct_q(agent, run["config"], q1, q2, h)
    assert np.abs(good - agent.Q[h, 2, 2]).max() < 1e-12
    agent.V[h - 1, 3, 2] += 0.01  # a wrong continuation value after own buy
    bad = diag.direct_q(agent, run["config"], q1, q2, h)
    assert np.abs(bad - agent.Q[h, 2, 2]).max() > 1e-4


# ------------------------------------------------------------------- outputs
@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("prediction_calibration.svg", "Held-out calibration"),
        ("prediction_error_by_quote.svg", "error by own quoted offset"),
        ("prediction_error_by_inventory.svg", "error by inventory"),
        ("fit_fallbacks.svg", "Fit outcome at each training refit"),
    ],
)
def test_plots_exist_and_are_labelled(name, label):
    text = (PILOTS / name).read_text(encoding="utf-8")
    assert label in text


def test_fallback_frequencies_are_recorded():
    fits = rows(group="fit_reason", metric="share_of_refits")
    for cohort in diag.OPPONENTS:
        shares = [float(m["estimate"]) for m in fits if m["cohort"] == cohort]
        assert math.isclose(sum(shares), 1.0, abs_tol=1e-5)


# ------------------------------------------------------------ uncertainty
def test_clustered_intervals_reflect_dependence():
    rng = np.random.default_rng(0)
    clusters = list(np.repeat(np.arange(200), 50))
    same = list(np.repeat(rng.normal(size=200), 50))  # identical within cluster
    assert 45 < diag.mean_ci(same, clusters)[4] < 55  # design effect ~ size
    independent = list(rng.normal(size=10_000))
    assert 0.8 < diag.mean_ci(independent, clusters)[4] < 1.25
    # Never narrower than the independent interval, and t-based for few clusters.
    m, lo, hi, G, _ = diag.mean_ci(independent[:300], [i % 3 for i in range(300)])
    iid_half = 1.96 * np.std(independent[:300], ddof=1) / math.sqrt(300)
    assert G == 3 and hi - m >= iid_half - 1e-12
    assert math.isclose(diag.critical(3), 4.302652729911275)
    assert diag.mean_ci([1.0, 2.0], ["a", "a"])[1] is None  # one cluster: no CI


def test_pooled_rows_cluster_by_run_and_per_run_rows_by_episode():
    pooled = [
        m
        for m in rows(source="fixed_opponent")
        if m["ci_low"] and m["group"] not in ("per_run",)
    ]
    assert pooled and all(m["cluster_unit"] == "run" for m in pooled)
    # Three runs per cohort; a few narrow calibration bins hold only two.
    assert {m["clusters"] for m in pooled} <= {"2", "3"}
    headline = rows(source="fixed_opponent", group="all", metric="log_loss_pred")
    assert {m["clusters"] for m in headline} == {"3"}
    runs = rows(source="fixed_opponent", group="per_run")
    assert runs and all(m["cluster_unit"] == "episode" for m in runs)
    assert {m["clusters"] for m in runs} == {"100"}


def test_seed_spread_is_reported_not_pooled_away():
    # The wide-rival bias has one sign in every run; the narrow-rival one does not.
    def signs(cohort):
        return {
            float(m["estimate"]) > 0
            for m in rows(
                cohort=cohort, group="per_run", metric="mean_error_pred_minus_true"
            )
        }

    assert signs("fixed_wide") == {True}
    assert signs("fixed_narrow") == {True, False}
    wide = rows(
        cohort="fixed_wide",
        record_set="frozen_evaluation",
        group="all_choices",
        metric="mean_error_pred_minus_true",
    )[0]
    narrow = rows(
        cohort="fixed_narrow",
        record_set="frozen_evaluation",
        group="all_choices",
        metric="mean_error_pred_minus_true",
    )[0]
    assert float(wide["ci_low"]) > 0
    assert float(narrow["ci_low"]) < 0 < float(narrow["ci_high"])

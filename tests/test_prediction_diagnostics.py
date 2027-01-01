"""P4-C1 checks: held-out separation, evaluator-only truth, Bellman checks, plots."""

import copy
import csv
import importlib.util
import json
import math
import sys
import zipfile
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
# Assertions about saved values are scoped to these reference sources, so
# adding a pilot batch never breaks them (see the regression tests below).
REFERENCE = ("fixed_opponent", "p4b1_preflight")
FIXED_SEATS = len(diag.OPPONENTS) * len(diag.SEEDS)
PREFLIGHT_SEATS = sum(len(r["models"]) for r in PREFLIGHT)


def rows(**where):
    return [
        m
        for m in METRICS
        if m["source"] in REFERENCE and all(m[k] == v for k, v in where.items())
    ]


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
    assert (
        len({m["group_value"] for m in leak if m["source"] == "fixed_opponent"})
        == FIXED_SEATS
    )
    assert (
        len({m["group_value"] for m in leak if m["source"] == "p4b1_preflight"})
        == PREFLIGHT_SEATS
    )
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
    states = {m["group_value"] for m in bell}
    residuals = [
        float(m["estimate"])
        for m in bell
        if m["metric"] == "max_abs_q_agent_minus_direct"
    ]
    flags = [
        m["estimate"]
        for m in bell
        if m["metric"] == "q_agent_matches_direct_within_1e-12"
    ]
    greedy = [
        m["estimate"] for m in bell if m["metric"] == "action_greedy_under_direct"
    ]
    losses = [
        float(m["estimate"]) for m in bell if m["metric"] == "oracle_loss_of_action"
    ]
    seats = FIXED_SEATS + PREFLIGHT_SEATS
    assert seats <= len(states) <= seats * diag.BELLMAN_STATES
    assert len(residuals) == len(flags) == len(greedy) == len(states)
    # Saved at full precision, so a small recursion error cannot round to 0.
    assert max(residuals) < diag.BELLMAN_TOL and set(flags) == {"1"}
    assert set(greedy) == {"1"}
    assert len(losses) == len(
        states & {m["group_value"] for m in bell if m["source"] == "fixed_opponent"}
    )
    assert min(losses) >= 0 and max(losses) < 1e-4


def test_bellman_residuals_recomputed_unrounded():
    # Validate the residuals directly, not through the CSV.
    for run in PREFLIGHT:
        for dealer, model in run["models"].items():
            agent = diag.frozen_learner(model)
            for b in diag.bellman_checks(run, dealer, agent):
                assert b["max_abs_q_agent_minus_direct"] <= diag.BELLMAN_TOL


def test_a_small_recursion_error_is_saved_and_flagged():
    run = next(r for r in PREFLIGHT if r["cohort"] == "inventory")
    dealer = next(iter(run["models"]))
    agent = diag.frozen_learner(run["models"][dealer])
    agent.Q = agent.Q + 1e-8  # far below six decimals
    checks = diag.bellman_checks(run, dealer, agent)
    assert all(not b["q_agent_matches_direct_within_1e-12"] for b in checks)
    assert all(9e-9 < b["max_abs_q_agent_minus_direct"] < 2e-8 for b in checks)
    saved = repr(checks[0]["max_abs_q_agent_minus_direct"])
    assert float(saved) > 0  # repr keeps it; r6 would have written 0.0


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


# ------------------------------------------------------------ integrity
def _inventory_run():
    run = next(
        r
        for r in PREFLIGHT
        if r["cohort"] == "inventory" and r["run_id"].endswith("Model-Q")
    )
    return copy.deepcopy(run)


def _relabel_training_as_evaluation(run, scrub):
    rows = copy.deepcopy(
        run["sets"]["training"][: len(run["sets"]["frozen_evaluation"])]
    )
    for r in rows:
        r["mode"] = "frozen_evaluation"
        if scrub:  # hide the training traces too; only the replay can tell
            for info in r["dealers"].values():
                info.update(epsilon=0.0, exploration_flag=False, q_update=None)
    run["sets"]["frozen_evaluation"] = rows


CORRUPTIONS = {
    "failed run": lambda r: r["metadata"].update(status="failed"),
    "frozen evaluation not verified": lambda r: r["metadata"].update(
        frozen_verified=False
    ),
    "missing evaluation rows": lambda r: r["sets"]["frozen_evaluation"].pop(),
    "duplicate record": lambda r: r["sets"]["frozen_evaluation"].append(
        copy.deepcopy(r["sets"]["frozen_evaluation"][0])
    ),
    "exploration in evaluation": lambda r: r["sets"]["frozen_evaluation"][7]["dealers"][
        "dealer_0"
    ].update(exploration_flag=True),
    "update in evaluation": lambda r: r["sets"]["frozen_evaluation"][7]["dealers"][
        "dealer_1"
    ].update(q_update={"refit": True}),
    "rows from another run": lambda r: r["sets"]["frozen_evaluation"][3].update(
        run_id="other"
    ),
    "training relabelled as evaluation": lambda r: _relabel_training_as_evaluation(
        r, False
    ),
    "scrubbed training relabelled as evaluation": lambda r: (
        _relabel_training_as_evaluation(r, True)
    ),
    "one evaluation reward altered": lambda r: r["sets"]["frozen_evaluation"][11][
        "dealers"
    ]["dealer_0"].update(
        reward=r["sets"]["frozen_evaluation"][11]["dealers"]["dealer_0"]["reward"] + 1.0
    ),
}


def test_reference_runs_pass_integrity():
    assert diag.validate_all(PREFLIGHT) == {}


EXPECTED_PROBLEM = {
    "failed run": "run status",
    "frozen evaluation not verified": "did not verify",
    "missing evaluation rows": "rows, expected",
    "duplicate record": "duplicate (episode, step) keys",
    "exploration in evaluation": "explored or updated",
    "update in evaluation": "explored or updated",
    "rows from another run": "rows from another run",
    "training relabelled as evaluation": "explored or updated",
    # Scrubbed of every training trace: only the replay can tell.
    "scrubbed training relabelled as evaluation": "differ from a replay",
    "one evaluation reward altered": "differ from a replay",
}


@pytest.mark.parametrize("name", sorted(CORRUPTIONS))
def test_integrity_checks_reject_bad_held_out_records(name):
    run = _inventory_run()
    CORRUPTIONS[name](run)
    problems = diag.validate_run(run)
    assert any(EXPECTED_PROBLEM[name] in p for p in problems), (name, problems)


def test_duplicate_run_identities_are_rejected():
    run = _inventory_run()
    twin = copy.deepcopy(run)
    broken = copy.deepcopy(run)
    broken["metadata"]["status"] = "failed"
    problems = diag.validate_all([run, twin])
    key = f"p4b1_preflight/{run['run_id']}"
    assert (
        list(problems) == [key] and "share this source and run ID" in problems[key][0]
    )
    # A failing twin must not be hidden by a passing one, or the reverse.
    for pair in ([run, broken], [broken, run]):
        issues = diag.validate_all(pair)[key]
        assert any("share this source" in i for i in issues)
        assert any("run status" in i for i in issues)
    # The same run under another source label is a different identity.
    other = {**copy.deepcopy(run), "source": "pilot_batch_test"}
    assert diag.validate_all([run, other]) == {}


def test_main_rejects_the_same_batch_loaded_twice_under_one_label(tmp_path):
    bundle, out = tmp_path / "bundle", tmp_path / "out"
    _write_bundle(bundle)
    code = diag.main(
        [
            "--no-fixed-opponent",
            "--no-preflight",
            "--pilot",
            str(bundle),
            "--label",
            "pilot_batch_0",
            "--pilot",
            str(bundle),
            "--label",
            "pilot_batch_0",
            "--output-dir",
            str(out),
        ]
    )
    assert code == 1 and not out.exists()


def test_manifest_entry_without_a_run_folder_is_rejected():
    files = {}
    with zipfile.ZipFile(diag.PREFLIGHT) as z:
        for n in z.namelist():
            if (
                n.endswith((".json", ".jsonl", ".csv"))
                and "inventory_smoke-Model-Model/" not in n
            ):
                files[n if "/" in n else "./" + n] = z.read(n).decode()
    runs = diag._read_runs(files, "p4b1_preflight")
    problems = diag.validate_all(runs)
    assert list(problems) == [
        "p4b1_preflight/p4b1-preflight-0-inventory_smoke-Model-Model"
    ]


def _write_bundle(folder, mutate=None):
    """B's layout on disk, optionally with one run corrupted."""
    with zipfile.ZipFile(diag.PREFLIGHT) as z:
        z.extractall(folder)
    if mutate:
        raw = folder / "p4b1-preflight-0-inventory_smoke-Model-Q" / "raw.jsonl"
        lines = raw.read_text().splitlines()
        raw.write_text("\n".join(mutate(lines)) + "\n")


def test_main_fails_without_writing_outputs(tmp_path):
    bundle, out = tmp_path / "bundle", tmp_path / "out"
    _write_bundle(bundle, mutate=lambda lines: lines + lines[-1:])  # duplicate row
    code = diag.main(
        [
            "--no-fixed-opponent",
            "--no-preflight",
            "--pilot",
            str(bundle),
            "--output-dir",
            str(out),
        ]
    )
    assert code == 1 and not out.exists()


# ------------------------------------------------------------ seat swaps
def test_seat_swaps_share_a_cluster_with_their_original():
    streams = {r["run_id"]: r["stream"] for r in PREFLIGHT}
    for run_id, stream in streams.items():
        if run_id.endswith("-swap"):
            assert stream == run_id[: -len("-swap")]
    inventory = rows(
        source="p4b1_preflight",
        cohort="inventory",
        group="all",
        metric="excess_log_loss_pred_minus_true",
    )[0]
    assert inventory["clusters"] == "2"  # Model-Q and its swap are one stream
    assert close(inventory["ci_low"], "-0.318006") and close(
        inventory["ci_high"], "0.392648"
    )


# ---------------------------------------------- additional pilot batches
def test_an_additional_pilot_batch_leaves_reference_results_unchanged():
    extra = [{**copy.deepcopy(r), "source": "pilot_batch_test"} for r in PREFLIGHT]
    alone, _, _ = diag.analyze(PREFLIGHT)
    both, checks, _ = diag.analyze(PREFLIGHT + extra)
    reference = [m for m in both if m["source"] == "p4b1_preflight"]

    def key(m):
        return json.dumps(m, sort_keys=True)

    assert sorted(reference, key=key) == sorted(alone, key=key)
    added = [m for m in both if m["source"] == "pilot_batch_test"]
    leak_seats = {m["group_value"] for m in added if m["group"] == "leak_check"}
    assert len(leak_seats) == sum(len(r["models"]) for r in extra)
    assert diag.validate_all(extra) == {}


def test_main_accepts_a_pilot_folder(tmp_path):
    bundle, out = tmp_path / "bundle", tmp_path / "out"
    _write_bundle(bundle)
    code = diag.main(
        [
            "--no-fixed-opponent",
            "--no-preflight",
            "--pilot",
            str(bundle),
            "--label",
            "pilot_batch_0",
            "--output-dir",
            str(out),
        ]
    )
    assert code == 0
    with (out / "prediction_metrics.csv").open(encoding="utf-8", newline="") as f:
        sources = {r["source"] for r in csv.DictReader(f)}
    assert sources == {"pilot_batch_0"}


def test_metrics_keep_bellman_residuals_unrounded():
    run = _inventory_run()
    metrics, checks, _ = diag.analyze([run])
    saved = sorted(
        float(m["estimate"])
        for m in metrics
        if m["group"] == "bellman_check"
        and m["metric"] == "max_abs_q_agent_minus_direct"
    )
    exact = sorted(b["max_abs_q_agent_minus_direct"] for b in checks["bellman"])
    assert saved == exact and any(0 < x < 1e-12 for x in exact)

"""P3-C1 checks for the online fill estimator (src/qd2/models/fill.py)."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.models.fill import (  # noqa: E402
    STATUS_REASONS,
    FillEstimator,
    choice_probabilities,
    extract,
    fit_mnl,
    grid_prior,
)

spec = importlib.util.spec_from_file_location(
    "demo_fill_estimator", ROOT / "scripts/demo_fill_estimator.py"
)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

EXAMPLE = json.loads((ROOT / "docs/examples/step_example.json").read_text())
PUBLIC = EXAMPLE["public_config"]
SAVED = json.loads((ROOT / "results/validation/fill_estimator_demo.json").read_text())


def packet(arrived, side=None, outcome=None, masks=None, quotes=None):
    masks = masks or {d: {"bid": True, "ask": True} for d in ("dealer_0", "dealer_1")}
    quotes = quotes or {
        "dealer_0": {"bid_offset": 1, "ask_offset": 3},
        "dealer_1": {"bid_offset": 2, "ask_offset": 2},
    }
    return {
        "action_masks": masks,
        "realized_quotes": quotes,
        "opportunity_occurred": arrived,
        "order_side": side,
        "outcome": outcome,
    }


# ----------------------------------------------------------------- extraction
def test_a2_reference_packets_from_both_seats():
    fb = EXAMPLE["examples"][0]["after"]["feedback"]  # seller hits dealer_1's bid
    assert extract(fb, "dealer_0")["choice"] == ((1, 3), 1)
    assert extract(fb, "dealer_1")["choice"] == ((3, 1), 0)
    quiet = EXAMPLE["examples"][1]["after"]["feedback"]
    assert extract(quiet, "dealer_0") == {
        "arrived": False,
        "side": None,
        "choice": None,
    }


def test_no_arrival_differs_from_no_trade_and_forced_arrivals():
    est = FillEstimator(PUBLIC, K_fit=1000)
    est.observe(packet(False))  # no arrival: arrival counter only
    assert (est.n_periods, est.n_arrivals, sum(est.cells.values())) == (1, 0, 0)
    est.observe(packet(True, "buy", "no_trade"))  # outside chosen: a nonfill
    assert est.cells == {((3, 2), None): 1}
    off = {
        "dealer_0": {"bid": True, "ask": False},
        "dealer_1": {"bid": True, "ask": False},
    }
    est.observe(packet(True, "buy", "no_trade", masks=off))  # forced: no choice info
    assert (est.n_arrivals, est.n_forced, sum(est.cells.values())) == (2, 1, 1)
    est.observe(packet(True, "sell", "dealer_1"))
    assert est.cells[((1, 2), 1)] == 1
    assert est.p_arrival == (3 + 1) / (4 + 2)
    assert est.p_buy == (2 + 1) / (3 + 2)


@pytest.mark.parametrize(
    "bad",
    [
        packet(False, "buy", None),
        packet(True, None, "no_trade"),
        packet(True, "buy", "dealer_9"),
        packet("yes", "buy", "no_trade"),
        packet(
            True,
            "buy",
            "dealer_0",
            masks={
                "dealer_0": {"bid": True, "ask": False},
                "dealer_1": {"bid": True, "ask": True},
            },
        ),
    ],
)
def test_malformed_packets_raise(bad):
    with pytest.raises(ValueError):
        extract(bad, "dealer_0")


# ----------------------------------------------------------------- predictions
def test_predicted_probabilities_are_valid_and_masked():
    est = FillEstimator(PUBLIC)
    for theta in (grid_prior(PUBLIC["offsets"]), (4.9, 0.05), (-4.9, 9.9)):
        est.theta = theta
        for own in ((1, True), (3, False)):
            for rival in ((2, True), (1, False)):
                p = est.predict_choice("buy", own, rival)
                assert all(0 <= v <= 1 for v in p.values())
                assert math.isclose(sum(p.values()), 1.0, abs_tol=1e-12)
                assert own[1] or p["own"] == 0
                assert rival[1] or p["rival"] == 0
        full = est.predict_period(
            {"bid_offset": 1, "ask_offset": 3},
            {"bid_offset": 2, "ask_offset": 2},
            {"bid": True, "ask": False},
            {"bid": True, "ask": True},
        )
        assert len(full) == 7
        assert math.isclose(sum(full.values()), 1.0, abs_tol=1e-12)
        assert full[("buy", "own")] == 0.0


# ----------------------------------------------------------------- recovery
def test_informative_dataset_recovers_and_beats_baselines():
    a = demo.part_a()
    assert a["status"] == "accepted"
    for name, true in (("alpha", 0.3), ("beta", 0.8)):
        se = a["approx_se"][0 if name == "alpha" else 1]
        assert abs(a[f"fitted_{name}"] - true) <= 3 * se
    loss = a["held_out_choice_log_loss"]
    assert loss["fitted"] < loss["prior"]
    assert loss["fitted"] < loss["outcome_frequencies_ignoring_quotes"]
    assert loss["fitted"] - loss["synthetic_truth"] < 0.005
    assert a["max_abs_choice_error_vs_synthetic_truth"] < 0.03


def test_low_variation_exposes_nonidentification():
    a, b = demo.part_a(), demo.part_b()
    constant = b["all_quotes_offset_2"]
    assert constant["reason"] == "one_active_offset"
    assert constant["theta_used"] == [0.0, round(math.log(2) / 2, 6)]
    varied = b["four_percent_varied"]
    assert varied["status"] == "accepted"
    assert varied["approx_se"][1] > 5 * a["approx_se"][1]


# ----------------------------------------------------------------- fallbacks
def test_failure_cases_fall_back_without_nan():
    cases = {d["case"]: d for d in demo.part_d()}
    assert cases["too few observations"]["reason"] == "too_few_observations"
    assert cases["one active offset"]["reason"] == "one_active_offset"
    oob = cases["wider quotes fill more (slope out of bounds)"]
    assert oob["reason"] == "out_of_bounds" and oob["fallback_rung"] == 3
    assert oob["fitted_theta"][1] < 0  # wider fills more: implausible slope
    kept = cases["out of bounds after an accepted fit (keeps last accepted)"]
    assert kept["fallback_rung"] == 2 and kept["theta_used"][1] > 0
    for d in cases.values():
        assert d["reason"] in STATUS_REASONS
        assert d["all_probabilities_finite"]
        assert all(math.isfinite(x) for x in d["theta_used"])


def test_non_finite_and_non_converged_fits_fall_back(monkeypatch):
    import qd2.models.fill as fill

    est = FillEstimator(PUBLIC)
    est.cells = {((1,), 0): 30, ((3,), None): 30}
    for theta, converged, reason in (
        ([math.nan, 1.0], True, "non_finite"),
        ([0.0, 1.0], False, "not_converged"),
    ):
        fake = {
            "theta": __import__("numpy").array(theta),
            "converged": converged,
            "iterations": 50,
            "max_abs_gradient": 1.0,
            "log_likelihood": -1.0,
            "approx_se": [1.0, 1.0],
        }
        monkeypatch.setattr(fill, "fit_mnl", lambda *a, _f=fake, **k: _f)
        rec = est.refit()
        assert rec["reason"] == reason and rec["status"] == "fallback"
        assert all(math.isfinite(x) for x in rec["theta_used"])


def test_refit_interval_and_episode_end():
    est = FillEstimator(PUBLIC, K_fit=3)
    fits = [est.observe(packet(True, "buy", "no_trade")) for _ in range(7)]
    assert [f is not None for f in fits] == [
        False,
        False,
        True,
        False,
        False,
        True,
        False,
    ]
    assert est.observe(packet(False), terminal=True) is not None


# ----------------------------------------------------------------- isolation
def test_estimator_never_reads_simulator_truth():
    source = (ROOT / "src/qd2/models/fill.py").read_text(encoding="utf-8")
    for banned in (
        "from ..env",
        "qd2.env",
        "audit_only",
        "audit_last_step",
        "qd2.seeds",
        "..seeds",
    ):
        assert banned not in source
    assert source.count("simulator_private") == 2  # docstring + envelope guard
    envelope = json.loads((ROOT / "configs/base.json").read_text())
    with pytest.raises(ValueError):
        FillEstimator(envelope)


def test_runner_logs_against_fixed_opponents():
    c = SAVED["C_runner_logs_fixed_opponents"]["matchups"]
    for name in (
        "random_legal_vs_fixed_narrow",
        "random_legal_vs_fixed_wide",
        "random_legal_vs_random_legal",
        "fixed_mid_vs_fixed_narrow",
    ):
        assert c[name]["status"] == "accepted"
        assert c[name]["diagnostic_max_abs_choice_error_vs_true_law"] < 0.05
    assert c["fixed_mid_vs_fixed_mid"]["reason"] == "one_active_offset"


def test_snapshot_restore_continues_identically():
    a = FillEstimator(PUBLIC, K_fit=5)
    stream = list(demo.synthetic_stream(200, 7))
    for p in stream[:120]:
        a.observe(p)
    b = FillEstimator(PUBLIC, K_fit=5)
    b.restore(json.loads(json.dumps(a.snapshot())))
    for p in stream[120:]:
        a.observe(p)
        b.observe(p)
    assert a.diagnostics() == b.diagnostics()
    assert a.history[-1] == b.history[-1]


def test_saved_demo_reproduces(tmp_path):
    out = tmp_path / "demo.json"
    demo.main(["--output", str(out)])
    assert json.loads(out.read_text()) == SAVED


def test_choice_probabilities_match_hand_value():
    # alpha 0, beta 1, offsets (1, 3): weights e^-1, e^-3, outside 1.
    p = choice_probabilities((0.0, 1.0), (1, 3), (True, True))
    den = 1 + math.exp(-1) + math.exp(-3)
    assert p == pytest.approx([math.exp(-1) / den, math.exp(-3) / den, 1 / den])


# ----------------------------------------------------------------- review fixes
GOOD_CELLS = {((1,), 0): 14, ((1,), None): 10, ((3,), 0): 5, ((3,), None): 15}
TWO_OFFSETS = {((1,), 0): 30, ((3,), None): 30}


def strict(state):
    return json.loads(json.dumps(state, allow_nan=False))


def test_solver_exception_falls_back_to_prior_then_last_accepted(monkeypatch):
    import numpy as np

    import qd2.models.fill as fill

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("Singular matrix")

    est = FillEstimator(PUBLIC)
    est.cells = dict(TWO_OFFSETS)
    monkeypatch.setattr(fill.np.linalg, "solve", broken)
    rec = est.refit()  # no accepted fit yet: prior (rung 3)
    assert (rec["reason"], rec["fallback_rung"]) == ("solver_error", 3)
    assert "Singular matrix" in rec["solver_error"]
    assert rec["theta_used"] == list(est.prior)
    monkeypatch.undo()

    est.cells = dict(GOOD_CELLS)
    accepted = est.refit()["theta_used"]
    monkeypatch.setattr(fill.np.linalg, "solve", broken)
    est.cells = dict(TWO_OFFSETS)
    rec = est.refit()  # after an accepted fit: last accepted (rung 2)
    assert (rec["reason"], rec["fallback_rung"]) == ("solver_error", 2)
    assert rec["theta_used"] == accepted
    strict(est.snapshot())


def test_non_finite_fit_leaves_strict_json_history(monkeypatch):
    import numpy as np

    import qd2.models.fill as fill

    def nan_fit(*args, **kwargs):
        return {
            "theta": np.array([math.nan, math.inf]),
            "converged": True,
            "iterations": 3,
            "max_abs_gradient": math.nan,
            "log_likelihood": -math.inf,
            "approx_se": [math.inf, math.nan],
        }

    est = FillEstimator(PUBLIC)
    est.cells = dict(TWO_OFFSETS)  # 60 arrivals, all informative
    est.n_periods = est.decisions = est.n_arrivals = 60
    est.n_buys = 30
    monkeypatch.setattr(fill, "fit_mnl", nan_fit)
    rec = est.refit()
    assert rec["reason"] == "non_finite"
    assert rec["fitted_theta"] == [None, None]
    assert rec["fitted_theta_finite"] is False
    assert rec["approx_se"] == [None, None] and rec["max_abs_gradient"] is None
    assert all(math.isfinite(x) for x in rec["theta_used"])
    saved = strict(est.snapshot())  # would raise on NaN before the fix
    fresh = FillEstimator(PUBLIC)
    fresh.restore(saved)
    assert fresh.history == est.history
    assert fresh.diagnostics() == est.diagnostics()


def test_checkpoint_after_failed_fits_round_trips_through_strict_json():
    est = FillEstimator(PUBLIC, K_fit=5)
    for p in demo.synthetic_stream(40, 11, vary=False):  # one offset: fallbacks
        est.observe(p)
    assert {h["reason"] for h in est.history} <= {
        "too_few_observations",
        "one_active_offset",
    }
    copy_ = FillEstimator(PUBLIC, K_fit=5)
    copy_.restore(strict(est.snapshot()))
    assert copy_.snapshot() == est.snapshot()


def _tampered(field, value):
    est = FillEstimator(PUBLIC)
    for p in demo.synthetic_stream(60, 3):
        est.observe(p)
    state = strict(est.snapshot())
    target = state
    *path, last = field.split(".")
    for key in path:
        target = target[key]
    target[last] = value
    return state


@pytest.mark.parametrize(
    "state, message",
    [
        (FillEstimator(PUBLIC, "dealer_1").snapshot(), "dealer_id"),
        (FillEstimator(PUBLIC, K_fit=7).snapshot(), "K_fit"),
        (FillEstimator(PUBLIC, lam_reg=0.1).snapshot(), "lam_reg"),
        (FillEstimator(PUBLIC, prior=(0.0, 1.0)).snapshot(), "prior"),
        (FillEstimator({"offsets": [1, 2, 4]}).snapshot(), "offsets"),
        (_tampered("schema", "other"), "schema"),
        (_tampered("theta", [0.1]), "theta"),
        (_tampered("theta", [0.0, 50.0]), "theta"),
        (_tampered("last_accepted", [9.0, 1.0]), "last_accepted"),
        (_tampered("counts.n_buys", 10_000), "counts"),
        (_tampered("counts.n_periods", -1), "counts"),
        (_tampered("counts.decisions", 3), "counts"),
        (_tampered("cells", [[[1, 7], 0, 5]]), "cell"),
        (_tampered("cells", [[[1, 2], 5, 5]]), "cell"),
        (_tampered("status", {"reason": "made_up"}), "status"),
    ],
)
def test_incompatible_checkpoints_are_rejected_without_changes(state, message):
    est = FillEstimator(PUBLIC, "dealer_0")
    for p in demo.synthetic_stream(80, 5):
        est.observe(p)
    before = strict(est.snapshot())
    with pytest.raises(ValueError, match=message):
        est.restore(state)
    assert strict(est.snapshot()) == before  # original state preserved


def test_non_strict_json_checkpoint_is_rejected():
    est = FillEstimator(PUBLIC)
    state = est.snapshot()
    state["theta"] = [math.nan, 1.0]
    before = est.snapshot()
    with pytest.raises(ValueError, match="strict JSON"):
        est.restore(state)
    assert est.snapshot() == before


def test_saved_robustness_evidence():
    e = SAVED["E_robustness"]
    assert e["solver_exception"]["reason"] == "solver_error"
    assert e["solver_exception"]["fallback_rung"] == 2
    assert (
        e["solver_exception"]["theta_used"]
        == e["solver_exception"]["previous_accepted_theta"]
    )
    assert e["non_finite_fit"]["reason"] == "non_finite"
    assert e["non_finite_fit"]["recorded_fitted_theta"] == [None, None]
    assert e["non_finite_fit"]["snapshot_strict_json_round_trip"] is True
    for r in e["incompatible_restores"].values():
        assert r["rejected"] and r["target_unchanged"]


def test_restore_rejects_incomplete_or_inconsistent_fit_records_atomically():
    source = FillEstimator(PUBLIC)
    for packet_ in demo.synthetic_stream(100, 123):
        source.observe(packet_)
    saved = strict(source.snapshot())
    assert saved["status"]["reason"] == "accepted"
    target = FillEstimator(PUBLIC)
    for packet_ in demo.synthetic_stream(63, 98):
        target.observe(packet_)
    before, diagnostics = target.snapshot(), target.diagnostics()

    def reject(state):
        with pytest.raises(ValueError):
            target.restore(state)
        assert target.snapshot() == before
        assert target.diagnostics() == diagnostics

    reject({**saved, "status": {"reason": "accepted"}})
    reject({**saved, "status": saved["history"][0]})
    reject({**saved, "history": []})
    reject({**saved, "last_accepted": None})
    reject({**saved, "theta": [0.0, 1.0]})
    reject({**saved, "theta": [True, True]})
    bad = strict(saved)
    bad["history"][0] = {"reason": bad["history"][0]["reason"]}
    reject(bad)
    # Matching the two copies alone must not bypass the record validation.
    for field in saved["status"]:
        bad = strict(saved)
        del bad["status"][field]
        del bad["history"][-1][field]
        reject(bad)
    for field, value in (
        ("decision", 101),
        ("n_fit_obs", -1),
        ("distinct_active_offsets", [7]),
        ("solver_run", False),
        ("p_buy", 1.1),
        ("status", "fallback"),
        ("fallback_rung", 3),
        ("reason", "non_finite"),
        ("theta_used", [0.0, 1.0]),
    ):
        bad = strict(saved)
        bad["status"][field] = bad["history"][-1][field] = value
        reject(bad)


def test_rung_counts_survive_restore_and_continuation(monkeypatch):
    import numpy as np

    a = FillEstimator(PUBLIC, K_fit=1000)
    fresh = a.diagnostics()
    assert fresh["fit_reason"] == "no_fit_yet"
    assert fresh["distinct_active_offsets"] == []
    assert fresh["fallback_rung_counts"] == {"0": 0, "2": 0, "3": 0}
    a.restore(strict(a.snapshot()))
    a.refit()  # too few observations
    for packet_ in demo.synthetic_stream(100, 123):
        a.observe(packet_)
    assert a.refit()["reason"] == "accepted"

    def singular(*args):
        raise np.linalg.LinAlgError("Singular matrix")

    with monkeypatch.context() as m:
        m.setattr(np.linalg, "solve", singular)
        a.refit()
    d = a.diagnostics()
    assert d["fit_reason"] == d["reason"] == "solver_error"
    assert d["fallback_active"] and d["fallback_rung"] == 2
    assert d["distinct_active_offsets"] == [1, 2, 3]
    assert d["n_fit_obs"] == a.status["n_fit_obs"]
    assert d["fallback_rung_counts"] == {"0": 1, "2": 1, "3": 1}
    d["fallback_rung_counts"]["0"] = 99
    b = FillEstimator(PUBLIC, K_fit=1000)
    b.restore(strict(a.snapshot()))
    assert b.diagnostics() == a.diagnostics()
    for packet_ in demo.synthetic_stream(50, 81):
        a.observe(packet_)
        b.observe(packet_)
    assert a.refit() == b.refit()
    assert a.snapshot() == b.snapshot()
    assert a.diagnostics() == b.diagnostics()
    assert b.diagnostics()["fallback_rung_counts"] == {"0": 2, "2": 1, "3": 1}


def test_runner_evidence_separates_grid_and_observed_errors():
    runs = SAVED["C_runner_logs_fixed_opponents"]["matchups"]
    for run in runs.values():
        assert sum(run["fallback_rung_counts"].values()) == run["refits"]
    mid = runs["fixed_mid_vs_fixed_mid"]
    # At (2, 2) the largest gap is the outside option. The grid maximum is at (3, 3).
    observed = 1 / (1 + 2 * math.exp(-2)) - 0.5
    grid = 1 / (1 + 2 * math.exp(-3)) - 1 / (1 + 2 * 2**-1.5)
    assert mid["diagnostic_max_abs_choice_error_observed"] == round(observed, 6)
    assert mid["diagnostic_max_abs_choice_error_vs_true_law"] == round(grid, 6)
    assert mid["fallback_rung_counts"] == {"0": 0, "2": 0, "3": 80}


def test_newton_converges_where_the_old_gain_rule_stalled():
    # P3-C3 found fits rejected as not_converged at the optimum: the old rule
    # stopped once a step gained < 1e-13 in a log-likelihood near -1,000, below
    # its rounding error, so acceptance depended on the machine.
    case = json.loads((ROOT / "fixtures/fill_fit_stall_case.json").read_text())
    cells = [(ds, y, c) for ds, y, c in case["cells"]]
    fit = fit_mnl(cells, case["prior"], case["lam_reg"])
    assert fit["converged"] and fit["max_abs_gradient"] < 1e-8
    assert fit["iterations"] <= 10
    # The pre-fix stopping point was already within 1e-6 of the optimum.
    old = np.array(case["pre_fix_result_linux"]["theta"])
    assert np.abs(np.asarray(fit["theta"]) - old).max() < 1e-6

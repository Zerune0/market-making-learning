"""P1-C3 checks: literature table, config schema and the worked examples in
docs/design/model_planner.md sections 9-10."""

import csv
import importlib.util
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C = load("c_reference_c3", "docs/design/planner_reference.py")
EX = load("c3_examples", "scripts/p1_c3_examples.py")
SAVED = json.loads((ROOT / "results/validation/p1_c3_spec_examples.json").read_text())
SCHEMA = json.loads((ROOT / "configs/model_planner_draft.json").read_text())


def test_literature_table_has_five_verified_rows():
    path = ROOT / "docs/literature/nearest_papers.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5
    for row in rows:
        for key in ("url_or_doi", "access_level", "reading_depth"):
            assert row[key].strip(), (row["title"], key)
        assert row["unresolved_uncertainty"].strip()
        assert row["url_or_doi"].startswith("https://doi.org/10.")
    assert (ROOT / "docs/literature/overlap.md").is_file()


def test_saved_examples_match_a_fresh_run(tmp_path):
    out = tmp_path / "examples.json"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/p1_c3_examples.py"), "--output", out],
        check=True,
        capture_output=True,
    )
    assert json.loads(out.read_text()) == SAVED


def test_documented_fit_numbers():
    fits = SAVED["fits"]
    f1 = fits["F1_accepted"]
    assert f1["accepted"] and f1["n_fit_obs"] == 78
    assert abs(f1["fill_intercept_hat"] - 1.002227) < 1e-6
    assert abs(f1["fill_sensitivity_hat"] - 0.742141) < 1e-6
    assert fits["F2_one_offset"]["reason"] == "one_active_offset"
    assert fits["F3_too_few"]["reason"] == "n_lt_N_min"
    f4 = fits["F4_out_of_bounds"]
    assert f4["converged"] and f4["reason"] == "out_of_bounds"
    assert f4["fallback_rung"] == 2 and f4["theta_used"] == f1["theta_used"]
    prior = [0.0, round(math.log(2) / 2, 6)]
    assert fits["F2_one_offset"]["cold_start_theta_used"] == prior


def test_screening_matches_agent_refit():
    """The example screener and PlannerAgent._refit accept and reject the same."""
    agent = C.PlannerAgent(allow_unapproved_fixture=True)
    agent.reset(
        dealer_id="dealer_0",
        public_config=C.FIXTURE_CONFIG,
        seed_bundle={"greedy_tie_break": 0},
        mode="training",
    )
    for case in EX.FIT_CASES.values():
        agent.cells, agent.last_good = {}, None
        for ds, y, c in case["cells"]:
            m_r = len(ds) == 2
            d_r = ds[1] if m_r else 0
            code = 0 if y is None else (1 if y == 0 else 2)
            agent.cells[(True, m_r, ds[0], d_r, code)] = c
        agent._refit()
        rec = EX.screen_and_fit(case["cells"], agent.prior)
        assert agent.fallback == (not rec["accepted"])
        if rec["accepted"]:
            assert abs(agent.theta[1] - rec["fill_sensitivity_hat"]) < 1e-6


def test_planning_example_and_policy_evaluator():
    cfg = json.loads((ROOT / "configs/debug.json").read_text())["public_config"]
    plan = SAVED["planning"]
    assert abs(plan["V_H_flat"] - 0.981031) < 1e-6
    assert int(np.argmax(plan["Q_H_flat_by_id"])) == 4
    oracle = SAVED["oracle_only"]
    truth = oracle["true_fill_in_C_parameterization"]
    V_star, _, pol_star, _ = C.plan(cfg, truth)
    # Evaluating the oracle's own policy must reproduce V_star exactly.
    assert np.allclose(EX.evaluate_policy(cfg, truth, pol_star), V_star, atol=1e-12)
    assert oracle["planning_loss_H_flat"] >= 0


def test_schema_defaults_match_reference_agent():
    defaults = {
        k: p.default
        for k, p in inspect.signature(C.PlannerAgent.__init__).parameters.items()
        if p.default is not inspect.Parameter.empty
    }
    est, opp = SCHEMA["estimator"], SCHEMA["opponent_model"]
    assert defaults["K_fit"] == est["K_fit"]
    assert defaults["N_min"] == est["N_min"]
    assert defaults["lam_reg"] == est["lam_reg"]
    assert list(defaults["beta_bounds"]) == est["beta_bounds"]
    assert defaults["intercept_max"] == est["intercept_max"]
    assert (
        defaults["estimate_side_share"]
        is est["customer_buy_share"]["estimate_side_share"]
    )
    assert defaults["prior"] is None and est["prior_override"] is None
    assert defaults["kappa"] == opp["kappa"] and defaults["zeta"] == opp["zeta"]
    assert "simulator_private" in SCHEMA["never_reads"]
    assert SCHEMA["approved_for_integration"] is False


def test_experiment_and_planner_drafts_agree():
    """Only the unapproved B3 draft may still use a fixed customer side share."""
    experiment = json.loads((ROOT / "configs/experiment_draft.json").read_text())
    reference = experiment["model_reference"]
    est, opp = SCHEMA["estimator"], SCHEMA["opponent_model"]
    assert est["prior_override"] is None
    assert est["prior_rule"] == (
        "fill_intercept_0 = 0; fill_sensitivity_0 = log(2) / (max(offsets) - min(offsets))"
    )
    assert est["arrival_probability"]["rule"] == "beta_1_1"
    assert est["customer_buy_share"]["rule"] == "beta_1_1"
    assert est["customer_buy_share"]["estimate_side_share"] is True
    expected = {
        "prior": "public_grid_log2",
        "arrival_initial": 0.5,
        "customer_buy_share": 0.5,
        "estimate_side_share": True,
        "K_fit": est["K_fit"],
        "N_min": est["N_min"],
        "lam_reg": est["lam_reg"],
        "beta_bounds": est["beta_bounds"],
        "intercept_max": est["intercept_max"],
        "kappa": opp["kappa"],
        "zeta": opp["zeta"],
    }
    if reference["estimate_side_share"] is not True:
        assert reference["estimate_side_share"] is False
        assert experiment["status"] == "draft_not_runnable"
        assert experiment["approved_for_integration"] is False
        assert SCHEMA["approved_for_integration"] is False
        expected["estimate_side_share"] = False
    assert reference == expected


def test_cold_start_side_share_changes_quote():
    """Reproduce the 25-step example from B's review with no simulator truth."""
    cfg = json.loads((ROOT / "configs/base.json").read_text())["public_config"]
    estimated = C.PlannerAgent(allow_unapproved_fixture=True)
    fixed = C.PlannerAgent(allow_unapproved_fixture=True, estimate_side_share=False)
    for agent in (estimated, fixed):
        agent.reset(
            dealer_id="dealer_0",
            public_config=cfg,
            seed_bundle={"greedy_tie_break": 0},
            mode="training",
        )

    # Start with no-arrival packets and force 20 outside rejections at 2/2.
    rng = np.random.default_rng(0)
    for step in range(25):
        feedback = C.synth_feedback(
            rng,
            dict.fromkeys(C.DEALERS, 0),
            dict.fromkeys(C.DEALERS, 4),
            cfg["horizon"] - step,
            cfg,
            {"arrival_probability": 0.0},
        )
        if step < 20:
            feedback.update(
                opportunity_occurred=True, order_side="buy", outcome="no_trade"
            )
        for agent in (estimated, fixed):
            agent.update(
                C._obs(0, 0, cfg["horizon"] - step, "dealer_0"),
                4,
                {"feedback": feedback, "terminal": False},
            )

    for agent, rho, action in ((estimated, 21 / 22, 5), (fixed, 0.5, 8)):
        diag = agent.get_diagnostics()
        assert diag["fallback_active"] and diag["n_fit_obs"] == 20
        assert diag["p_arr_hat"] == 21 / 27
        assert diag["rho_hat"] == rho
        assert agent.act(C._obs(0, 0, 25, "dealer_0")) == action

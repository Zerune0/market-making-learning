"""P4-C2: pilot interpretation of C's rehearsal of B's pilot plan.

A three-run slice of the rehearsal (one inventory Model-Q run, one
no-inventory Model-Q run and its seat swap) is rebuilt from scratch and must
reproduce the saved rows; corruptions must stop the analysis before it writes
anything.
"""

import csv
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "scripts"))

import pilot_interpretation as p4c2  # noqa: E402

from qd2.pilots import INVENTORY, plan  # noqa: E402

SAVED = ROOT / "results/pilots/interpretation/c_rehearsal"
LABEL = "c_rehearsal"
SLICE = (
    "crehearsal-0-inventory_smoke-Model-Q",
    "crehearsal-1-no_inventory_diagnostic-Model-Q",  # and its seat swap
)


def _rehearse_module():
    spec = importlib.util.spec_from_file_location(
        "rehearse_pilots", ROOT / "scripts/rehearse_pilots.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rehearse = _rehearse_module()


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(a, b, tol=1e-6):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol)
    except ValueError:
        return False


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("rehearsal")
    args = ["--output", str(out), "--attempt", "slice"]
    for text in SLICE:
        args += ["--only", text]
    assert rehearse.main(args) == 0
    return out / "slice"


@pytest.fixture(scope="module")
def analyzed(bundle, tmp_path_factory):
    out = tmp_path_factory.mktemp("analysis")
    code = p4c2.main(
        ["--pilot", str(bundle), "--label", LABEL, "--output-dir", str(out)]
    )
    assert code == 0
    return out


# ------------------------------------------------------------- the rehearsal
def test_rehearsal_follows_b_plan_with_its_own_ids_and_seeds():
    b_rows = plan(rehearse.BASE)
    ours = rehearse.rehearsal_rows()
    b_by_id = {r["run_id"]: r for r in b_rows}
    assert len(ours) == 21
    for row in ours:
        assert row["run_id"].startswith("crehearsal-")
        b = b_by_id[row["run_id"].replace("crehearsal-", "p4b1-pilot-")]
        for key in ("scenario", "pairing", "dealer_0", "dealer_1", "batch"):
            assert row[key] == b[key]
        assert row["master_seed"] != b["master_seed"]
        assert row["master_seed"] - rehearse.SEED0 == b["master_seed"] - 2026123000
        if row["scenario"] == INVENTORY:
            assert not row["swap_of"]
            assert (row["training"], row["frozen_evaluation"]) == (80, 8)
        else:
            assert (row["training"], row["frozen_evaluation"]) == (
                b["training"],
                b["frozen_evaluation"],
            )
    assert not {r["master_seed"] for r in ours} & {r["master_seed"] for r in b_rows}


def test_rehearsal_runs_are_marked_as_not_pilot_data(bundle):
    manifest = read(bundle / "manifest.csv")
    assert len(manifest) == 3
    for entry in manifest:
        assert entry["status"] == "complete"
        meta = json.loads((bundle / entry["run_id"] / "metadata.json").read_text())
        assert meta["kind"] == "c_rehearsal_not_pilot_data"
        assert meta["frozen_verified"] is True


# ----------------------------------------------------------- reproducibility
def _check_rows(fresh, saved, keys, exact=("source", "run_id", "seat", "check")):
    saved_by = {tuple(r[k] for k in keys): r for r in saved}
    assert fresh
    for row in fresh:
        key = tuple(row[k] for k in keys)
        old = saved_by[key]
        assert set(row) == set(old)
        for field, value in row.items():
            if field in exact or field == "detail" or "" in (value, old[field]):
                assert value == old[field], (key, field)
            elif field == "bellman_max_residual" or (
                row.get("check") == "plan_transitions" and field == "value"
            ):
                assert float(value) <= 1e-12 and float(old[field]) <= 1e-12
            else:
                assert close(value, old[field]), (key, field, value, old[field])


def test_slice_reproduces_saved_summary_rows(analyzed):
    fresh = read(analyzed / "pilot_summary.csv")
    assert len(fresh) == 6  # 3 runs x 2 seats
    _check_rows(fresh, read(SAVED / "pilot_summary.csv"), ("run_id", "seat"))


def test_slice_reproduces_saved_comparisons_and_transition_checks(analyzed):
    fresh = read(analyzed / "pilot_comparisons.csv")
    assert len(fresh) == 3
    _check_rows(fresh, read(SAVED / "pilot_comparisons.csv"), ("run_id",))
    fresh = read(analyzed / "pilot_transition_checks.csv")
    saved = read(SAVED / "pilot_transition_checks.csv")
    for row in fresh:
        row["n"] = ""
    counter = {}
    for rows in (fresh, saved):
        counter.clear()
        for row in rows:
            k = (row["run_id"], row["seat"], row["check"])
            counter[k] = counter.get(k, 0) + 1
            row["n"] = str(counter[k])
    _check_rows(fresh, saved, ("run_id", "seat", "check", "n"))


# ------------------------------------------------------ attribution and counts
def test_results_are_attributed_by_learner_not_seat(analyzed):
    seats = read(analyzed / "pilot_summary.csv")
    comparisons = read(analyzed / "pilot_comparisons.csv")
    swap = [c for c in comparisons if c["swap"] == "True"]
    original = [c for c in comparisons if c["run_id"] == swap[0]["stream"]]
    assert len(swap) == 1 and len(original) == 1
    assert swap[0]["model_seat"] != original[0]["model_seat"]
    for c in comparisons:
        mine = {s["learner"]: s for s in seats if s["run_id"] == c["run_id"]}
        assert mine["Model"]["seat"] == c["model_seat"]
        assert mine["Q"]["seat"] != c["model_seat"]
        # Paired differences of complete columns equal differences of means.
        for key in ("profit", "reward_sum", "fills", "mean_q2"):
            diff = float(mine["Model"][f"{key}_mean"]) - float(mine["Q"][f"{key}_mean"])
            assert close(diff, c[f"model_minus_q_{key}"], 2e-6)
        # Only the model seat carries model diagnostics.
        assert mine["Model"]["decision_states"] and not mine["Q"]["decision_states"]


def test_counts_are_derived_from_the_runs(analyzed):
    seats = read(analyzed / "pilot_summary.csv")
    expected = {"inventory": ("80", "8"), "no inventory": ("100", "50")}
    for s in seats:
        assert (s["training_episodes"], s["frozen_episodes"]) == expected[s["market"]]
    for c in read(analyzed / "pilot_comparisons.csv"):
        assert c["episodes"] == expected[c["market"]][1]
        assert c["model_minus_q_profit_n"] == c["episodes"]


def test_pooled_rows_treat_a_run_and_its_swap_as_one_stream(analyzed):
    pooled = {
        (r["market"], r["quantity"]): r
        for r in read(analyzed / "pilot_pooled_comparisons.csv")
    }
    row = pooled[("no inventory", "model_minus_q_profit")]
    assert (row["streams"], row["runs"]) == ("1", "2")
    assert row["se_over_streams"] == "" and row["ci95_low"] == ""
    comparisons = read(analyzed / "pilot_comparisons.csv")
    runs = [
        float(c["model_minus_q_profit"]) for c in comparisons if "no_inv" in c["run_id"]
    ]
    assert close(float(row["stream_values"]), np.mean(runs))


def test_saved_pooled_rows_match_the_saved_per_run_rows():
    comparisons = read(SAVED / "pilot_comparisons.csv")
    for row in read(SAVED / "pilot_pooled_comparisons.csv"):
        key = row["quantity"]
        group = [c for c in comparisons if c["market"] == row["market"]]
        streams = {}
        for c in group:
            if c[key] != "":
                streams.setdefault(c["stream"], []).append(float(c[key]))
        values = [np.mean(v) for _, v in sorted(streams.items())]
        assert int(row["streams"]) == len(values)
        assert int(row["runs"]) == len(group)
        if not values:
            continue
        assert close(row["mean"], np.mean(values), 2e-6)
        if len(values) > 1:
            se = np.std(values, ddof=1) / math.sqrt(len(values))
            assert close(row["se_over_streams"], se, 2e-6)
            half = p4c2.p4c1.critical(len(values)) * se
            assert close(row["ci95_low"], np.mean(values) - half, 5e-6)
            # A t interval over streams: wider than normal with few streams.
            assert half >= 1.96 * se and (se == 0 or half > 1.96 * se)
        assert int(row["positive_streams"]) == sum(v > 0 for v in values)


# -------------------------------------------------------------- fail-fast
def _corrupt_summary_value(folder):
    path = next(folder.glob("*inventory_smoke-Model-Q/summary.jsonl"))
    lines = path.read_text().splitlines()
    last = json.loads(lines[-1])
    last["dealers"]["dealer_0"]["profit"] += 1.0
    lines[-1] = json.dumps(last)
    path.write_text("\n".join(lines) + "\n")


def _drop_summary_line(folder):
    path = next(folder.glob("*inventory_smoke-Model-Q/summary.jsonl"))
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")


def _drop_raw_line(folder):
    path = next(folder.glob("*inventory_smoke-Model-Q/raw.jsonl"))
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")


def _fail_manifest(folder):
    path = folder / "manifest.csv"
    path.write_text(path.read_text().replace(",complete,", ",failed,", 1))


CORRUPTIONS = {
    "summary value": (_corrupt_summary_value, "from the raw rows"),
    "summary missing": (_drop_summary_line, "episode summaries do not match"),
    "raw row missing": (_drop_raw_line, ""),
    "manifest failed": (_fail_manifest, ""),
}


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_integrity_failures_write_nothing(name, bundle, tmp_path, capsys):
    corrupt, message = CORRUPTIONS[name]
    folder = tmp_path / "bad"
    shutil.copytree(bundle, folder)
    corrupt(folder)
    out = tmp_path / "out"
    code = p4c2.main(["--pilot", str(folder), "--label", "x", "--output-dir", str(out)])
    err = capsys.readouterr().err
    assert code == 1
    assert not out.exists()
    assert "integrity checks failed" in err and message in err


def test_a_second_copy_of_the_same_batch_is_rejected(bundle, tmp_path, capsys):
    out = tmp_path / "out"
    argv = ["--pilot", str(bundle), "--pilot", str(bundle), "--label", "a"]
    code = p4c2.main(argv + ["--label", "a", "--output-dir", str(out)])
    assert code == 1 and not out.exists()
    assert "share this source and run ID" in capsys.readouterr().err


def test_default_output_folder_is_named_by_label(monkeypatch, bundle, tmp_path):
    monkeypatch.setattr(p4c2, "OUT", tmp_path)
    assert p4c2.main(["--pilot", str(bundle), "--label", "pilot_batch_0"]) == 0
    assert (tmp_path / "interpretation/pilot_batch_0/pilot_summary.csv").exists()


# ------------------------------------------------------ model diagnostics
@pytest.fixture(scope="module")
def model_seat(bundle):
    runs = p4c2.load(bundle, LABEL)
    run = next(r for r in runs if r["run_id"] == SLICE[0])
    dealer = next(d for d in p4c2.DEALERS if run["plan"][d] == "Model")
    agent = p4c2.p4c1.frozen_learner(run["models"][dealer])
    return run, agent


def test_decision_comparison_agrees_when_the_plan_is_the_known_one(model_seat):
    run, agent = model_seat
    config = run["config"]
    belief = agent.opponent.tensor(agent._plan_inputs["opponent_counts"])
    _, q_known = p4c2.backward(config["public_config"], p4c2.true_fill(config), belief)
    agent.Q, saved = q_known, agent.Q
    rows = run["sets"]["frozen_evaluation"]
    try:
        same = p4c2.decision_comparison(agent, config, rows)
        agent.Q = -q_known  # the worst plan: it prefers the known-worst quotes
        bad = p4c2.decision_comparison(agent, config, rows)
    finally:
        agent.Q = saved
    assert same["decision_agreement_share"] == 1.0
    assert bad["decision_agreement_share"] < 0.5
    # The loss is for the action actually taken, so it does not move with Q.
    assert same["known_model_loss_mean"] == bad["known_model_loss_mean"]


def test_decision_loss_is_measured_for_the_logged_action(model_seat):
    run, agent = model_seat
    rows = [json.loads(json.dumps(r)) for r in run["sets"]["frozen_evaluation"]]
    base = p4c2.decision_comparison(agent, run["config"], rows)
    worst_state, _ = base["worst"][1], base["worst"][2]
    config = run["config"]
    belief = agent.opponent.tensor(agent._plan_inputs["opponent_counts"])
    _, q_known = p4c2.backward(config["public_config"], p4c2.true_fill(config), belief)
    q1, q2, h = worst_state
    worst_action = int(np.argmin(q_known[h, q1 + 2, q2 + 2]))
    for r in rows:
        info = r["dealers"][agent.dealer_id]
        if tuple(info["state"]) == worst_state:
            info["action_id"] = worst_action
    changed = p4c2.decision_comparison(agent, config, rows)
    assert changed["known_model_loss_max"] > base["known_model_loss_max"]


def test_transition_check_reports_row_sum_and_mask_errors(model_seat, monkeypatch):
    run, agent = model_seat
    clean = p4c2.transition_check(agent, run["config"])
    assert clean["max_abs_row_sum_minus_1"] < 1e-12
    assert clean["masked_outcomes_with_positive_probability"] == 0

    real_marginal, real_rows = p4c2.marginal, p4c2.transition_rows

    def leaky(T, pi):
        P = real_marginal(T, pi).copy()
        P[4, :, :, p4c2.OUTCOMES.index("own_buys")] = 0.01
        return P

    def off_by_one(*args):
        rows = real_rows(*args)
        first = next(iter(rows[0]["next"]))
        rows[0]["next"][first] += 0.1
        return rows

    monkeypatch.setattr(p4c2, "marginal", leaky)
    monkeypatch.setattr(p4c2, "transition_rows", off_by_one)
    broken = p4c2.transition_check(agent, run["config"])
    assert broken["masked_outcomes_with_positive_probability"] > 0
    assert math.isclose(broken["max_abs_row_sum_minus_1"], 0.1, abs_tol=1e-9)


def test_no_illegal_actions_and_full_inventory_shares(analyzed):
    for s in read(analyzed / "pilot_summary.csv"):
        assert s["illegal_actions"] == "0"
        shares = sum(float(s[f"inventory_share_{q}"]) for q in range(-2, 3))
        assert close(shares, 1.0, 5e-6)


@pytest.mark.parametrize(
    "name",
    [
        "pilot_returns.svg",
        "pilot_inventory.svg",
        "pilot_quotes_executions.svg",
        "pilot_mechanism_checks.svg",
    ],
)
def test_plots_carry_the_source_label(name, analyzed):
    text = (analyzed / name).read_text(encoding="utf-8")
    assert "c_rehearsal" in text and "frozen evaluation" in text
    saved = (SAVED / name).read_text(encoding="utf-8")
    assert "c_rehearsal: provisional pilot interpretation" in saved


def _fake_run(stream, run_id, diffs):
    summaries = [
        {
            "mode": "frozen_evaluation",
            "episode": i,
            "dealers": {
                "dealer_0": {k: d for k in p4c2.COMPARED},
                "dealer_1": dict.fromkeys(p4c2.COMPARED, 0.0),
            },
        }
        for i, d in enumerate(diffs)
    ]
    plan_row = {"dealer_0": "Model", "dealer_1": "Q", "scenario": INVENTORY}
    return {
        "source": "s",
        "stream": stream,
        "run_id": run_id,
        "plan": plan_row,
        "summaries": summaries,
    }


def test_pooled_interval_is_a_t_interval_over_streams():
    runs = [
        _fake_run("a", "a", [1.0, 3.0]),  # stream mean 2
        _fake_run("a", "a-swap", [4.0]),  # same stream: (2 + 4) / 2 = 3
        _fake_run("b", "b", [5.0]),
        _fake_run("c", "c", [-2.0]),
    ]
    row = next(
        r
        for r in p4c2.pooled_comparisons(runs)
        if r["quantity"] == "model_minus_q_profit"
    )
    values = [3.0, 5.0, -2.0]
    se = np.std(values, ddof=1) / math.sqrt(3)
    assert row["streams"] == 3 and row["runs"] == 4
    assert row["positive_streams"] == 2
    assert close(row["mean"], 2.0)
    assert close(row["ci95_high"], 2.0 + 4.302653 * se, 1e-5)


def test_an_illegal_action_is_counted(model_seat):
    run, agent = model_seat
    row = run["sets"]["frozen_evaluation"][0]
    dealer = next(d for d in p4c2.DEALERS if run["plan"][d] == "Q")
    info = row["dealers"][dealer]
    saved = info["action_id"]
    info["action_id"] = max(info["legal_ids"]) + 100
    try:
        seats, _ = p4c2.seat_rows(run)
    finally:
        info["action_id"] = saved
    counts = {s["seat"]: s["illegal_actions"] for s in seats}
    assert counts[dealer] == 1 and counts[p4c2.p4c1.other(dealer)] == 0


def test_worst_transition_picks_do_not_depend_on_float_noise(model_seat, monkeypatch):
    """Many held-out records tie exactly; 1e-15 noise (as between machines)
    must not change which ones are saved."""
    import random

    run, _ = model_seat
    _, clean = p4c2.seat_rows(run)
    real = p4c2.p4c1.evaluate_records

    def noisy(*args, **kwargs):
        records, rnd = real(*args, **kwargs), random.Random(7)
        for r in records:
            r["tv"] += rnd.uniform(-1e-15, 1e-15)
        return records

    monkeypatch.setattr(p4c2.p4c1, "evaluate_records", noisy)
    _, shaken = p4c2.seat_rows(run)
    assert [t["detail"] for t in clean] == [t["detail"] for t in shaken]


# ------------------------------------------------------------- seed level
def test_seed_rows_average_the_two_seats_of_a_seed():
    seats = read(SAVED / "pilot_summary.csv")
    for s in seats:
        s["swap"] = s["swap"] == "True"
        for k in p4c2.SEED_METRICS:
            s[k] = float(s[k]) if s[k] != "" else None
    rows = p4c2.seed_rows(seats)
    groups = {}
    for r in rows:
        groups.setdefault((r["market"], r["pairing"], r["learner"]), []).append(r)
    # One row per seed in every group, swaps separate.
    assert len(groups) == 10
    assert all(len(g) == 3 for g in groups.values())
    for (market, pairing, learner), group in groups.items():
        symmetric = pairing in ("Q-Q", "Model-Model")
        assert all(r["seats"] == (2 if symmetric else 1) for r in group)
    # Values are the mean of the seed's seats (executed spread: seats that filled).
    q_q = [s for s in seats if s["pairing"] == "Q-Q" and s["market"] == "inventory"]
    for r in groups[("inventory", "Q-Q", "Q")]:
        mine = [s for s in q_q if s["seed_batch"] == r["seed_batch"]]
        for key in ("profit_mean", "reward_sum_mean", "inventory_share_0"):
            assert close(r[key], np.mean([s[key] for s in mine]))
    saved = read(SAVED / "pilot_seed_level.csv")
    assert len(saved) == len(rows) == 30
    for a, b in zip(saved, rows):
        for key in ("profit_mean", "reward_sum_mean", "executed_spread_mean"):
            assert close(a[key], "" if b[key] is None else b[key])


def test_figures_get_seed_rows_not_seat_rows(bundle, tmp_path, monkeypatch):
    seen = {}

    def capture(seeds, comparisons, out, label):
        seen["rows"] = seeds

    monkeypatch.setattr(p4c2, "plots", capture)
    out = tmp_path / "out"
    assert p4c2.main(["--pilot", str(bundle), "--output-dir", str(out)]) == 0
    rows = seen["rows"]
    assert rows == read_typed(out / "pilot_seed_level.csv", rows)
    # Slice: 3 mixed runs -> 6 seed rows, each from one seat.
    assert len(rows) == 6 and all(r["seats"] == 1 for r in rows)


def read_typed(path, like):
    """Saved seed rows with the types of ``like`` (CSV gives strings)."""
    out = []
    for saved, ref in zip(read(path), like):
        row = {}
        for key, value in saved.items():
            r = ref[key]
            row[key] = (
                None
                if value == ""
                else type(r)(value)
                if not isinstance(r, bool)
                else value == "True"
            )
        out.append(row)
    return out


def test_returns_figure_shows_raw_profit_and_penalized_return(analyzed):
    text = (analyzed / "pilot_returns.svg").read_text(encoding="utf-8")
    assert "raw profit per episode" in text
    assert "penalized return per episode" in text
    for name in ("pilot_returns.svg", "pilot_quotes_executions.svg"):
        text = (SAVED / name).read_text(encoding="utf-8")
        assert "one dot per seed" in text and "two seats of a seed are" in text
    assert "one line per seed" in (SAVED / "pilot_inventory.svg").read_text(
        encoding="utf-8"
    )

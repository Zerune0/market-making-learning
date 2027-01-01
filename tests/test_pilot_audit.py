"""P4-A2: the pilot audit accepts real logs and names the step, reason and owner of a fault."""

import csv
import json
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import audit_pilots as audit  # noqa: E402

BASE = audit.load_config(ROOT / "configs/base.json")
RUN = "p4b1-preflight-0-inventory_smoke-Q-Q"
MIXED = "p4b1-preflight-0-inventory_smoke-Model-Q"


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    folder = tmp_path_factory.mktemp("archive")
    with ZipFile(audit.ARCHIVE) as bundle:
        bundle.extractall(folder)
    return folder


def failures(folder, name=RUN):
    _, _, checks = audit.audit_run(folder / name, BASE, audit.planned(BASE))
    return {k: c for k, c in checks.items() if c.failed}


def edited(archive, tmp_path, change, name=RUN):
    """Copy one run and change its exported steps."""
    shutil.copytree(archive / name, tmp_path / name)
    path = tmp_path / name / "raw.jsonl"
    rows = audit.read_lines(path)
    change(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return failures(tmp_path, name)


def test_archive_passes_every_check_and_matches_the_saved_table(archive):
    records = audit.audit_folder(archive, "P4-B1 preflight archive", BASE)
    checks = [r for r in records if r["kind"] == "check"]
    assert {r["status"] for r in checks} == {"pass"}
    assert len({r["run_id"] for r in checks if r["run_id"]}) == 8
    assert sum(r["check"] == "seat_swap" for r in checks) == 2
    path = ROOT / "results/validation/pilot_audit.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert {r["status"] for r in saved} == {"pass"}
    ours = [r for r in saved if r["source"] == "P4-B1 preflight archive"]
    assert ours == [{k: str(v) for k, v in r.items()} for r in records]


def test_saved_table_shows_each_difficult_step_for_every_inventory_pairing():
    path = ROOT / "results/validation/pilot_audit.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["kind"] == "sampled_step"]
    for pairing in ("Q-Q", "Model-Q", "Model-Model"):
        shown = {
            r["check"]
            for r in rows
            if r["pairing"] == pairing and r["scenario"] == "inventory_smoke"
        }
        assert shown == set(audit.KINDS)


def test_saved_benchmarks_and_q_trace_match_this_market():
    assert {r["status"] for r in audit.shared_checks(BASE)} == {"pass"}


def test_wrong_reward_is_located(archive, tmp_path):
    def change(rows):
        rows[49]["dealers"]["dealer_1"]["reward"] += 0.2  # Liquidation left out.

    found = edited(archive, tmp_path, change)
    assert set(found) == {"wealth_and_rewards"}
    where, reason = found["wealth_and_rewards"].flags[0]
    assert where == ("training", 0, 49)
    assert reason.startswith("dealer_1 reward")


def test_same_wrong_penalty_in_reward_and_log_is_still_found(archive, tmp_path):
    """A log can agree with itself and still break the rules."""

    def change(rows):
        seat = next(
            r["dealers"]["dealer_0"]
            for r in rows
            if r["dealers"]["dealer_0"]["penalty"]
        )
        seat["reward"] += seat["penalty"]
        seat["penalty"] = 0.0

    assert set(edited(archive, tmp_path, change)) == {"wealth_and_rewards"}


def test_open_mask_at_the_limit_is_found(archive, tmp_path):
    def change(rows):
        for r in rows:
            for d, q in r["feedback"]["shared_state"]["inventories"].items():
                if abs(q) == 2:
                    r["feedback"]["action_masks"][d] = {"bid": True, "ask": True}
                    return

    assert set(edited(archive, tmp_path, change)) == {"actions_and_masks"}


def test_winner_that_the_seed_did_not_choose_is_found(archive, tmp_path):
    """The accounting stays consistent, so only the redraw can notice this."""

    def change(rows):
        row = next(r for r in rows if r["feedback"]["outcome"] == "no_trade")
        row["feedback"].update(
            outcome=None, order_side=None, opportunity_occurred=False
        )

    found = edited(archive, tmp_path, change)
    assert set(found) == {"market_events", "episode_summary", "restart_journal"}


def test_exploration_from_the_wrong_stream_is_found(archive, tmp_path):
    def change(rows):
        seats = rows[0]["dealers"]
        seats["dealer_0"]["exploration_flag"] ^= True

    found = edited(archive, tmp_path, change, MIXED)
    assert set(found) == {"decision_order", "restart_journal"}


def test_missing_step_is_found(archive, tmp_path):
    assert set(edited(archive, tmp_path, lambda rows: rows.pop(7))) == {"complete"}


def test_changed_market_is_found(archive, tmp_path):
    shutil.copytree(archive / RUN, tmp_path / RUN)
    path = tmp_path / RUN / "settings.json"
    settings = json.loads(path.read_text("utf-8"))
    settings["environment"]["simulator_private"]["fill_sensitivity"] = 0.9
    path.write_text(json.dumps(settings), encoding="utf-8")
    assert "configuration" in failures(tmp_path)


def test_failed_or_missing_runs_are_reported_with_an_owner(archive, tmp_path):
    folder = tmp_path / "review"
    folder.mkdir()
    shutil.copytree(archive / RUN, folder / RUN)
    shutil.copy(archive / "manifest.csv", folder)
    records = audit.audit_folder(folder, "partial", BASE)
    failed = [r for r in records if r["status"] == "fail"]
    assert len(failed) == 7
    assert {(r["check"], r["owner"]) for r in failed} == {("complete", "B")}


def test_a_batch_plan_saved_once_is_read(archive, tmp_path):
    """P4-B2 saves its settings for the whole batch, not for each run."""
    shutil.copytree(archive / RUN, tmp_path / RUN)
    settings = json.loads((tmp_path / RUN / "settings.json").read_text("utf-8"))
    (tmp_path / RUN / "settings.json").unlink()
    (tmp_path / "settings.json").write_text(json.dumps({"plan": [settings["plan"]]}))
    records = audit.audit_folder(tmp_path, "batch", BASE)
    assert {r["status"] for r in records} == {"pass"}


def test_profile_covers_every_owner_and_fixes_keep_all_values(tmp_path):
    """The script itself stops if a fix changes a step, policy or transition."""
    import profile_pilots as profile

    path = tmp_path / "profile.csv"
    profile.main(["--quick", "--output", str(path)])
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    timed = [r for r in rows if r["kind"] == "time"]
    assert {r["pairing"] for r in timed} == {"Q-Q", "Model-Q", "Model-Model"}
    assert {r["owner"] for r in timed if r["part"] != "total"} == {"A", "B", "C"}
    assert all(float(r["ms_per_episode"]) > 0 for r in timed)
    fixes = [r["result"] for r in rows if r["kind"] == "fix"]
    assert len(fixes) == 2 and all(r.startswith("same ") for r in fixes)

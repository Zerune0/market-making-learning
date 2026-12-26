"""P2-C2: independent arithmetic and Monte Carlo checks of the known-model oracle."""

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.planning import solve  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "check_oracle_mc", ROOT / "scripts/check_oracle_mc.py"
)
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

SAVED = ROOT / "results/validation/oracle_mc_checks.csv"


def saved_rows():
    with SAVED.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_independent_calculator_does_not_reuse_planner_logic():
    text = (ROOT / "scripts/check_oracle_mc.py").read_text(encoding="utf-8")
    # The script may call solve() for the values it checks, nothing else.
    assert "from qd2.planning import solve" in text
    for name in ("KnownModel", "marginal_transitions", "branches", "side_mask"):
        assert name not in text


def test_short_horizon_arithmetic_matches_oracle():
    for name in ("debug", "base"):
        rows = mc.arithmetic_rows(name)
        assert len(rows) == len(mc.START_PAIRS) * 2 * 9
        assert all(r["passed"] for r in rows)


def test_hand_value_at_opposite_boundaries():
    """(q_self, q_opp) = (+2, -2), debug law, id 4 vs id 4, h = 1.

    Own bid and opponent ask are disabled. A buyer sees only my ask at 2.
    A seller sees only the opponent's bid at 2. Both can choose the outside option.
    """
    envelope = json.loads((ROOT / "configs/debug.json").read_text())
    w = math.exp(-0.5 * 2)
    p_sell_to_buyer = 0.8 * 0.5 * w / (1 + w)  # only my ask is live on that side
    reward = 2 - 0.05 - 0.1 * 1**2 - 0.2 * 1  # q: +2 -> +1
    p_no_own_fill = 1 - p_sell_to_buyer
    hold = -0.1 * 2**2 - 0.2 * 2  # keep q = +2 to the end
    hand = p_sell_to_buyer * reward + p_no_own_fill * hold
    assert math.isclose(
        solve(envelope, 4)["Q"][1][(2, -2)][4], hand, rel_tol=0, abs_tol=1e-12
    )


def test_saved_evidence_passes_and_arithmetic_reproduces():
    rows = saved_rows()
    assert all(r["passed"] == "True" for r in rows)
    arith = [r for r in rows if r["check"] == "arithmetic"]
    fresh = mc.arithmetic_rows("debug") + mc.arithmetic_rows("base")
    assert len(arith) == len(fresh) == 180
    for old, new in zip(arith, fresh):
        assert old["comparison_value"] == new["comparison_value"]
        assert old["oracle_value"] == new["oracle_value"]
    mc_rows = [r for r in rows if r["check"] == "monte_carlo"]
    assert len(mc_rows) == len(mc.START_PAIRS)
    assert {(int(r["q_self"]), int(r["q_opp"])) for r in mc_rows} == set(mc.START_PAIRS)
    for r in mc_rows:
        assert int(r["mc_episodes"]) == mc.EVIDENCE_EPISODES == 2000
        assert abs(float(r["z_score"])) <= mc.MC_Z_LIMIT


def test_monte_carlo_is_reproducible_from_seeds():
    first = mc.monte_carlo_rows(30)
    second = mc.monte_carlo_rows(30)
    assert [r["comparison_value"] for r in first] == [
        r["comparison_value"] for r in second
    ]


def test_masked_orders_never_query_out_of_bounds_inventory():
    cfg = json.loads((ROOT / "configs/base.json").read_text())
    low, high = cfg["public_config"]["inventory_bounds"]

    def continuation(i, j):
        assert low <= i <= high and low <= j <= high
        return 0.0

    for i in (low, high):
        for j in (low, high):
            mc.independent_q(cfg, i, j, 4, 2, v_next=continuation)


def test_quick_run_preserves_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "ROOT", tmp_path)
    # Exercise real CSV routing without running 10,000 episodes in CI.
    monkeypatch.setattr(
        mc, "arithmetic_rows", lambda name: [dict(abs_diff=0, passed=True)]
    )
    monkeypatch.setattr(
        mc, "monte_carlo_rows", lambda n: [dict(mc_episodes=n, passed=True)]
    )
    evidence = tmp_path / "results/validation/oracle_mc_checks.csv"
    assert mc.main([]) == 0
    original = evidence.read_bytes()
    assert b"2000" in original

    assert mc.main(["--episodes", "400"]) == 0
    quick = tmp_path / "results/local/oracle_mc_checks_400.csv"
    assert b"400" in quick.read_bytes()
    assert evidence.read_bytes() == original
    assert mc.main(["--episodes", "400", "--output", "custom.csv"]) == 0
    assert (tmp_path / "custom.csv").read_bytes() == quick.read_bytes()

    for output in (str(evidence), "results/local/../validation/oracle_mc_checks.csv"):
        with pytest.raises(SystemExit) as exc:
            mc.main(["--episodes", "400", "--output", output])
        assert exc.value.code == 2
        assert evidence.read_bytes() == original


@pytest.mark.parametrize("episodes", [-1, 0, 1])
def test_too_few_episodes_rejected_before_running(episodes, tmp_path, capsys):
    out = tmp_path / "invalid.csv"
    with pytest.raises(SystemExit) as exc:
        mc.main(["--episodes", str(episodes), "--output", str(out)])
    assert exc.value.code == 2
    assert "at least 2" in capsys.readouterr().err
    assert not out.exists()
    with pytest.raises(ValueError, match="At least two"):
        mc.monte_carlo_rows(episodes)

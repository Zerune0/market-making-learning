"""Cross-check A's exact diagnostic against C's independently written planner."""

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ORACLE = load_module("a_oracle", "scripts/oracle_headroom.py")
C = load_module("c_oracle", "docs/design/planner_reference.py")
CHECK = load_module("a_accounting", "scripts/check_accounting_fixtures.py")
BASE = json.loads((ROOT / "configs/base.json").read_text())
SAVED = json.loads((ROOT / "results/validation/p1_a3_oracle_headroom.json").read_text())


@pytest.mark.parametrize("beta", [0.5, 1.0])
@pytest.mark.parametrize("opponent", ORACLE.OPPONENTS)
def test_all_states_actions_horizons_and_baselines_against_c(beta, opponent):
    config = copy.deepcopy(BASE)
    config["simulator_private"]["fill_sensitivity"] = beta
    actual = ORACLE.solve(config, opponent)
    public, private = config["public_config"], config["simulator_private"]
    hmax = public["horizon"]
    fill = {
        k: private[k]
        for k in ("fill_intercept", "fill_sensitivity", "arrival_probability")
    }
    fill["buy_share"] = private["customer_buy_probability"]
    pi = np.zeros((hmax + 1, 5, 5, 9))
    for j, rival_q in enumerate(range(-2, 3)):
        for a, probability in ORACLE.opponent_actions(opponent):
            pi[:, :, j, C.canon(rival_q, a)] += probability
    reference_v, reference_q, _, _ = C.plan(public, fill, pi)
    for h in range(1, hmax + 1):
        for q0, q1 in ORACLE.STATES:
            assert actual["values"][h][q0, q1] == pytest.approx(
                reference_v[h, q0 + 2, q1 + 2], abs=1e-10, rel=0
            )
            assert actual["q_values"][h][q0, q1] == pytest.approx(
                reference_q[h, q0 + 2, q1 + 2], abs=1e-10, rel=0
            )
    # Independently evaluate each constant policy using C's transition/reward
    # tensors, rather than substituting an optimal continuation into a baseline.
    transitions = np.einsum("ijl,ijklo->ijko", pi[1], C.build_base(public, fill))
    rewards = C.build_rewards(public)
    for action in range(9):
        previous = np.zeros((5, 5))
        for h in range(1, hmax + 1):
            next_values = previous[C.NEXT[..., 0], C.NEXT[..., 1]]
            current = np.sum(
                transitions[:, :, action]
                * (
                    rewards[int(h == 1), :, action][:, None, :]
                    + public["gamma"] * next_values
                ),
                axis=-1,
            )
            for q0, q1 in ORACLE.STATES:
                assert actual["constant"][action][h][q0, q1] == pytest.approx(
                    current[q0 + 2, q1 + 2], abs=1e-10, rel=0
                )
            previous = current
    # Persisted evidence must be regenerated when parameters/logic change.
    summary = ORACLE.summarize(config, opponent, actual)
    saved = next(
        s
        for s in SAVED["scenarios"]
        if s["sensitivity"] == beta and s["opponent"] == opponent
    )
    assert saved["scenario_parameter_fingerprint"] == CHECK.parameter_fingerprint(
        config
    )
    assert summary["flat_optimal_ids_over_all_h_and_rival_inventories"] == (
        [8] if beta == 0.5 else [4]
    )
    for generated, stored in zip(
        summary["horizon_curve"], saved["horizon_curve"], strict=True
    ):
        assert (
            generated["optimal_ids_at_rival_inventory_zero"]
            == stored["optimal_ids_at_rival_inventory_zero"]
        )
        assert generated["best_constant_ids"] == stored["best_constant_ids"]
        for field in ("oracle_return", "widest_return", "best_constant_return"):
            assert generated[field] == pytest.approx(stored[field], abs=1e-10, rel=0)
        for field in ("widest_headroom", "best_constant_headroom"):
            assert generated[field] == pytest.approx(stored[field], abs=1e-10, rel=0)
    assert saved["final_horizon"] == saved["horizon_curve"][-1]


def test_one_period_literal_terminal_payoff():
    config = copy.deepcopy(BASE)
    config["public_config"]["horizon"] = 1
    result = ORACLE.solve(config, "fixed_widest")
    # At q=(0,0), own ID4, rival ID8: each own fill earns 2 - .05 - .1 - .2.
    # Buy/sell shares sum to one. Rival fills and nonfills leave own q=0.
    expected = 0.8 * math.exp(-2) / (1 + math.exp(-2) + math.exp(-3)) * 1.65
    assert result["q_values"][1][0, 0][4] == pytest.approx(expected, abs=1e-12, rel=0)
    assert ORACLE.best_ids(result["q_values"][1][0, 0]) == [4]


def test_unsupported_price_drift_is_not_silently_dropped():
    config = copy.deepcopy(BASE)
    config["simulator_private"]["price_increments"] = [0, 1, 2]
    with pytest.raises(ValueError, match="zero-mean"):
        ORACLE.solve(config, "fixed_widest")


def test_saved_evidence_identity_and_percent_denominators():
    configs = {
        p: json.loads((ROOT / p).read_text())
        for p in ("configs/base.json", "configs/debug.json")
    }
    fixtures = json.loads((ROOT / "fixtures/accounting_cases.json").read_text())
    for field, expected in CHECK.proposal_identity(configs, fixtures).items():
        assert SAVED[field] == expected
    assert (
        SAVED["oracle_source_sha256"]
        == hashlib.sha256(
            (ROOT / "scripts/oracle_headroom.py").read_bytes()
        ).hexdigest()
    )
    assert ORACLE.gaps(2, 1) == {
        "absolute_gap": 1,
        "gap_fraction_of_oracle": 0.5,
        "uplift_fraction_of_baseline": 1.0,
    }
    assert ORACLE.gaps(1, 0)["uplift_fraction_of_baseline"] is None

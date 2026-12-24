"""P2-C2: check the known-model oracle against independent arithmetic and Monte Carlo.

Part 1 recomputes horizon-one and horizon-two action values with a separate scalar
calculation that does not import or reuse src/qd2/planning.py, then compares them
with the oracle.

Part 2 plays the oracle's greedy policy against a fixed opponent in A's simulator
through B's runner (frozen evaluation, independent per-episode environment
streams), and compares the mean discounted penalized return with the oracle value
using the Monte Carlo standard error.

    python scripts/check_oracle_mc.py
    python scripts/check_oracle_mc.py --episodes 400   # results/local/oracle_mc_checks_400.csv
"""

import argparse
import csv
import json
import math
import statistics
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.agents.base import DEALERS  # noqa: E402
from qd2.agents.baselines import AgentRuntime, FixedAgent  # noqa: E402
from qd2.env import MarketEnvironment  # noqa: E402
from qd2.planning import solve  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402

OPPONENT_ID = 4  # bid 2 / ask 2 in every state
START_PAIRS = [(0, 0), (-2, 2), (2, -2), (2, 2), (-1, 1)]
ARITH_TOL = 1e-12
MC_Z_LIMIT = 3.0
MASTER_SEED = 20261224
EVIDENCE_EPISODES = 2000
EVIDENCE_PATH = Path("results/validation/oracle_mc_checks.csv")
FIELDS = (
    "check",
    "config",
    "opponent_id",
    "q_self",
    "q_opp",
    "time_remaining",
    "action_id",
    "oracle_value",
    "comparison_value",
    "abs_diff",
    "tolerance",
    "mc_episodes",
    "mc_std_error",
    "z_score",
    "passed",
)


# ---------------------------------------------------------------- Part 1 ---------
def independent_q(envelope, q_self, q_opp, action, h, v_next=None):
    """Q_h for dealer_0 vs a fixed opponent id, written out term by term.

    Shares no code with planning.py. ``v_next(q_self', q_opp')`` is V_{h-1};
    it is ignored at h = 1, where the continuation is zero by definition.
    """
    pub, pri = envelope["public_config"], envelope["simulator_private"]
    off, low, high = pub["offsets"], *pub["inventory_bounds"]
    gamma, fee, lam, c = (
        pub["gamma"],
        pub["fee"],
        pub["inventory_penalty"],
        pub["liquidation_cost"],
    )
    p_arr, p_buy = pri["arrival_probability"], pri["customer_buy_probability"]
    mean_move = sum(
        dx * p
        for dx, p in zip(pri["price_increments"], pri["price_increment_probabilities"])
    )

    def weight(offset, enabled):
        if not enabled:
            return 0.0
        return math.exp(pri["fill_intercept"] - pri["fill_sensitivity"] * offset)

    my_bid, my_ask = off[action // 3], off[action % 3]
    op_bid, op_ask = off[OPPONENT_ID // 3], off[OPPONENT_ID % 3]
    # A buying customer lifts asks; a selling customer hits bids.
    w_me_ask, w_op_ask = weight(my_ask, q_self > low), weight(op_ask, q_opp > low)
    w_me_bid, w_op_bid = weight(my_bid, q_self < high), weight(op_bid, q_opp < high)
    out = pri["outside_weight"]
    den_buy = out + w_me_ask + w_op_ask
    den_sell = out + w_me_bid + w_op_bid

    # (probability, my next inventory, opponent next inventory, my trade cash)
    events = [
        (p_arr * p_buy * w_me_ask / den_buy, q_self - 1, q_opp, my_ask - fee),
        (p_arr * p_buy * w_op_ask / den_buy, q_self, q_opp - 1, 0.0),
        (p_arr * p_buy * out / den_buy, q_self, q_opp, 0.0),
        (p_arr * (1 - p_buy) * w_me_bid / den_sell, q_self + 1, q_opp, my_bid - fee),
        (p_arr * (1 - p_buy) * w_op_bid / den_sell, q_self, q_opp + 1, 0.0),
        (p_arr * (1 - p_buy) * out / den_sell, q_self, q_opp, 0.0),
        (1 - p_arr, q_self, q_opp, 0.0),
    ]
    total_mass = sum(e[0] for e in events)
    assert abs(total_mass - 1) < 1e-12, total_mass
    value = 0.0
    for p, q1, q2, cash in events:
        # A disabled quote can point outside the inventory grid.
        if p == 0:
            continue
        reward = cash + q1 * mean_move - lam * q1**2
        if h == 1:
            reward -= c * abs(q1)  # single liquidation adjustment, V_0 = 0
            value += p * reward
        else:
            value += p * (reward + gamma * v_next(q1, q2))
    return value


def arithmetic_rows(config_name):
    envelope = json.loads((ROOT / f"configs/{config_name}.json").read_text())
    oracle = solve(envelope, OPPONENT_ID)
    low, high = envelope["public_config"]["inventory_bounds"]

    def v1(i, j):  # independent V_1 = max over the nine ids at h = 1
        return max(independent_q(envelope, i, j, a, 1) for a in range(9))

    rows = []
    for q1, q2 in START_PAIRS:
        for h in (1, 2):
            for a in range(9):
                mine = independent_q(envelope, q1, q2, a, h, v_next=v1)
                theirs = oracle["Q"][h][(q1, q2)][a]
                diff = abs(mine - theirs)
                rows.append(
                    dict(
                        check="arithmetic",
                        config=config_name,
                        opponent_id=OPPONENT_ID,
                        q_self=q1,
                        q_opp=q2,
                        time_remaining=h,
                        action_id=a,
                        oracle_value=f"{theirs:.12f}",
                        comparison_value=f"{mine:.12f}",
                        abs_diff=f"{diff:.3e}",
                        tolerance=ARITH_TOL,
                        mc_episodes="",
                        mc_std_error="",
                        z_score="",
                        passed=diff <= ARITH_TOL,
                    )
                )
    assert (
        low <= min(min(p) for p in START_PAIRS) and max(map(max, START_PAIRS)) <= high
    )
    return rows


# ---------------------------------------------------------------- Part 2 ---------
class OraclePolicyAgent(AgentRuntime):
    """Plays the oracle's greedy table. Evaluation only; it never learns."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def policy_settings(self):
        return {"class": type(self).__name__, "source": "qd2.planning.solve"}

    def act(self, observation):
        ids = self._legal(observation)
        self.last_exploration = False
        key = (observation["q_self_inventory"], observation["q_opponent_inventory"])
        action = self.policy[observation["time_remaining"]][key]
        if action not in ids:
            raise ValueError("Oracle chose an illegal id")
        return action


def monte_carlo_rows(episodes):
    if episodes < 2:
        raise ValueError(
            "At least two episodes are required for a sample standard error"
        )
    envelope = json.loads((ROOT / "configs/base.json").read_text())
    oracle = solve(envelope, OPPONENT_ID)
    H = envelope["public_config"]["horizon"]
    rows = []
    for q1, q2 in START_PAIRS:
        config = deepcopy(envelope)
        config["initial_state"]["inventories"] = {"dealer_0": q1, "dealer_1": q2}
        agents = {
            "dealer_0": OraclePolicyAgent(oracle["policy"]),
            "dealer_1": FixedAgent(OPPONENT_ID),
        }
        returns = [
            summary["dealers"]["dealer_0"]["discounted_return"]
            for _, summary in run_episodes(
                MarketEnvironment(),
                agents,
                config,
                run_id=f"p2c2-mc-{q1}-{q2}",
                master_seed=MASTER_SEED,
                episodes=episodes,
                frozen=dict.fromkeys(DEALERS),
            )
        ]
        mean = statistics.fmean(returns)
        se = statistics.stdev(returns) / math.sqrt(len(returns))
        target = oracle["V"][H][(q1, q2)]
        if se == 0:
            raise ValueError(f"Zero standard error at {(q1, q2)}. Increase --episodes.")
        z = (mean - target) / se
        rows.append(
            dict(
                check="monte_carlo",
                config="base",
                opponent_id=OPPONENT_ID,
                q_self=q1,
                q_opp=q2,
                time_remaining=H,
                action_id="policy",
                oracle_value=f"{target:.6f}",
                comparison_value=f"{mean:.6f}",
                abs_diff=f"{abs(mean - target):.6f}",
                tolerance=f"{MC_Z_LIMIT} SE",
                mc_episodes=len(returns),
                mc_std_error=f"{se:.6f}",
                z_score=f"{z:+.3f}",
                passed=abs(z) <= MC_Z_LIMIT,
            )
        )
        print(
            f"MC start ({q1:+d},{q2:+d}): oracle {target:.4f}, mean {mean:.4f} "
            f"± {se:.4f} (z = {z:+.2f}, n = {len(returns)})"
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=EVIDENCE_EPISODES)
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV path relative to the repository root or absolute",
    )
    args = parser.parse_args(argv)
    if args.episodes < 2:
        parser.error("--episodes must be at least 2 to estimate the standard error")

    evidence = ROOT / EVIDENCE_PATH
    out = ROOT / args.output if args.output is not None else evidence
    if args.episodes != EVIDENCE_EPISODES:
        if args.output is None:
            out = ROOT / "results/local" / f"oracle_mc_checks_{args.episodes}.csv"
        if out.resolve() == evidence.resolve() or (
            out.exists() and evidence.exists() and out.samefile(evidence)
        ):
            parser.error(
                f"The validation CSV requires {EVIDENCE_EPISODES} episodes per start. Choose a different --output."
            )

    rows = arithmetic_rows("debug") + arithmetic_rows("base")
    worst = max(float(r["abs_diff"]) for r in rows)
    print(f"arithmetic: {len(rows)} action values, max abs diff {worst:.2e}")
    rows += monte_carlo_rows(args.episodes)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    failed = [r for r in rows if not r["passed"]]
    print(f"wrote {out} ({len(rows)} rows, {len(failed)} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

"""P3-A3: recheck every P3-A2 finding and the shared reward and boundary rules.

    python scripts/sign_off_integration.py

Expected values are the hand calculations in fixtures/integration_regressions.json, or
the known-model planner given the prior that the learner should start from. The command
writes one row per check and exits with 1 if any check fails.
"""

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path

import audit_integration as audit

from qd2.agents.base import DEALERS, state_key
from qd2.agents.baselines import FixedAgent
from qd2.env import MarketEnvironment, load_config
from qd2.oracle import Oracle
from qd2.runner import run_episodes
from qd2.seeds import fingerprint

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "fixtures/integration_regressions.json"
TOLERANCE = 1e-10
# A change to any of these files needs a new sign-off.
INTERFACE = (
    "src/qd2/agents/base.py",
    "src/qd2/agents/baselines.py",
    "src/qd2/agents/model_based.py",
    "src/qd2/agents/q_learning.py",
    "src/qd2/checkpoint.py",
    "src/qd2/env.py",
    "src/qd2/experiment_log.py",
    "src/qd2/models/fill.py",
    "src/qd2/runner.py",
    "src/qd2/seeds.py",
)
FIELDS = (
    "check",
    "learner",
    "rule",
    "expected",
    "expected_from",
    "observed_at_234cbe9",
    "observed_now",
    "compared",
    "status",
    "owner",
    "resolved_in",
    "learner_source_sha256",
    "interface_sha256",
    "config_sha256",
)
ROLES = ("x", "y")


def interface_version():
    """One identity for the files that decide what learners see and receive."""
    return fingerprint(
        {name: (ROOT / name).read_text(encoding="utf-8") for name in INTERFACE}
    )


class RecordingEnvironment(MarketEnvironment):
    """The real environment, keeping its private ledger for this check only."""

    def __init__(self):
        super().__init__()
        self.ledgers = []

    def step(self, joint_action):
        result = super().step(joint_action)
        self.ledgers.append(self.audit_last_step()["ledger"])
        return result


# ---------------------------------------------------------- hand trajectory


def trajectory_config(base, case, seat):
    """The saved trajectory with role x in the given seat."""
    dealer = dict(zip(ROLES, (DEALERS[seat], DEALERS[1 - seat])))
    config = copy.deepcopy(base)
    start = case["initial_state"]
    config["config_id"] = f"p3-a3-trajectory-seat{seat}"
    config["execution_mode"] = "deterministic_fixture_replay"
    config["public_config"]["horizon"] = len(case["steps"])
    config["initial_state"] = {
        "reference_price": start["reference_price"],
        "cash": {dealer[r]: start["cash"][r] for r in ROLES},
        "inventories": {dealer[r]: start["inventories"][r] for r in ROLES},
    }
    config["debug_replay"] = [
        {
            "joint_action": {dealer[r]: step["actions"][r] for r in ROLES},
            "opportunity_occurred": True,
            "order_side": step["order_side"],
            "outcome": dealer[step["winner"]],
            "price_increment": step["price_increment"],
        }
        for step in case["steps"]
    ]
    return config, dealer


def play_trajectory(cls, arguments, base, case, seat, episodes):
    """Both roles learn from the forced steps. Returns agents, rows and ledgers."""
    config, dealer = trajectory_config(base, case, seat)

    class Scripted(cls):
        def __init__(self, ids, **options):
            super().__init__(**options)
            self.ids = ids

        def act(self, observation):
            super().act(observation)
            return self.ids[len(self.ids) - observation["time_remaining"]]

    # P3-A2 finds the learner's reward table through its module.
    Scripted.__module__ = cls.__module__
    agents = {
        dealer[r]: Scripted([s["actions"][r] for s in case["steps"]], **arguments)
        for r in ROLES
    }
    env, rows, summaries = RecordingEnvironment(), [], []
    for played, summary in run_episodes(
        env,
        {d: agents[d] for d in DEALERS},
        config,
        run_id="p3-a3-trajectory",
        master_seed=1,
        episodes=episodes,
        fixture=True,
    ):
        rows += played
        summaries.append(summary)
    return {r: agents[dealer[r]] for r in ROLES}, rows, summaries, env.ledgers, dealer


def worst(pairs):
    return max(abs(a - b) for a, b in pairs)


def check_ledger(cls, arguments, base, fixture):
    """Cash, inventory, wealth and reward by hand against the ledger and the log."""
    case, pairs = fixture["trajectory"], []
    for seat in (0, 1):
        _, rows, summaries, ledgers, dealer = play_trajectory(
            cls, arguments, base, case, seat, 1
        )
        for step, row, ledger in zip(case["steps"], rows, ledgers, strict=True):
            for role in ROLES:
                want = step["expected"][role]
                have, log = ledger[dealer[role]], row["dealers"][dealer[role]]
                pairs += [
                    (have["cash_after_execution"], want["cash"]),
                    (have["inventory_after_execution"], want["inventory"]),
                    (have["wealth_pre_liquidation"], want["wealth"]),
                    (have["inventory_penalty"], want["penalty"]),
                    (have["liquidation_adjustment"], want["liquidation"]),
                    (have["reward"], want["reward"]),
                    (log["q_after_execution"], want["inventory"]),
                    (log["penalty"], want["penalty"]),
                    (log["liquidation"], want["liquidation"]),
                    (log["reward"], want["reward"]),
                ]
        for role in ROLES:
            pairs += [
                (
                    ledgers[-1][dealer[role]]["cash_after_step"],
                    case["final_cash"][role],
                ),
                (ledgers[-1][dealer[role]]["inventory_after_step"], 0),
                (
                    summaries[0]["dealers"][dealer[role]]["discounted_return"],
                    case["discounted_return"][role],
                ),
            ]
    return len(pairs), worst(pairs)


def check_q_values(cls, arguments, base, fixture):
    """Every Q entry after two episodes, in both seats."""
    case, pairs = fixture["q_learning"], []
    arguments = {**arguments, "alpha": case["alpha"]}
    for seat in (0, 1):
        agents, *_ = play_trajectory(
            cls, arguments, base, fixture["trajectory"], seat, case["episodes"]
        )
        for role in ROLES:
            want = {}
            for state, action, value in case["expected"][role]:
                want.setdefault(tuple(state), [0.0] * 9)[action] = value
            have = agents[role].q
            if have.keys() != want.keys():
                return len(pairs) + 1, math.inf
            pairs += [p for s in want for p in zip(have[s], want[s], strict=True)]
    return len(pairs), worst(pairs)


def check_model_data(cls, arguments, base, fixture):
    """Fill cells, rates, planned rewards and the logged record, in both seats."""
    case, pairs = fixture["model"], []
    want = case["expected"]
    for seat in (0, 1):
        agents, rows, _, _, dealer = play_trajectory(
            cls, arguments, base, fixture["trajectory"], seat, case["episodes"]
        )
        for role, agent in agents.items():
            fills = agent.fills
            pairs += [
                (fills.n_periods, want["periods"]),
                (fills.n_arrivals, want["arrivals"]),
                (fills.n_buys, want["buys"]),
                (fills.n_forced, want["forced"]),
                (fills.p_arrival, want["p_arrival"]),
                (fills.p_buy, want["p_buy"]),
            ]
            cells = {(tuple(o), w): n for o, w, n in want["cells"][role]}
            pairs += [
                (fills.cells.get(k, 0), cells.get(k, 0))
                for k in cells.keys() | fills.cells.keys()
            ]
            _, planned = audit.check_planned_rewards(
                agent, rows, dealer[role], agent.public_config
            )
            pairs.append((planned, 0))
            record = rows[-1]["dealers"][dealer[role]]["q_update"]
            if record is None:
                return len(pairs) + 1, math.inf
            pairs += [
                (record["p_arr_hat"], want["p_arrival"]),
                (record["rho_hat"], want["p_buy"]),
                (record["n_fit_obs"], want["arrivals"] - want["forced"]),
            ]
    return len(pairs), worst(pairs)


# ----------------------------------------------------------- shared contract


def prior_oracle(base, fixture):
    """The checked known-model planner, given the learner's prior as the market."""
    prior = fixture["first_plan"]
    config = copy.deepcopy(base)
    config["simulator_private"].update(
        {k: v for k, v in prior.items() if k != "arithmetic"}
    )
    return Oracle.from_config(config, "uniform")


def check_first_plan(cls, arguments, base, fixture, oracle=None):
    """All action values before any data: discount, horizon, masks and liquidation."""
    oracle = oracle or prior_oracle(base, fixture)
    run = {"run_id": "p3-a3-first-plan", "master_seed": 1}
    agent = audit.fresh(cls, arguments, base["public_config"], run, mode="training")
    pairs = []
    for h in range(1, base["public_config"]["horizon"] + 1):
        for own in range(-2, 3):
            for rival in range(-2, 3):
                observation = {
                    "q_self_inventory": own,
                    "q_opponent_inventory": rival,
                    "time_remaining": h,
                }
                pairs += zip(
                    agent.q_values(observation),
                    oracle.q_values(own, rival, h),
                    strict=True,
                )
    return len(pairs), worst(pairs)


def check_illegal_actions(cls, arguments, base, fixture):
    """An invalid ID from either dealer stops the step before anything changes."""
    wrong = compared = 0
    for seat in (0, 1):
        for bad_seat in (0, 1):
            for bad in fixture["illegal_actions"]:
                learner = cls(**arguments)
                rival = FixedAgent(4)
                agents = {DEALERS[seat]: learner, DEALERS[1 - seat]: rival}
                agents[DEALERS[bad_seat]].act = lambda observation, bad=bad: bad
                env = MarketEnvironment()
                try:
                    next(
                        run_episodes(
                            env,
                            {d: agents[d] for d in DEALERS},
                            base,
                            run_id="p3-a3-illegal",
                            master_seed=1,
                        )
                    )
                    rejected = False
                except ValueError:
                    rejected = True
                saved = env.snapshot()
                compared += 1
                wrong += not (
                    rejected
                    and learner.decisions == 0
                    and set(saved["draw_counts"].values()) == {0}
                    and saved["state"]["time_remaining"]
                    == base["public_config"]["horizon"]
                )
    return compared, wrong


class SwitchingRival(FixedAgent):
    """Quotes ID 0, then ID 8 from one step onward."""

    def __init__(self, switch_step, horizon):
        super().__init__(0)
        self.switch_at = horizon - switch_step

    def act(self, observation):
        super().act(observation)
        return 8 if observation["time_remaining"] <= self.switch_at else 0


def check_simultaneous(cls, arguments, base, fixture):
    """Both dealers act before either learns, and a rival's current ID stays hidden."""
    horizon, compared, wrong = base["public_config"]["horizon"], 0, 0

    def actions(seat, rival):
        calls, learner = [], cls(**arguments)
        agents = {DEALERS[seat]: learner, DEALERS[1 - seat]: rival}
        for agent in agents.values():
            for name in ("act", "update"):

                def logged(*args, call=getattr(agent, name), name=name):
                    calls.append(name)
                    return call(*args)

                setattr(agent, name, logged)
        rows, _ = next(
            run_episodes(
                MarketEnvironment(),
                {d: agents[d] for d in DEALERS},
                base,
                run_id="p3-a3-simultaneous",
                master_seed=3,
            )
        )
        ordered = calls == ["act", "act", "update", "update"] * horizon
        return [r["feedback"]["joint_action"] for r in rows], ordered

    for seat in (0, 1):
        me, other = DEALERS[seat], DEALERS[1 - seat]
        steady, ordered = actions(seat, FixedAgent(0))
        compared, wrong = compared + 1, wrong + (not ordered)
        for step in fixture["rival_changes_at_steps"]:
            changed, ordered = actions(seat, SwitchingRival(step, horizon))
            compared += step + 2
            wrong += not ordered
            wrong += changed[step][other] == steady[step][other]
            wrong += sum(
                a[me] != b[me]
                for a, b in zip(steady[: step + 1], changed[: step + 1], strict=True)
            )
    return compared, wrong


# ------------------------------------------------------------------ findings


def resumed_action(cls, arguments, base, fixture, case, oracle=None):
    """F1's resumed step against the plan the learner should still be using."""
    oracle = oracle or prior_oracle(base, fixture)
    run = case["run"]
    row = audit.play_with_stop(cls, arguments, base, run, run["stop_after"])[2]
    me = DEALERS[0]
    state = state_key(audit.expected_observation(row["feedback"], me))
    action = row["dealers"][me]["action_id"]
    best = oracle.optimal_actions(*state)
    return action, best, action in best


def sign_off(findings, fixture, base, learners=None):
    """Return the rows of the sign-off table."""
    learners = learners or {n: audit.load_learner(findings, n) for n in ("q", "model")}
    versions = {
        "interface_sha256": interface_version(),
        "config_sha256": fingerprint(base),
    }
    rows, oracle = [], prior_oracle(base, fixture)

    def add(check, learner, rule, expected, source, now, compared, passed, **extra):
        rows.append(
            {
                **dict.fromkeys(FIELDS, ""),
                "check": check,
                "learner": learner,
                "rule": rule,
                "expected": expected,
                "expected_from": source,
                "observed_now": now,
                "compared": compared,
                "status": "pass" if passed else "fail",
                "learner_source_sha256": learners[learner][2],
                **versions,
                **extra,
            }
        )

    expected = {
        "resume": "no logged row differs",
        "public_config": "every changed setting is refused",
        "failed_restore": "refused with 0 decisions before and after",
        "first_plan": "0 periods observed before the first plan",
        "update_log": "every training row has a record",
    }
    for case in findings["cases"]:
        name = case["learner"]
        cls, arguments, _ = learners[name]
        compared, differences, text = audit.CHECKS[case["check"]](
            cls, arguments, base, case
        )
        passed = compared > 0 and differences == 0
        if case["check"] == "resume":
            action, best, right = resumed_action(
                cls, arguments, base, fixture, case, oracle
            )
            text += f"; step 2 action {action}, best under the active plan {best}"
            passed = passed and right
        add(
            case["id"],
            name,
            case["title"],
            expected[case["check"]],
            "P3-A2 saved case",
            text,
            compared,
            passed,
            observed_at_234cbe9=case["observed_at_234cbe9"],
            owner=case["owner"],
            resolved_in=case["resolved_in"],
        )

    hand = "hand calculation"
    shared = [
        (
            "trajectory_ledger",
            "Reward after the price move, penalty on post-trade inventory, one liquidation",
            hand,
            check_ledger,
        ),
        (
            "illegal_actions",
            "An invalid ID stops the step with no draw, move or update",
            "A2 contract",
            check_illegal_actions,
        ),
        (
            "simultaneous_decisions",
            "The rival's current ID cannot affect the learner's current ID",
            "A2 contract",
            check_simultaneous,
        ),
    ]
    own = {
        "q": [
            (
                "learned_values",
                "Own reward, gamma 0.95, no value after the last step; same in both seats",
                hand,
                check_q_values,
            )
        ],
        "model": [
            (
                "learned_data",
                "Fill cells, rates, planned rewards and log record; same in both seats",
                hand,
                check_model_data,
            ),
            (
                "first_plan_values",
                "Discount, horizon, masks and terminal treatment of all action values",
                "known-model planner with the P1-C3 prior",
                lambda *args: check_first_plan(*args, oracle=oracle),
            ),
        ],
    }
    for name, (cls, arguments, _) in learners.items():
        for check, rule, source, function in shared + own[name]:
            compared, difference = function(cls, arguments, base, fixture)
            passed = difference <= TOLERANCE
            exact = function in (check_illegal_actions, check_simultaneous)
            now = (
                f"{difference} violations"
                if exact
                else "within 1e-10"
                if passed
                else f"max difference {difference:.3g}"
            )
            add(
                check,
                name,
                rule,
                "0 violations" if exact else "within 1e-10",
                source,
                now,
                compared,
                passed,
            )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/local/p3_a3/integration_signoff.csv",
    )
    args = parser.parse_args(argv)
    findings = json.loads(audit.CASES.read_text(encoding="utf-8"))
    fixture = json.loads(CASES.read_text(encoding="utf-8"))
    rows = sign_off(findings, fixture, load_config(ROOT / fixture["base_config"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['status'].upper()} {row['check']} ({row['learner']}, "
            f"{row['compared']} compared): {row['observed_now']}"
        )
    failed = sum(row["status"] == "fail" for row in rows)
    print(f"{len(rows)} checks, {failed} failed")
    print(f"interface {rows[0]['interface_sha256']}")
    print(args.output)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())

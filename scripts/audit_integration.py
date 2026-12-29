"""P3-A2: check that both learners, the environment and the planner agree.

    python scripts/audit_integration.py                 # full table, local output
    python scripts/audit_integration.py --case F1       # reproduce one finding
    python scripts/audit_integration.py --frequency F1  # how often it happens

The full audit runs each learner through every P3-A1 scenario and recomputes rewards,
flags, counts and updates from the logged market events. A completed run is not taken as
evidence that a reward or learned value is right.

With --case, exit code 1 means the finding still reproduces, 0 means it no longer does,
and 2 means the learner is not on this branch. --frequency repeats F1 or F4 over the seeds
saved with the case and uses the same exit codes.
"""

import argparse
import copy
import csv
import json
import math
import os
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_agent_integration as p3a1

from qd2.agents.base import DEALERS, state_key
from qd2.agents.baselines import FixedAgent
from qd2.checkpoint import open_journal
from qd2.env import MarketEnvironment, enumerate_transitions, load_config
from qd2.planning import KnownModel
from qd2.runner import run_episodes
from qd2.seeds import fingerprint, seed_bundle

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "fixtures/integration_cases.json"
TOLERANCE = 1e-10
FIELDS = (
    "learner",
    "check",
    "category",
    "scenario",
    "opponent",
    "learner_id",
    "compared",
    "max_abs_difference",
    "status",
    "finding",
    "owner",
    "learner_source_sha256",
)
# Where a failure of each check points first.
CATEGORY = {
    "packet": "environment",
    "reward": "environment",
    "q_update": "q_update",
    "observation_counts": "model_fit",
    "opponent_counts": "model_fit",
    "planned_reward": "planning",
    "update_log": "logging",
    "frozen": "planning",
}


class Unavailable(RuntimeError):
    """The learner's module is not on this branch."""


def load_learner(fixture, name):
    """Return (class, constructor arguments, source hash)."""
    spec = fixture["learners"][name]
    module = spec["agent"].partition(":")[0]
    try:
        cls = p3a1.load_agent(spec["agent"])
    except ModuleNotFoundError as error:
        if error.name != module:
            raise
        raise Unavailable(f"{module} is not on this branch") from error
    source = Path(sys.modules[module].__file__).read_text(encoding="utf-8")
    return cls, spec["arguments"], fingerprint(source)


# ------------------------------------------------- independent reconstruction


def recomputed_reward(feedback, dealer, next_price, public):
    """Reward from the submitted ID and the market event, without B's log fields."""
    state = feedback["shared_state"]
    q = state["inventories"][dealer]
    bid, ask = divmod(feedback["joint_action"][dealer], 3)
    reward = 0.0
    if feedback["outcome"] == dealer:
        sold = feedback["order_side"] == "buy"
        reward += public["offsets"][ask if sold else bid] - public["fee"]
        q += -1 if sold else 1
    reward += q * (next_price - state["reference_price"])
    reward -= public["inventory_penalty"] * q**2
    if state["time_remaining"] == 1:
        reward -= public["liquidation_cost"] * abs(q)
    return reward


def expected_observation(feedback, dealer):
    """The pre-action observation implied by the feedback's pre-trade state."""
    state = feedback["shared_state"]
    own, rival = (
        state["inventories"][d] for d in (dealer, DEALERS[1 - DEALERS.index(dealer)])
    )
    return {
        "dealer_id": dealer,
        "q_self_inventory": own,
        "q_opponent_inventory": rival,
        "time_remaining": state["time_remaining"],
        "reference_price": state["reference_price"],
        "side_mask": {"bid": own < 2, "ask": own > -2},
        "legal_action_ids": list(range(9)),
    }


def check_packets(payloads, rows, dealer):
    """Compare what the agent received in update() with the logged transition."""
    wrong = 0
    for (observation, action, result), row in zip(payloads, rows, strict=True):
        feedback = row["feedback"]
        last = feedback["shared_state"]["time_remaining"] == 1
        wrong += not (
            observation == expected_observation(feedback, dealer)
            and action == feedback["joint_action"][dealer]
            and result["feedback"] == feedback
            and result["terminal"] is last
            and result["truncated"] is False
            and result["termination_reason"] == ("horizon" if last else None)
        )
    return len(rows), wrong


def check_rewards(payloads, rows, public):
    """Environment reward, agent payload and log against a separate calculation."""
    worst = 0.0
    for (_, _, result), row in zip(payloads, rows, strict=True):
        for dealer in DEALERS:
            expected = recomputed_reward(
                row["feedback"], dealer, row["next_reference_price"], public
            )
            for reward in (
                result["rewards"][dealer],
                row["dealers"][dealer]["reward"],
            ):
                worst = max(worst, abs(reward - expected))
    return 2 * len(rows), worst


def check_q_update(agent, rows, dealer, public):
    """Rebuild the whole Q table and visit counts from market events."""
    table, visits = {}, Counter()
    alpha, gamma = agent.alpha, public["gamma"]
    for i, row in enumerate(rows):
        feedback = row["feedback"]
        key = state_key(expected_observation(feedback, dealer))
        action = feedback["joint_action"][dealer]
        target = recomputed_reward(
            feedback, dealer, row["next_reference_price"], public
        )
        if key[2] > 1:
            following = expected_observation(rows[i + 1]["feedback"], dealer)
            target += gamma * max(table.get(state_key(following), [0.0] * 9))
        values = table.setdefault(key, [0.0] * 9)
        values[action] += alpha * (target - values[action])
        visits[key, action] += 1
    saved = {(k, a): n for k, v in agent.visits.items() for a, n in enumerate(v) if n}
    if table.keys() != agent.q.keys() or saved != visits:
        return len(rows), math.inf
    return len(rows), max(
        abs(x - y) for key in table for x, y in zip(table[key], agent.q[key])
    )


def check_observation_counts(agent, rows, dealer):
    """Rebuild arrivals, buys, forced outcomes and fill cells, including nonfills."""
    arrivals = buys = forced = 0
    cells = Counter()
    rival = DEALERS[1 - DEALERS.index(dealer)]
    for row in rows:
        feedback = row["feedback"]
        if not feedback["opportunity_occurred"]:
            continue
        arrivals += 1
        buy = feedback["order_side"] == "buy"
        buys += buy
        active, winner = [], None
        for d in (dealer, rival):
            q = feedback["shared_state"]["inventories"][d]
            if q == (-2 if buy else 2):
                continue
            if feedback["outcome"] == d:
                winner = len(active)
            bid, ask = divmod(feedback["joint_action"][d], 3)
            active.append(agent.public_config["offsets"][ask if buy else bid])
        if active:
            cells[tuple(active), winner] += 1
        else:
            forced += 1
    fills = agent.fills
    pairs = [
        (fills.n_periods, len(rows)),
        (fills.n_arrivals, arrivals),
        (fills.n_buys, buys),
        (fills.n_forced, forced),
    ]
    pairs += [(fills.cells.get(k, 0), cells[k]) for k in cells.keys() | fills.cells]
    return len(rows), max(abs(a - b) for a, b in pairs)


def check_opponent_counts(agent, rows, dealer):
    """Rebuild the rival counts at pre-trade states with one decay per episode."""
    counts = Counter()
    rival = DEALERS[1 - DEALERS.index(dealer)]
    for row in rows:
        feedback = row["feedback"]
        q1, q2, h = state_key(expected_observation(feedback, dealer))
        bid, ask = divmod(feedback["joint_action"][rival], 3)
        # The disabled side's index has no effect on the market.
        effective = 3 * (0 if q2 == 2 else bid) + (0 if q2 == -2 else ask)
        counts[h, q1 + 2, q2 + 2, effective] += 1
        if row["terminal"]:
            for key in counts:
                counts[key] *= agent.zeta
    table = agent.opponent.N
    worst = max(abs(float(table[key]) - n) for key, n in counts.items())
    return len(rows), max(worst, abs(float(table.sum()) - math.fsum(counts.values())))


def check_planned_rewards(agent, rows, dealer, public):
    """Reward the model plans with, plus the realized price move, for each event."""
    module = sys.modules[type(agent).__module__]
    table = module.reward_table(public)
    worst = 0.0
    for row in rows:
        feedback = row["feedback"]
        q, _, h = state_key(expected_observation(feedback, dealer))
        side = {"buy": "sells", "sell": "buys"}.get(feedback["order_side"])
        winner = feedback["outcome"]
        own = winner == dealer
        event = "no_fill"
        if winner in DEALERS:
            event = f"{'own' if own else 'rival'}_{side}"
        after = q + ((1 if side == "buys" else -1) if own else 0)
        move = row["next_reference_price"] - feedback["shared_state"]["reference_price"]
        planned = table[
            int(h == 1),
            q + 2,
            feedback["joint_action"][dealer],
            module.OUTCOMES.index(event),
        ]
        reward = recomputed_reward(
            feedback, dealer, row["next_reference_price"], public
        )
        worst = max(worst, abs(float(planned) + after * move - reward))
    return len(rows), worst


def saved_policy(agent):
    """B and C use different names for the state that frozen evaluation loads."""
    return agent.policy() if hasattr(agent, "policy") else agent.model_state()


# ------------------------------------------------------------------ full audit


def record(learner, check, compared, difference, **extra):
    status = "pass" if difference <= TOLERANCE else "fail"
    return {
        **dict.fromkeys(FIELDS, ""),
        "learner": learner,
        "check": check,
        "category": CATEGORY.get(check, ""),
        "compared": compared,
        "max_abs_difference": f"{difference:.3g}",
        "status": status,
        **extra,
    }


def audit_case(scenarios, base, name, learner, scenario, opponent, seat):
    """Two training episodes and one frozen episode for one learner and scenario."""
    cls, arguments, source = learner
    dealer = DEALERS[seat]
    agents, payloads = [], []

    def factory():
        agent = cls(**arguments)
        original = agent.update

        def update(observation, action, result):
            payloads.append(copy.deepcopy((observation, action, result)))
            original(observation, action, result)

        agent.update = update
        agents.append(agent)
        return agent

    # run_case also applies P3-A1's field allowlist, masks and object search.
    rows, _, seen = p3a1.run_case(
        scenarios, base, factory, scenario, opponent, seat, episodes=2
    )
    agent = agents[0]
    public = p3a1.scenario_config(base, scenario, seat)["public_config"]
    checks = {
        "packet": check_packets(payloads, rows, dealer),
        "reward": check_rewards(payloads, rows, public),
    }
    if name == "q":
        checks["q_update"] = check_q_update(agent, rows, dealer, public)
    else:
        checks["observation_counts"] = check_observation_counts(agent, rows, dealer)
        checks["opponent_counts"] = check_opponent_counts(agent, rows, dealer)
        checks["planned_reward"] = check_planned_rewards(agent, rows, dealer, public)
    missing = sum(row["dealers"][dealer]["q_update"] is None for row in rows)
    checks["update_log"] = len(rows), missing

    policy = saved_policy(agent)
    frozen = cls(**arguments)
    rival = p3a1.make_opponent(scenarios["opponents"][opponent])
    other = DEALERS[1 - seat]
    for played, _ in run_episodes(
        MarketEnvironment(),
        {dealer: frozen, other: rival},
        p3a1.scenario_config(base, scenario, seat),
        run_id=scenario["run_id"],
        master_seed=scenario["master_seed"],
        frozen={dealer: policy, other: None},
    ):
        explored = sum(r["dealers"][dealer]["exploration_flag"] for r in played)
        changed = fingerprint(saved_policy(frozen)) != fingerprint(policy)
        checks["frozen"] = len(played), explored + changed
    where = {
        "scenario": scenario["id"],
        "opponent": opponent,
        "learner_id": dealer,
        "learner_source_sha256": source,
    }
    records = [record(name, k, *v, **where) for k, v in checks.items()]
    for row in records:
        if row["check"] == "frozen" and name == "q":
            row["category"] = "q_update"
        if row["check"] == "update_log" and row["status"] == "fail":
            row.update(finding="F5", owner="B and C")
    return records, seen


def aggregate(branches):
    """(event side, winner, price move) -> probability, next inventories, rewards."""
    return {
        (b["side"], b["winner"], b["move"]): (b["p"], *b["after"], *b["rewards"])
        for b in branches
    }


def audit_known_planner(base, horizons=(1, 2)):
    """Known-model branches against the environment for all states and joint actions."""
    model = KnownModel(base)
    worst, compared = 0.0, 0
    for h in horizons:
        for q0, q1 in ((i, j) for i in range(-2, 3) for j in range(-2, 3)):
            q = dict(zip(DEALERS, (q0, q1)))
            state = {
                "reference_price": 100,
                "cash": dict.fromkeys(DEALERS, 0),
                "inventories": q,
                "time_remaining": h,
            }
            for a0, a1 in ((a, b) for a in range(9) for b in range(9)):
                joint = dict(zip(DEALERS, (a0, a1)))
                truth = aggregate(
                    {
                        "side": r["event"]["order_side"],
                        "winner": r["event"]["outcome"],
                        "move": r["event"]["price_increment"],
                        "p": r["probability"],
                        "after": [r["inventory_after_execution"][d] for d in DEALERS],
                        "rewards": [r["rewards"][d] for d in DEALERS],
                    }
                    for r in enumerate_transitions(base, state, joint)
                    if r["probability"] > 0
                )
                planned = aggregate(
                    {
                        "side": r["order_side"],
                        "winner": r["outcome"],
                        "move": r["price_increment"],
                        "p": r["probability"],
                        "after": [r["inventory_after_execution"][d] for d in DEALERS],
                        "rewards": [r["rewards"][d] for d in DEALERS],
                    }
                    for r in model.branches(q, h, joint)
                )
                compared += len(truth)
                if truth.keys() != planned.keys():
                    return compared, math.inf
                for key, values in truth.items():
                    worst = max(
                        worst, *(abs(x - y) for x, y in zip(values, planned[key]))
                    )
    return compared, worst


# ------------------------------------------------------------- finding cases


def play(cls, arguments, base, run, journal=None):
    agent = cls(**arguments)
    rows = []
    for episode, _ in run_episodes(
        MarketEnvironment(),
        {DEALERS[0]: agent, DEALERS[1]: FixedAgent(run["opponent_action_id"])},
        base,
        run_id=run["run_id"],
        master_seed=run["master_seed"],
        episodes=run["episodes"],
        journal=journal,
    ):
        rows += episode
    return json.loads(json.dumps(rows)), agent


def fresh(cls, arguments, public, run, **options):
    agent = cls(**arguments)
    agent.reset(
        dealer_id=DEALERS[0],
        public_config=copy.deepcopy(public),
        seed_bundle=seed_bundle(
            run["master_seed"], run["run_id"], "training", DEALERS[0]
        ),
        **options,
    )
    return agent


def play_with_stop(cls, arguments, base, run, stop):
    """Every logged row when the run stops after `stop` steps and then resumes."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "run.db"
        with open_journal(path, source="p3-a2", stop_after=stop) as db:
            play(cls, arguments, base, run, db)
        with open_journal(path, source="p3-a2", resume=True) as db:
            play(cls, arguments, base, run, db)
            return [row for row, _ in db.history()]


def case_resume(cls, arguments, base, case):
    """Stop after a saved step, resume from B's journal and compare every row."""
    run = case["run"]
    full, _ = play(cls, arguments, base, run)
    resumed = play_with_stop(cls, arguments, base, run, run["stop_after"])
    differ = [i for i, (a, b) in enumerate(zip(full, resumed, strict=True)) if a != b]
    if not differ:
        return len(full), 0, "every logged row matches after resuming"
    first = differ[0]
    a, b = (rows[first]["dealers"][DEALERS[0]] for rows in (full, resumed))
    return (
        len(full),
        len(differ),
        f"step {first}, state {a['state']}: action {a['action_id']} without a stop, "
        f"{b['action_id']} after resuming; {len(differ)} of {len(full)} rows differ",
    )


def case_public_config(cls, arguments, base, case):
    """Load a trained policy for frozen evaluation after changing one public value."""
    _, agent = play(cls, arguments, base, case["run"])
    policy, accepted = saved_policy(agent), []
    for field, value in case["changes"].items():
        public = {**base["public_config"], field: value}
        try:
            fresh(
                cls,
                arguments,
                public,
                case["run"],
                mode="frozen_evaluation",
                checkpoint=copy.deepcopy(policy),
            )
            accepted.append(field)
        except ValueError:
            pass
    total = len(case["changes"])
    return total, len(accepted), f"accepted changes: {', '.join(accepted) or 'none'}"


def case_failed_restore(cls, arguments, base, case):
    """Restore a checkpoint without one random stream. It must change nothing."""
    _, trained = play(cls, arguments, base, case["run"])
    broken = trained.snapshot()
    broken["rng"] = {
        k: v for k, v in broken["rng"].items() if k != case["remove_rng_stream"]
    }
    agent = fresh(cls, arguments, base["public_config"], case["run"], mode="training")
    before, count = fingerprint(agent.snapshot()), agent.decisions
    try:
        agent.restore(broken)
        outcome = "accepted"
    except ValueError:
        outcome = "rejected"
    changed = fingerprint(agent.snapshot()) != before
    return (
        1,
        int(changed or outcome == "accepted"),
        f"checkpoint {outcome}; decisions {count} before, {agent.decisions} after",
    )


def case_first_plan(cls, arguments, base, case):
    """Count the periods already observed when the first plan is built."""
    if not hasattr(cls, "_plan"):
        return 0, 0, "not applicable: this learner does not plan"
    seen = []

    class Observed(cls):
        def _plan(self):
            first = self.Q is None
            plan = super()._plan()
            if first and self.Q is not None:
                seen.append(self.decisions)
            return plan

    play(Observed, arguments, base, case["run"])
    return 1, seen[0], f"periods observed before the first plan: {seen[0]}"


def case_update_log(cls, arguments, base, case):
    rows, _ = play(cls, arguments, base, case["run"])
    empty = sum(r["dealers"][DEALERS[0]]["q_update"] is None for r in rows)
    return len(rows), empty, f"{empty} of {len(rows)} rows have no update record"


CHECKS = {
    "resume": case_resume,
    "public_config": case_public_config,
    "failed_restore": case_failed_restore,
    "first_plan": case_first_plan,
    "update_log": case_update_log,
}


def run_finding(fixture, base, case, name):
    """Return (compared, differences, plain description) for one learner."""
    cls, arguments, _ = load_learner(fixture, name)
    return CHECKS[case["check"]](cls, arguments, base, case)


def frequency_job(job):
    """Repeat one case for one seed. Returns {label: affected}."""
    name, case, group, seed = job
    fixture = json.loads(CASES.read_text(encoding="utf-8"))
    base = load_config(ROOT / fixture["base_config"])
    cls, arguments, _ = load_learner(fixture, name)
    run = {**case["run"], "master_seed": seed, "episodes": group["episodes"]}
    if case["check"] == "resume":
        full, _ = play(cls, arguments, base, run)
        return {
            f"stop after step {stop}": full
            != play_with_stop(cls, arguments, base, run, stop)
            for stop in group["stops"]
        }
    _, differences, _ = CHECKS[case["check"]](
        cls, arguments, base, {**case, "run": run}
    )
    return {"all seeds": differences > 0}


def frequency(case, name, workers=None):
    """[(seed count, label, affected runs)] over the seeds saved with the case."""
    results = []
    workers = workers or min(4, os.cpu_count() or 1)
    with ProcessPoolExecutor(workers) as pool:
        for group in case["frequency"]:
            jobs = [(name, case, group, seed) for seed in range(group["seeds"])]
            found = list(pool.map(frequency_job, jobs, chunksize=5))
            results += [
                (len(found), label, sum(f[label] for f in found)) for label in found[0]
            ]
    return results


# -------------------------------------------------------------------- command


def full_audit(fixture, scenarios, base):
    records, packets = [], {}
    compared, worst = audit_known_planner(base)
    records.append(
        record("known_planner", "transitions", compared, worst, category="planning")
    )
    for name in fixture["learners"]:
        try:
            learner = load_learner(fixture, name)
        except Unavailable as error:
            print(f"SKIP {name}: {error}")
            records.append(
                {
                    **dict.fromkeys(FIELDS, ""),
                    "learner": name,
                    "check": "all",
                    "status": "not_available",
                }
            )
            continue
        for scenario in scenarios["scenarios"]:
            for opponent in scenarios["opponents"]:
                for seat in (0, 1):
                    rows, seen = audit_case(
                        scenarios,
                        base,
                        name,
                        learner,
                        scenario,
                        opponent,
                        seat,
                    )
                    records += rows
                    for call, paths in seen.items():
                        packets.setdefault(name, {}).setdefault(call, set()).update(
                            paths
                        )
        for case in fixture["cases"]:
            count, differences, _ = run_finding(fixture, base, case, name)
            row = record(
                name,
                f"case_{case['check']}",
                count,
                differences,
                category=case["category"],
                learner_source_sha256=learner[2],
            )
            if not count:
                row.update(status="not_applicable", max_abs_difference="")
            elif differences:
                row.update(finding=case["id"], owner=case["owner"])
            records.append(row)
    if len(packets) == 2:
        first, second = packets.values()
        records.append(
            record(
                "q and model",
                "same_information",
                sum(map(len, first.values())),
                int(first != second),
                category="environment",
            )
        )
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    fixture = json.loads(CASES.read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in fixture["cases"]}
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--case", choices=list(cases), help="Reproduce one finding")
    only.add_argument(
        "--frequency",
        choices=[c for c in cases if "frequency" in cases[c]],
        help="Repeat one finding over its saved seeds",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/local/p3_a2/integration_results.csv",
    )
    args = parser.parse_args(argv)
    base = load_config(ROOT / fixture["base_config"])

    if args.case:
        case = cases[args.case]
        print(f"{case['id']}: {case['title']} (owner {case['owner']})")
        try:
            result = {n: run_finding(fixture, base, case, n) for n in ("q", "model")}
        except Unavailable as error:
            print(f"Cannot run: {error}")
            return 2
        for name, (_, _, text) in result.items():
            print(f"  {name}: {text}")
        found = result[case["learner"]][1] > 0
        print("REPRODUCED" if found else "NOT REPRODUCED")
        return int(found)

    if args.frequency:
        case = cases[args.frequency]
        print(f"{case['id']}: {case['title']}")
        try:
            load_learner(fixture, case["learner"])
        except Unavailable as error:
            print(f"Cannot run: {error}")
            return 2
        # Only a planning learner has a first plan to check.
        names = ("q", "model") if case["check"] == "resume" else ("model",)
        total = {}
        for name in names:
            rows = frequency(case, name)
            for seeds, label, affected in rows:
                print(f"  {name}: {label}: {affected} of {seeds} runs affected")
            total[name] = sum(row[2] for row in rows)
        return int(total[case["learner"]] > 0)

    records = full_audit(fixture, p3a1.load_fixture(), base)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    totals = Counter((r["learner"], r["check"], r["status"]) for r in records)
    for key, count in totals.items():
        print(*key, count)
    failed = [r for r in records if r["status"] == "fail"]
    unassigned = [r for r in failed if not r["finding"]]
    print(f"{len(records)} rows, {len(failed)} failed, {len(unassigned)} unassigned")
    print(args.output)
    return int(bool(unassigned))


if __name__ == "__main__":
    sys.exit(main())

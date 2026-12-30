"""P4-A1: smoke-test the learner pairings before any competitive pilot.

    python scripts/audit_pilot_entry.py                        # all pairings and starts
    python scripts/audit_pilot_entry.py --pilot-logs FOLDER     # also audit B's saved logs

Every pairing plays one training episode and one frozen episode from four starting
inventories. Rewards, cash, masks, packets and learner updates are recomputed from the
market events. These are correctness checks. They say nothing about convergence, relative
performance or collusion.
"""

import argparse
import copy
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import audit_integration as audit
import check_agent_integration as p3a1
import sign_off_integration as signoff

from qd2.agents.base import DEALERS
from qd2.benchmarks import simulator_projection
from qd2.checkpoint import open_journal
from qd2.env import MarketEnvironment, load_config
from qd2.runner import run_episodes
from qd2.seeds import fingerprint

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "fixtures/pilot_entry_cases.json"
TOLERANCE = 1e-10
FIELDS = (
    "kind",
    "check",
    "pairing",
    "start",
    "dealer_0",
    "dealer_1",
    "master_seed",
    "compared",
    "max_abs_difference",
    "status",
    "owner",
    "interface_sha256",
    "config_sha256",
)
# Who looks first when a check fails.
OWNER = {
    "packets": "A",
    "rewards": "A",
    "ledger": "A",
    "same_feedback": "B",
    "same_fields": "A",
    "no_diagnostics": "B and C",
    "q_learning": "B",
    "model_learning": "C",
    "update_log": "B and C",
    "frozen": "B and C",
    "resume": "B and C",
    "transition_types": "A",
    "inspected_transitions": "A",
    "no_inventory_separate": "A",
    "pilot_plan": "B",
    "pilot_logs": "B",
}


# --------------------------------------------------------- checks on log rows


def replay_ledger(rows, config):
    """Cash, inventory, quotes and masks from IDs and events. Returns (count, worst).

    The liquidated cash minus starting wealth must equal the logged profit.
    """
    public, start = config["public_config"], config["initial_state"]
    offsets, horizon = public["offsets"], public["horizon"]
    worst, compared = 0.0, 0
    for first in range(0, len(rows), horizon):
        episode = rows[first : first + horizon]
        cash, held = dict(start["cash"]), dict(start["inventories"])
        price = start["reference_price"]
        opening = {d: cash[d] + held[d] * price for d in DEALERS}
        for t, row in enumerate(episode):
            fb, last = row["feedback"], t == horizon - 1
            state = {
                "inventories": held,
                "time_remaining": horizon - t,
                "reference_price": price,
            }
            masks = {d: {"bid": held[d] < 2, "ask": held[d] > -2} for d in DEALERS}
            if (
                fb["shared_state"] != state
                or fb["action_masks"] != masks
                or row["terminal"] is not last
                or fb["step_t"] != t
            ):
                return compared, math.inf
            held, winner = dict(held), fb["outcome"]
            if winner in DEALERS:
                sold = fb["order_side"] == "buy"
                bid, ask = divmod(fb["joint_action"][winner], 3)
                if not masks[winner]["ask" if sold else "bid"]:
                    return compared, math.inf
                paid = price + offsets[ask] if sold else price - offsets[bid]
                worst = max(worst, abs(paid - fb["execution_price"]))
                cash[winner] += (paid if sold else -paid) - public["fee"]
                held[winner] += -1 if sold else 1
            elif fb["execution_price"] is not None or fb["quantity"] != 0:
                return compared, math.inf
            price = row["next_reference_price"]
            for d in DEALERS:
                if row["dealers"][d]["q_after_execution"] != held[d]:
                    return compared, math.inf
                expected = audit.recomputed_reward(fb, d, price, public)
                worst = max(worst, abs(expected - row["dealers"][d]["reward"]))
            compared += 2
        for d in DEALERS:
            closed = cash[d] + held[d] * price
            closed -= public["liquidation_cost"] * abs(held[d])
            profit = math.fsum(row["dealers"][d]["profit"] for row in episode)
            worst = max(worst, abs(closed - opening[d] - profit))
    return compared, worst


def transition_types(rows):
    """Count the kinds of step that a smoke test has to exercise."""
    counts = dict.fromkeys(
        ("fill", "outside", "no_arrival", "boundary", "terminal_with_inventory"), 0
    )
    for row in rows:
        fb = row["feedback"]
        counts["fill"] += fb["outcome"] in DEALERS
        counts["outside"] += fb["outcome"] == "no_trade"
        counts["no_arrival"] += not fb["opportunity_occurred"]
        counts["boundary"] += any(
            abs(q) == 2 for q in fb["shared_state"]["inventories"].values()
        )
        counts["terminal_with_inventory"] += row["terminal"] and any(
            row["dealers"][d]["q_after_execution"] for d in DEALERS
        )
    return counts


def model_fits(runs):
    """Refits that were accepted and refits that used a fallback, from the logs."""
    used = [
        update["fallback_active"]
        for rows in runs.values()
        for row in rows
        for update in (row["dealers"][d]["q_update"] for d in DEALERS)
        if update and update.get("refit")
    ]
    return len(used) - sum(used), sum(used)


# ---------------------------------------------------------------- smoke runs


def start_config(base, start):
    config = copy.deepcopy(base)
    config["initial_state"]["inventories"] = dict(zip(DEALERS, start["inventories"]))
    if start["id"] != "neutral":
        config["config_id"] = f"p4-a1-{start['id']}"
        config["status"] = "integration_diagnostic_only"
    return config


def play(learners, seats, config, run, **options):
    agents = {}
    for dealer, name in zip(DEALERS, seats, strict=True):
        cls, arguments, _ = learners[name]
        agents[dealer] = cls(**arguments)
    played = agents
    if "wrap" in options:
        played = options.pop("wrap")(agents)
    rows = []
    for episode, _ in run_episodes(
        MarketEnvironment(), played, config, **run, **options
    ):
        rows += episode
    return rows, agents


def smoke_run(learners, packets, base, start, seats, run_id, seed, stops):
    """Return ({check: (compared, difference)}, training rows)."""
    config = start_config(base, start)
    public = config["public_config"]
    run = {"run_id": run_id, "master_seed": seed}
    payloads, wrapped = {d: [] for d in DEALERS}, {}

    def wrap(agents):
        for dealer, agent in agents.items():

            def update(
                observation, action, result, dealer=dealer, original=agent.update
            ):
                payloads[dealer].append(copy.deepcopy((observation, action, result)))
                original(observation, action, result)

            agent.update = update
            # P3-A1's wrapper rejects any field outside the learner contract.
            wrapped[dealer] = p3a1.AuditedAgent(agent, packets)
        return wrapped

    rows, agents = play(learners, seats, config, run, wrap=wrap)
    checks = {}

    def add(name, compared, difference):
        count, worst = checks.get(name, (0, 0.0))
        checks[name] = count + compared, max(worst, difference)

    add("ledger", *replay_ledger(rows, config))
    a, b = (payloads[d] for d in DEALERS)
    add("same_feedback", len(rows), sum(x[2] != y[2] for x, y in zip(a, b)))
    seen = [wrapped[d].seen for d in DEALERS]
    add("same_fields", sum(map(len, seen[0].values())), int(seen[0] != seen[1]))
    for dealer, name in zip(DEALERS, seats):
        agent = agents[dealer]
        add("packets", *audit.check_packets(payloads[dealer], rows, dealer))
        add("rewards", *audit.check_rewards(payloads[dealer], rows, public))
        del agent.update  # Remove the recorder before looking at what is held.
        add("no_diagnostics", 1, len(p3a1.held_diagnostics(agent)))
        if name == "Q":
            add("q_learning", *audit.check_q_update(agent, rows, dealer, public))
        else:
            for check in (audit.check_observation_counts, audit.check_opponent_counts):
                add("model_learning", *check(agent, rows, dealer))
            add(
                "model_learning",
                *audit.check_planned_rewards(agent, rows, dealer, public),
            )
        missing = sum(row["dealers"][dealer]["q_update"] is None for row in rows)
        add("update_log", len(rows), missing)

    policies = {d: copy.deepcopy(audit.saved_policy(agents[d])) for d in DEALERS}
    frozen, after = play(learners, seats, config, run, frozen=policies)
    explored = sum(r["dealers"][d]["exploration_flag"] for r in frozen for d in DEALERS)
    changed = sum(
        fingerprint(audit.saved_policy(after[d])) != fingerprint(policies[d])
        for d in DEALERS
    )
    add("frozen", 2 * len(frozen), explored + changed)
    add("ledger", *replay_ledger(frozen, config))

    full = json.loads(json.dumps(rows))
    for stop in stops:
        resumed = resumed_rows(learners, seats, config, run, stop)
        add("resume", len(full), sum(x != y for x, y in zip(full, resumed)))
    return checks, rows


def resumed_rows(learners, seats, config, run, stop):
    """Both learners stop after the same step and resume from B's journal."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "run.db"
        with open_journal(path, source="p4-a1", stop_after=stop) as db:
            play(learners, seats, config, run, journal=db)
        with open_journal(path, source="p4-a1", resume=True) as db:
            play(learners, seats, config, run, journal=db)
            return [row for row, _ in db.history()]


def check_inspected(cases, runs):
    """Steps worked out by hand, compared with the logged step."""
    worst = 0.0
    for case in cases:
        row = runs[case["pairing"], case["start"]][case["step"]]
        fb = row["feedback"]
        event = {
            "inventories": [fb["shared_state"]["inventories"][d] for d in DEALERS],
            "time_remaining": fb["shared_state"]["time_remaining"],
            "actions": [fb["joint_action"][d] for d in DEALERS],
            "order_side": fb["order_side"],
            "outcome": fb["outcome"],
            "price_move": row["next_reference_price"]
            - fb["shared_state"]["reference_price"],
        }
        if event != case["event"]:
            return len(cases), math.inf
        for d, reward in zip(DEALERS, case["rewards"]):
            worst = max(worst, abs(row["dealers"][d]["reward"] - reward))
    return len(cases), worst


# ----------------------------------------------- no-inventory configuration


def check_no_inventory(base, learners):
    """The static diagnostic has its own identity and is refused as a normal run."""
    static = simulator_projection(base)
    violations = [
        fingerprint(static) == fingerprint(base),
        static["config_id"] == base["config_id"],
        static["status"] != "diagnostic_only",
        static["approved_for_integration"] is not False,
        static["public_config"]["approved_for_integration"] is not False,
        static["public_config"]["horizon"] != 1,
        base["public_config"]["horizon"] != 50,
        base["public_config"]["inventory_penalty"] <= 0,
    ]
    for seats in (("Q", "Q"), ("Model", "Q"), ("Model", "Model")):
        try:
            play(learners, seats, static, {"run_id": "static", "master_seed": 1})
            violations.append(True)
        except ValueError:
            violations.append(False)
    return len(violations), sum(violations)


def check_pilot_plan(base):
    """Every planned pilot uses the environment that its name says."""
    from qd2.pilots import INVENTORY, STATIC, plan

    names = {
        STATIC: fingerprint(simulator_projection(base)),
        INVENTORY: fingerprint(base),
    }
    path = ROOT / "configs/pilot_manifest.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    planned = [{k: str(v) for k, v in row.items()} for row in plan(base)]
    wrong = int(saved != planned) + sum(
        row["environment_sha256"] != names[row["scenario"]]
        or row["scenario"] not in row["run_id"]
        for row in saved
    )
    seeds = [row["master_seed"] for row in saved if not row["swap_of"]]
    return len(saved) + 1, wrong + (len(set(seeds)) != len(seeds))


def check_pilot_logs(folder, base):
    """Audit the raw logs of B's preflight or pilot folder, one result per run."""
    known = {
        fingerprint(simulator_projection(base)): "no_inventory_diagnostic",
        fingerprint(base): "inventory_smoke",
    }
    results = []
    for path in sorted(Path(folder).glob("*/raw.jsonl")):
        settings = json.loads((path.parent / "settings.json").read_text("utf-8"))
        rows = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
        config, plan = settings["environment"], settings["plan"]
        compared, worst = replay_ledger(rows, config)
        phases = [row["mode"] for row in rows]
        wrong = (
            known.get(fingerprint(config)) != plan["scenario"]
            or phases.count("training") != plan["training"] * plan["horizon"]
            or phases.count("frozen_evaluation")
            != plan["frozen_evaluation"] * plan["horizon"]
            or any(
                row["mode"] == "frozen_evaluation"
                and (
                    row["dealers"][d]["exploration_flag"]
                    or row["dealers"][d]["epsilon"] != 0
                    or row["dealers"][d]["q_update"] is not None
                )
                for row in rows
                for d in DEALERS
            )
        )
        results.append((plan, compared, math.inf if wrong else worst))
    if not results:
        raise ValueError(f"No raw.jsonl files under {folder}")
    return results


# -------------------------------------------------------------------- command


def run_audit(cases, base, learners, pilot_logs=None):
    """Return (rows of the results table, transition counts by pairing, runs)."""
    packets = p3a1.load_fixture()["learner_packets"]
    versions = {
        "interface_sha256": signoff.interface_version(),
        "config_sha256": fingerprint(base),
    }
    records, counts, runs = [], {}, {}

    def add(check, compared, difference, **extra):
        passed = difference <= TOLERANCE
        records.append(
            {
                **dict.fromkeys(FIELDS, ""),
                "kind": "smoke_test",
                "check": check,
                "compared": compared,
                "max_abs_difference": "<=1e-10" if passed else f"{difference:.3g}",
                "status": "pass" if passed else "fail",
                "owner": "" if passed else OWNER[check],
                **versions,
                **extra,
            }
        )

    for pairing in cases["pairings"]:
        total = {}
        for start in cases["starts"]:
            seed = start["master_seed"]
            checks, rows = smoke_run(
                learners,
                packets,
                base,
                start,
                pairing["seats"],
                f"p4a1-smoke-{pairing['id']}-{start['id']}",
                seed,
                cases["stop_after_steps"],
            )
            runs[pairing["id"], start["id"]] = rows
            where = {
                "pairing": pairing["id"],
                "start": start["id"],
                **dict(zip(DEALERS, pairing["seats"])),
                "master_seed": seed,
            }
            for name, result in checks.items():
                add(name, *result, **where)
            for kind, count in transition_types(rows).items():
                total[kind] = total.get(kind, 0) + count
        counts[pairing["id"]] = total
        add(
            "transition_types",
            sum(total.values()),
            sum(n == 0 for n in total.values()),
            pairing=pairing["id"],
        )
    add("inspected_transitions", *check_inspected(cases["inspected"], runs))
    add("no_inventory_separate", *check_no_inventory(base, learners))
    try:
        add("pilot_plan", *check_pilot_plan(base))
    except ModuleNotFoundError as error:
        if error.name != "qd2.pilots":
            raise
        print("SKIP pilot_plan: B's pilot runner is not on this branch")
    if pilot_logs is not None:
        for plan, compared, worst in check_pilot_logs(pilot_logs, base):
            add(
                "pilot_logs",
                compared,
                worst,
                pairing=plan["run_id"],
                dealer_0=plan["dealer_0"],
                dealer_1=plan["dealer_1"],
                master_seed=plan["master_seed"],
            )
    return records, counts, runs


def load_learners():
    findings = json.loads(audit.CASES.read_text(encoding="utf-8"))
    return {
        "Q": audit.load_learner(findings, "q"),
        "Model": audit.load_learner(findings, "model"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--pilot-logs", type=Path, help="Attempt folder from B's runner"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/local/p4_a1/pilot_entry_smoke.csv",
    )
    args = parser.parse_args(argv)
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    base = load_config(ROOT / cases["base_config"])
    records, counts, runs = run_audit(cases, base, load_learners(), args.pilot_logs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for pairing, total in counts.items():
        print(pairing, *(f"{kind}={n}" for kind, n in total.items()))
    accepted, fallback = model_fits(runs)
    print(f"model refits: {accepted} accepted, {fallback} used a fallback")
    failed = [r for r in records if r["status"] == "fail"]
    for r in failed:
        print(f"FAIL {r['check']} {r['pairing']} {r['start']}: owner {r['owner']}")
    print(f"{len(records)} smoke checks, {len(failed)} failed")
    print(f"interface {records[0]['interface_sha256']}")
    print(args.output)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())

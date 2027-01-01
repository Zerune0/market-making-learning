"""P4-A2: rebuild the accounting, masks and market events of pilot runs from their logs.

    python scripts/audit_pilots.py                        # B's archive, 24 rehearsal runs, tables
    python scripts/audit_pilots.py --pilot-logs FOLDER    # one new batch, such as results/pilots/b0a1

Everything is recomputed from the submitted action IDs, the recorded market events and the
seeds. No reward, ledger, choice or summary function of the simulator or runner is used. A
failed check gives the first steps where it failed, the reason and who looks first.
"""

import argparse
import csv
import json
import math
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from random import Random
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from qd2.benchmarks import (  # noqa: E402
    StaticGame,
    classify_payoffs,
    payoff_table,
    simulator_projection,
)
from qd2.env import enumerate_transitions, load_config  # noqa: E402
from qd2.pilots import paired_deltas, plan, run_pair, write_json  # noqa: E402
from qd2.seeds import ENVIRONMENT, fingerprint, seed_bundle  # noqa: E402

DEALERS = ("dealer_0", "dealer_1")
PHASES = ("training", "frozen_evaluation")
ARCHIVE = ROOT / "results/examples/p4_b1_preflight.zip"
TABLES = ROOT / "results/validation"
TOLERANCE = 1e-10
MAX_FLAGS = 5  # Steps listed for one failed check. The count covers all of them.
REHEARSAL_SEED = 2027010100  # Never used by a planned run.
FIELDS = (
    "kind",
    "source",
    "run_id",
    "scenario",
    "pairing",
    "check",
    "phase",
    "episode",
    "step",
    "inventories",
    "actions",
    "event",
    "reward_0",
    "reward_1",
    "compared",
    "max_abs_difference",
    "status",
    "reason",
    "owner",
)
OWNER = {
    "configuration": "B",
    "complete": "B",
    "actions_and_masks": "A",
    "wealth_and_rewards": "A",
    "market_events": "A",
    "decision_order": "B and C",
    "episode_summary": "B",
    "restart_journal": "B",
    "frozen_evaluation": "B and C",
    "benchmark_kernel": "A",
    "relabelled_dealers": "A",
    "seat_swap": "B",
    "static_payoff": "A",
    "benchmark_tables": "A and C",
    "q_trace": "B",
}


class Check:
    """Counts comparisons and keeps the location and reason of each mismatch."""

    def __init__(self):
        self.compared, self.worst, self.flags, self.failed = 0, 0.0, [], 0

    def same(self, actual, expected, name, row=None):
        self.compared += 1
        if actual != expected:
            self._flag(math.inf, f"{name}: logged {actual}, rebuilt {expected}", row)

    def close(self, actual, expected, name, row=None):
        self.compared += 1
        number = type(actual) in (int, float) and math.isfinite(actual)
        gap = abs(actual - expected) if number else math.inf
        self.worst = max(self.worst, gap)
        if gap > TOLERANCE:
            self._flag(gap, f"{name}: logged {actual}, rebuilt {expected:.12g}", row)

    def true(self, holds, reason, row=None):
        self.compared += 1
        if not holds:
            self._flag(math.inf, reason, row)

    def _flag(self, gap, reason, row):
        self.worst = max(self.worst, gap)
        self.failed += 1
        if len(self.flags) < MAX_FLAGS:
            where = (row["mode"], row["episode"], row["step"]) if row else ("", "", "")
            self.flags.append((where, reason))


# ----------------------------------------------------------- rebuild from events


def quotes(action, q, price, offsets):
    """A disabled side keeps its nominal offset and has no price."""
    bid, ask = offsets[action // 3], offsets[action % 3]
    return {
        "bid_offset": bid,
        "ask_offset": ask,
        "bid_price": price - bid if q < 2 else None,
        "ask_price": price + ask if q > -2 else None,
    }


def fill_chances(quoted, side, truth):
    """Logit choice between both simultaneous quotes and buying from nobody."""
    name = "ask" if side == "buy" else "bid"
    weights = [
        math.exp(
            truth["fill_intercept"]
            - truth["fill_sensitivity"] * quoted[d][name + "_offset"]
        )
        if quoted[d][name + "_price"] is not None
        else 0.0
        for d in DEALERS
    ] + [1.0]
    total = math.fsum(weights)
    return dict(zip((*DEALERS, "no_trade"), (w / total for w in weights)))


def first_above(chances, draw):
    total, chosen = 0.0, None
    for label, chance in chances.items():
        if chance > 0:
            total, chosen = total + chance, label
            if draw < total:
                break
    return chosen


def episodes(rows, horizon):
    for first in range(0, len(rows), horizon):
        yield rows[first : first + horizon]


def check_steps(rows, config, checks):
    """Masks, quotes, cash, inventory, penalty, liquidation and reward for each step."""
    public, start = config["public_config"], config["initial_state"]
    masks, money = checks["actions_and_masks"], checks["wealth_and_rewards"]
    horizon = public["horizon"]
    for episode in episodes(rows, horizon):
        cash, held = dict(start["cash"]), dict(start["inventories"])
        price = start["reference_price"]
        opening = {d: cash[d] + held[d] * price for d in DEALERS}
        penalties = dict.fromkeys(DEALERS, 0.0)
        for t, row in enumerate(episode):
            fb, left = row["feedback"], horizon - t
            last, move = left == 1, row["next_reference_price"] - price
            masks.same(
                fb["shared_state"],
                {
                    "inventories": held,
                    "time_remaining": left,
                    "reference_price": price,
                },
                "state before the joint action",
                row,
            )
            masks.same((row["terminal"], fb["step_t"]), (last, t), "last step", row)
            quoted = {}
            for i, d in enumerate(DEALERS):
                seat, q = row["dealers"][d], held[d]
                action = fb["joint_action"][d]
                legal = type(action) is int and action in range(9)
                masks.true(legal, f"{d} action ID {action} is not one of 0 to 8", row)
                if not legal:
                    return
                masks.same(seat["action_id"], action, f"{d} action ID", row)
                # A disabled side is recorded as its smallest index.
                collapsed = (
                    action % 3 if q == 2 else action - action % 3 if q == -2 else action
                )
                masks.same(seat["effective_id"], collapsed, f"{d} effective ID", row)
                masks.same(
                    fb["action_masks"][d],
                    {"bid": q < 2, "ask": q > -2},
                    f"{d} mask",
                    row,
                )
                masks.same(seat["legal_ids"], list(range(9)), f"{d} legal IDs", row)
                masks.same(seat["state"], [q, held[DEALERS[1 - i]], left], d, row)
                quoted[d] = quotes(action, q, price, public["offsets"])
            masks.same(fb["realized_quotes"], quoted, "quotes", row)

            winner, side = fb["outcome"], fb["order_side"]
            filled, traded = winner in DEALERS, None
            if filled:
                traded = quoted[winner]["ask_price" if side == "buy" else "bid_price"]
                masks.true(traded is not None, f"{winner} filled a disabled side", row)
                if traded is None:
                    return
                change = -1 if side == "buy" else 1
                cash[winner] -= change * traded + public["fee"]
                held[winner] += change
            money.same(fb["execution_price"], traded, "execution price", row)
            money.same(fb["quantity"], int(filled), "quantity", row)
            for d in DEALERS:
                seat, q = row["dealers"][d], held[d]
                closing = public["liquidation_cost"] * abs(q) if last else 0.0
                penalty = public["inventory_penalty"] * q * q
                # Wealth change in terms of the trade and the price move.
                edge = abs(traded - price) - public["fee"] if d == winner else 0.0
                profit = edge + q * move - closing
                penalties[d] += penalty
                money.same(seat["q_after_execution"], q, f"{d} inventory", row)
                money.same(seat["fill"], d == winner, f"{d} fill", row)
                fee = public["fee"] if d == winner else 0
                money.close(seat["fee"], fee, f"{d} fee", row)
                money.close(seat["penalty"], penalty, f"{d} penalty", row)
                money.close(seat["liquidation"], -closing, f"{d} liquidation", row)
                money.close(seat["profit"], profit, f"{d} profit", row)
                money.close(seat["reward"], profit - penalty, f"{d} reward", row)
                kept = 0 if last else q
                rival = 0 if last else held[DEALERS[DEALERS[0] == d]]
                money.same(
                    seat["next_state"], [kept, rival, left - 1], f"{d} next state", row
                )
            price = row["next_reference_price"]
        for d in DEALERS:  # Separate route: closing wealth against summed rewards.
            closed = cash[d] + held[d] * price
            closed -= public["liquidation_cost"] * abs(held[d])
            total = math.fsum(r["dealers"][d]["reward"] for r in episode)
            money.close(
                total, closed - opening[d] - penalties[d], f"{d} episode", episode[-1]
            )


def check_events(rows, config, row_plan, check):
    """Redraw arrival, side, winner and price from the seeds and both posted quotes."""
    truth, horizon = config["simulator_private"], config["public_config"]["horizon"]
    stream = row_plan["swap_of"] or row_plan["run_id"]
    moves = dict(zip(truth["price_increments"], truth["price_increment_probabilities"]))
    for episode in episodes(rows, horizon):
        seeds = seed_bundle(
            int(row_plan["master_seed"]),
            stream,
            episode[0]["mode"],
            "environment",
            episode=episode[0]["episode"],
        )
        streams = {name: Random(seeds[name]) for name in ENVIRONMENT}
        for row in episode:
            fb = row["feedback"]
            draw = {name: source.random() for name, source in streams.items()}
            side = winner = None
            if draw["arrival"] < truth["arrival_probability"]:
                buys = draw["side"] < truth["customer_buy_probability"]
                side = "buy" if buys else "sell"
                chances = fill_chances(fb["realized_quotes"], side, truth)
                winner = first_above(chances, draw["allocation"])
            move = first_above(moves, draw["price"])
            check.same(
                (fb["opportunity_occurred"], fb["order_side"], fb["outcome"]),
                (side is not None, side, winner),
                "customer and winner",
                row,
            )
            check.same(
                row["next_reference_price"] - fb["shared_state"]["reference_price"],
                move,
                "price move",
                row,
            )


def check_decisions(rows, settings, checks):
    """Each explore-or-not choice uses that dealer's own stream, not the rival's move."""
    order, frozen = checks["decision_order"], checks["frozen_evaluation"]
    row_plan = settings["plan"]
    stream = row_plan["swap_of"] or row_plan["run_id"]
    owners = DEALERS[::-1] if row_plan["swap_of"] else DEALERS
    for d, owner in zip(DEALERS, owners):
        rule = settings["policies"][d]
        schedule = rule.get("schedule", rule)
        seeds = seed_bundle(int(row_plan["master_seed"]), stream, "training", owner)
        gate, decision = Random(seeds["exploration_gate"]), 0
        for row in rows:
            seat = row["dealers"][d]
            if row["mode"] != "training":
                frozen.same(
                    (seat["exploration_flag"], seat["epsilon"], seat["q_update"]),
                    (False, 0, None),
                    f"{d} explores or learns",
                    row,
                )
                continue
            start, end = schedule["start"], schedule["end"]
            part = min(1.0, decision / schedule["decay_decisions"])
            epsilon = start + (end - start) * part
            order.close(seat["epsilon"], epsilon, f"{d} exploration rate", row)
            order.same(
                seat["exploration_flag"], gate.random() < epsilon, f"{d} explores", row
            )
            order.true(seat["q_update"] is not None, f"{d} has no update", row)
            decision += 1


def check_summaries(rows, summaries, public, check):
    horizon = public["horizon"]
    whole = list(episodes(rows, horizon))
    check.same(len(summaries), len(whole), "number of episode summaries")
    for summary, episode in zip(summaries, whole):
        last = episode[-1]
        check.same(
            (summary["mode"], summary["episode"]), (last["mode"], last["episode"]), "ID"
        )
        events = [r["feedback"] for r in episode]
        fills = sum(e["outcome"] in DEALERS for e in events)
        arrivals = sum(e["order_side"] is not None for e in events)
        market = summary["market"]
        for name, value in (
            ("volume", fills),
            ("arrivals", arrivals),
            ("outside", arrivals - fills),
            ("no_arrival", horizon - arrivals),
        ):
            check.same(market[name], value, name, last)
        for d in DEALERS:
            seats, total = [r["dealers"][d] for r in episode], summary["dealers"][d]
            held = [s["q_after_execution"] for s in seats]
            rewards = [s["reward"] for s in seats]
            for name, value in (
                ("profit", math.fsum(s["profit"] for s in seats)),
                ("reward_sum", math.fsum(rewards)),
                (
                    "discounted_return",
                    math.fsum(r * public["gamma"] ** t for t, r in enumerate(rewards)),
                ),
                ("fills", sum(e["outcome"] == d for e in events)),
                ("mean_q2", sum(q * q for q in held) / horizon),
                ("boundary_occupancy", sum(abs(q) == 2 for q in held) / horizon),
            ):
                check.close(total[name], value, f"{d} {name}", last)


def check_kernel(rows, config, checks):
    """The exact transitions behind the benchmarks give the logged reward.

    Swapping the two dealers' positions and quotes must swap their rewards and leave the
    probability unchanged.
    """
    kernel, relabel = checks["benchmark_kernel"], checks["relabelled_dealers"]
    other = dict(zip(DEALERS, DEALERS[::-1]))
    tables = {}

    def branch(row, swapped):
        fb = row["feedback"]
        name = other if swapped else dict(zip(DEALERS, DEALERS))
        state = fb["shared_state"]
        held = {name[d]: q for d, q in state["inventories"].items()}
        ids = {name[d]: a for d, a in fb["joint_action"].items()}
        key = (*(held[d] for d in DEALERS), *(ids[d] for d in DEALERS))
        key += (state["time_remaining"] == 1,)
        if key not in tables:
            # Rewards depend on the price move and not on the price itself.
            start = {
                "reference_price": 100,
                "cash": dict.fromkeys(DEALERS, 0),
                "inventories": held,
                "time_remaining": state["time_remaining"],
            }
            tables[key] = {
                tuple(b["event"][k] for k in ("order_side", "outcome"))
                + (b["event"]["price_increment"],): b
                for b in enumerate_transitions(config, start, ids)
            }
        winner = name.get(fb["outcome"], fb["outcome"])
        move = row["next_reference_price"] - state["reference_price"]
        return tables[key].get((fb["order_side"], winner, move))

    for row in rows:
        plain, swapped = branch(row, False), branch(row, True)
        kernel.true(plain is not None, "event has no benchmark branch", row)
        relabel.true(swapped is not None, "swapped event has no branch", row)
        if plain is None or swapped is None:
            continue
        relabel.close(swapped["probability"], plain["probability"], "probability", row)
        for d in DEALERS:
            reward = row["dealers"][d]["reward"]
            kernel.close(reward, plain["rewards"][d], f"{d} benchmark reward", row)
            relabel.close(
                reward, swapped["rewards"][other[d]], f"{d} reward after swap", row
            )


def check_journals(folder, rows, check):
    """The restart journals hold exactly the exported steps."""
    stored = []
    for phase in PHASES:
        path = folder / f"{phase}.sqlite"
        check.true(path.is_file(), f"{path.name} is missing")
        if not path.is_file():
            return
        address = path.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(address, uri=True)) as db:
            history = db.execute("SELECT raw FROM history ORDER BY seq")
            stored += [json.loads(raw) for (raw,) in history]
    check.same(len(stored), len(rows), "journal length")
    for saved, row in zip(stored, rows):
        check.compared += 1
        if saved != row:
            check._flag(math.inf, "journal and exported step differ", row)


# ------------------------------------------------------------------- one run


def read_lines(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def planned(base):
    """Every run a manifest reserves, by ID."""
    rows = {r["run_id"]: r for r in plan(base, preflight=True)}
    for name in ("pilot_manifest.csv", "inventory_pilot_matrix.csv"):
        path = ROOT / "configs" / name  # The second arrives with P4-B2.
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as stream:
                rows.update({r["run_id"]: r for r in csv.DictReader(stream)})
    return rows


def load_json(path):
    return json.loads(path.read_text("utf-8"))


def run_settings(folder, base):
    """P4-B1 saves settings with each run. P4-B2 saves one plan for the whole batch."""
    if (folder / "settings.json").is_file():
        return load_json(folder / "settings.json")
    rows = load_json(folder.parent / "settings.json")["plan"]
    learned = load_json(folder / "policies.json")
    return {
        "plan": next(r for r in rows if r["run_id"] == folder.name),
        "environment": base,
        "policies": {d: learned[d]["settings"] for d in DEALERS},
    }


def expected_runs(folder):
    """Runs that this attempt started, from B's ledger or batch plan, with their status."""
    batch = folder / "settings.json"
    if batch.is_file():
        done = "failed" if (folder / "failure.json").is_file() else "complete"
        return {r["run_id"]: done for r in load_json(batch)["plan"]}
    for path in (folder / "manifest.csv", folder.parent / "manifest.csv"):
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as stream:
                return {
                    r["run_id"]: r["status"]
                    for r in csv.DictReader(stream)
                    if r["attempt"] == folder.name or path.parent == folder
                }
    return {}


def audit_run(folder, base, reserved):
    """Return (settings, rows, {check: Check})."""
    settings = run_settings(folder, base)
    row_plan, config = settings["plan"], settings["environment"]
    public = config["public_config"]
    rows = read_lines(folder / "raw.jsonl")
    checks = {name: Check() for name in OWNER if name not in GROUP_CHECKS}

    setup = checks["configuration"]
    static = "no_inventory" in row_plan["scenario"]
    market = simulator_projection(base) if static else base
    setup.same(fingerprint(config), fingerprint(market), "market configuration")
    setup.same(row_plan["environment_sha256"], fingerprint(market), "planned market")
    if not row_plan["run_id"].startswith("p4a2-rehearsal"):
        wanted = reserved.get(row_plan["run_id"])
        setup.true(wanted is not None, "run ID is not in any committed plan")
        for name, value in (wanted or {}).items():
            setup.same(str(row_plan.get(name)), str(value), f"planned {name}")

    whole, horizon = checks["complete"], public["horizon"]
    expected = [
        (row_plan["run_id"], phase, episode, step)
        for phase in PHASES
        for episode in range(int(row_plan[phase]))
        for step in range(horizon)
    ]
    found = [(r["run_id"], r["mode"], r["episode"], r["step"]) for r in rows]
    whole.compared += len(expected)
    if found != expected:
        whole._flag(math.inf, "steps are missing, repeated or out of order", None)
        return settings, rows, checks
    check_steps(rows, config, checks)
    if checks["actions_and_masks"].failed or checks["wealth_and_rewards"].failed:
        # Later checks read the same fields, so a broken log would only repeat itself.
        return settings, rows, checks
    check_events(rows, config, row_plan, checks["market_events"])
    check_decisions(rows, settings, checks)
    summaries = read_lines(folder / "summary.jsonl")
    check_summaries(rows, summaries, public, checks["episode_summary"])
    check_journals(folder, rows, checks["restart_journal"])
    check_kernel(rows, config, checks)
    return settings, rows, checks


# ------------------------------------------------------------- groups of runs


def check_swap(first, second, folder):
    """Matched mixed runs share the market and give the recorded seat differences."""
    check = Check()
    other = dict(zip(DEALERS, DEALERS[::-1]))
    sums = {}
    for a, b in zip(first["rows"], second["rows"], strict=True):
        for name in ("opportunity_occurred", "order_side"):
            check.same(b["feedback"][name], a["feedback"][name], name, b)
        check.same(b["next_reference_price"], a["next_reference_price"], "price", b)
        for d in DEALERS:
            mine, same_learner = b["dealers"][d], a["dealers"][other[d]]
            check.same(mine["exploration_flag"], same_learner["exploration_flag"], d, b)
            for name in ("profit", "reward", "fill"):
                key = b["mode"], second["plan"][d], name
                sums.setdefault(key, []).append(mine[name] - same_learner[name])
    info = load_json(folder / "metadata.json")
    logged = info.get("swap_minus_original_per_period", {})
    for (phase, learner, name), values in sums.items():
        value = logged.get(phase, {}).get(learner, {}).get(name)
        check.close(value, math.fsum(values) / len(values), f"{phase} {learner} {name}")
    return check


def check_static(runs, base):
    """Each one-step profit is an outcome in the payoff table, and the mean agrees."""
    check, game = Check(), StaticGame.from_config(base)
    table = {(r["action_0"], r["action_1"]): r for r in payoff_table(game)}
    gap = variance = 0.0
    for run in runs:
        for row in run["rows"]:
            fb = row["feedback"]
            entry = table[tuple(fb["joint_action"][d] for d in DEALERS)]
            side = "ask" if fb["order_side"] == "buy" else "bid"
            for i, d in enumerate(DEALERS):
                won = entry[f"{side}_offset_{i}"] - game.fee
                paid = won if fb["outcome"] == d else 0.0
                check.close(row["dealers"][d]["profit"], paid, f"{d} payoff", row)
                chance = {
                    s: entry[f"{o}_{d}"] for s, o in (("ask", "buy"), ("bid", "sell"))
                }
                values = [
                    (chance[s], entry[f"{s}_offset_{i}"] - game.fee)
                    for s in ("ask", "bid")
                ]
                mean = math.fsum(p * x for p, x in values)
                check.close(entry[f"profit_{i}"], mean, "expected payoff", row)
                gap += paid - mean
                variance += math.fsum(p * x * x for p, x in values) - mean * mean
            # Only one dealer can fill, so the two gaps move against each other.
            variance -= 2 * entry["profit_0"] * entry["profit_1"]
    z = gap / math.sqrt(variance) if variance > 0 else 0.0
    if abs(z) > 4:
        check._flag(math.inf, f"mean payoff is {z:.1f} standard errors away", None)
    return check, z


def check_tables(base):
    """Saved static and dynamic benchmarks still belong to this market."""
    check, market = Check(), fingerprint(base)
    rebuilt = payoff_table(StaticGame.from_config(base))
    classes = {(r["action_0"], r["action_1"]): r for r in classify_payoffs(rebuilt)}

    def saved(name):
        with (TABLES / name).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        ours = [r for r in rows if r["source_config_sha256"] == market]
        check.same(len(ours), 81, f"{name} rows for this market")
        return ours

    for old, new in zip(saved("static_payoffs.csv"), rebuilt):
        for name, value in new.items():
            check.close(float(old[name]), value, f"static {name}")
    for old in saved("equilibrium_candidates.csv"):
        new = classes[int(old["action_0"]), int(old["action_1"])]
        for name in ("pure_nash", "joint_profit_maximum"):
            check.same(old[name], str(new[name]), name)
    oracle = load_json(TABLES / "oracle_base_v1.json")
    check.same(oracle["config_sha256"], market, "dynamic benchmark market")
    check_bellman(oracle, base, check)
    return check


def check_bellman(oracle, base, check):
    """Rebuild the saved dynamic values from the simulator's exact transitions."""
    values = {(0, 0, 0): 0.0}
    rival, gamma = oracle["opponent"], oracle["gamma"]
    states = sorted(oracle["states"], key=lambda s: s["time_remaining"])
    cached = {}
    for state in states:
        h, mine, other = state["time_remaining"], state["q_self"], state["q_opp"]
        best = -math.inf
        for action, logged in enumerate(state["q_values"]):
            key = (h == 1, mine, other, action)
            if key not in cached:
                start = {
                    "reference_price": 100,
                    "cash": dict.fromkeys(DEALERS, 0),
                    "inventories": dict(zip(DEALERS, (mine, other))),
                    "time_remaining": h,
                }
                cached[key] = [
                    (
                        b["probability"],
                        b["rewards"]["dealer_0"],
                        tuple(b["next_state"]["inventories"][d] for d in DEALERS),
                    )
                    for b in enumerate_transitions(
                        base, start, dict(zip(DEALERS, (action, rival)))
                    )
                ]
            value = math.fsum(
                p * (r + gamma * values[(h - 1, *after)]) for p, r, after in cached[key]
            )
            best = max(best, value)
            # The file keeps 12 decimals.
            check.close(logged, value, f"dynamic value at {h}, {mine}, {other}")
        values[h, mine, other] = best


def check_q_trace(base):
    """P3-B3's saved three-step trace adds up."""
    check, public = Check(), base["public_config"]
    with (TABLES / "q_inventory_trace.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            where = {k: r[k] for k in ("episode", "step")} | {"mode": r["role"]}
            q, after, action = (int(r[k]) for k in ("q", "q_after_execution", "action"))
            won, last = r["outcome"] == r["dealer"], r["h"] == "1"
            collapsed = (
                action % 3 if q == 2 else action - action % 3 if q == -2 else action
            )
            check.same(int(r["effective_id"]), collapsed, "effective ID", where)
            check.same(abs(after - q), int(won), "one unit per fill", where)
            check.same(int(r["q_next"]), 0 if last else after, "next inventory", where)
            index = action % 3 if after < q else action // 3
            edge = public["offsets"][index] if won else 0
            fee = public["fee"] if won else 0
            closing = public["liquidation_cost"] * abs(after) if last else 0
            penalty = public["inventory_penalty"] * after**2
            profit = edge - fee + after * float(r["price_change"]) - closing
            check.close(float(r["offset_earned"]), edge, "offset", where)
            check.close(float(r["profit"]), profit, "profit", where)
            check.close(float(r["reward"]), profit - penalty, "reward", where)
    return check


# ------------------------------------------------------- steps shown to readers

KINDS = {
    "long limit (+2)": lambda r: (
        2 in r["feedback"]["shared_state"]["inventories"].values()
    ),
    "short limit (-2)": lambda r: (
        -2 in r["feedback"]["shared_state"]["inventories"].values()
    ),
    "last step with inventory": lambda r: (
        r["terminal"] and any(r["dealers"][d]["q_after_execution"] for d in DEALERS)
    ),
    "customer declined": lambda r: r["feedback"]["outcome"] == "no_trade",
    "no arrival": lambda r: r["feedback"]["order_side"] is None,
    "fill": lambda r: r["feedback"]["outcome"] in DEALERS,
}


def sampled(runs):
    """The first step of each kind for every market and pairing, with its numbers."""
    seen, counts = set(), {}
    for run in runs:
        group = run["plan"]["scenario"], run["plan"]["pairing"]
        for row in run["rows"]:
            for kind, matches in KINDS.items():
                if not matches(row):
                    continue
                counts[(*group, kind)] = counts.get((*group, kind), 0) + 1
                if (*group, kind) in seen:
                    continue
                seen.add((*group, kind))
                yield run, kind, row
    sampled.counts = counts


def describe(row):
    fb = row["feedback"]
    move = row["next_reference_price"] - fb["shared_state"]["reference_price"]
    event = {
        None: "no arrival",
        "no_trade": f"{fb['order_side']} declined",
    }.get(
        fb["outcome"], f"{fb['order_side']} {fb['outcome']} at {fb['execution_price']}"
    )
    return f"{event}; price {move:+g}"


# -------------------------------------------------------------------- command

GROUP_CHECKS = {"seat_swap", "static_payoff", "benchmark_tables", "q_trace"}


def rehearse(base, folder):
    """All 24 planned pilot settings under separate IDs and seeds. Not pilot data."""
    ids = {}
    for number, row in enumerate(plan(base)):
        new = dict(row, run_id=row["run_id"].replace("p4b1-pilot", "p4a2-rehearsal"))
        new["master_seed"] += REHEARSAL_SEED - 2026123000
        if row["swap_of"]:
            new["swap_of"] = ids[row["swap_of"]]["run_id"]
        ids[row["run_id"]] = new
        dest = folder / new["run_id"]
        dest.mkdir()
        details = run_pair(base, new, dest, "p4-a2-rehearsal")
        if new["swap_of"]:
            details["swap_minus_original_per_period"] = paired_deltas(
                folder / new["swap_of"], dest, new
            )
        with (dest / "metadata.json").open("x", encoding="utf-8") as file:
            write_json(file, details)


def audit_folder(folder, source, base):
    """Return (result rows, audited runs) for one attempt folder."""
    records, runs, reserved = [], {}, planned(base)
    paths = sorted(p for p in Path(folder).iterdir() if p.is_dir())
    if not paths:
        raise ValueError(f"No runs under {folder}")

    def add(name, check, **where):
        base_row = {
            **dict.fromkeys(FIELDS, ""),
            "kind": "check",
            "source": source,
            "check": name,
            "compared": check.compared,
            **where,
        }
        if not check.failed:
            gap = "<=1e-10" if check.compared else ""
            status = "pass" if check.compared else "not_run"
            reason = (
                ""
                if check.compared
                else "nothing to compare, or an earlier check failed"
            )
            records.append(
                {
                    **base_row,
                    "max_abs_difference": gap,
                    "status": status,
                    "reason": reason,
                }
            )
        for (phase, episode, step), reason in check.flags:
            records.append(
                {
                    **base_row,
                    "phase": phase,
                    "episode": episode,
                    "step": step,
                    "max_abs_difference": f"{check.worst:.3g}",
                    "status": "fail",
                    "reason": f"{reason} ({check.failed} failed in this check)",
                    "owner": OWNER[name],
                }
            )

    names = {p.name for p in paths}
    for run_id, status in expected_runs(Path(folder)).items():
        if status != "complete" or run_id not in names:
            broken = Check()
            found = status if run_id in names else "no folder"
            broken.same(found, "complete", "run status")
            add("complete", broken, run_id=run_id)
            paths = [p for p in paths if p.name != run_id]
    for path in paths:
        settings, rows, checks = audit_run(path, base, reserved)
        row_plan = settings["plan"]
        where = {k: row_plan[k] for k in ("run_id", "scenario", "pairing")}
        runs[row_plan["run_id"]] = {"plan": row_plan, "rows": rows}
        for name, check in checks.items():
            add(name, check, **where)
        if row_plan["swap_of"] in runs and not any(c.failed for c in checks.values()):
            first = runs[row_plan["swap_of"]]
            add("seat_swap", check_swap(first, runs[row_plan["run_id"]], path), **where)
    failing = {r["run_id"] for r in records if r["status"] == "fail"}
    static = [
        r
        for name, r in runs.items()
        if "no_inventory" in r["plan"]["scenario"] and name not in failing
    ]
    if static:
        check, z = check_static(static, base)
        add("static_payoff", check, scenario=static[0]["plan"]["scenario"])
        print(
            f"{source}: mean static payoff is {z:+.2f} standard errors from its table"
        )
    for run, kind, row in sampled(runs.values()):
        fb = row["feedback"]
        failed = run["plan"]["run_id"] in failing
        records.append(
            {
                **dict.fromkeys(FIELDS, ""),
                "kind": "sampled_step",
                "source": source,
                **{k: run["plan"][k] for k in ("run_id", "scenario", "pairing")},
                "check": kind,
                "phase": row["mode"],
                "episode": row["episode"],
                "step": row["step"],
                "inventories": " ".join(
                    str(fb["shared_state"]["inventories"][d]) for d in DEALERS
                ),
                "actions": " ".join(str(fb["joint_action"][d]) for d in DEALERS),
                "event": describe(row),
                "reward_0": round(row["dealers"]["dealer_0"]["reward"], 10),
                "reward_1": round(row["dealers"]["dealer_1"]["reward"], 10),
                "status": "see run checks" if failed else "pass",
            }
        )
    steps = sum(len(r["rows"]) for r in runs.values())
    print(f"{source}: {len(paths)} runs, {steps} joint steps")
    for key, count in sorted(sampled.counts.items()):
        print("  ", *key, count, sep=" | ")
    return records


def shared_checks(base):
    """Checks of saved evidence that do not depend on a pilot batch."""
    records = []
    for name, check in (
        ("benchmark_tables", check_tables(base)),
        ("q_trace", check_q_trace(base)),
    ):
        for (phase, episode, step), reason in check.flags or [(("", "", ""), "")]:
            records.append(
                {
                    **dict.fromkeys(FIELDS, ""),
                    "kind": "check",
                    "source": "saved tables",
                    "check": name,
                    "phase": phase,
                    "episode": episode,
                    "step": step,
                    "compared": check.compared,
                    "max_abs_difference": f"{check.worst:.3g}" if reason else "<=1e-10",
                    "status": "fail" if reason else "pass",
                    "reason": reason,
                    "owner": OWNER[name] if reason else "",
                }
            )
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pilot-logs", type=Path, help="One attempt folder from B")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/local/p4_a2/pilot_audit.csv"
    )
    args = parser.parse_args(argv)
    base = load_config(ROOT / "configs/base.json")
    if args.pilot_logs:
        records = audit_folder(args.pilot_logs, args.pilot_logs.name, base)
    else:
        records = []
        with tempfile.TemporaryDirectory() as scratch:
            archive, rehearsal = Path(scratch, "archive"), Path(scratch, "rehearsal")
            with ZipFile(ARCHIVE) as bundle:
                bundle.extractall(archive)
            rehearsal.mkdir()
            rehearse(base, rehearsal)
            records += audit_folder(archive, "P4-B1 preflight archive", base)
            records += audit_folder(rehearsal, "P4-A2 rehearsal", base)
    records += shared_checks(base)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    results = [r for r in records if r["kind"] == "check"]
    failed = [r for r in results if r["status"] != "pass"]
    for r in failed:
        print(r["status"].upper(), r["check"], r["run_id"], r["reason"], r["owner"])
    print(f"{len(results)} checks, {len(failed)} not passed. {args.output}")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())

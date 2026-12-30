"""P4-B1 short competitive checks on the common training and evaluation runner."""

import json
from collections import Counter
from statistics import fmean

from .agents.base import DEALERS
from .agents.q_learning import QLearningAgent
from .benchmarks import simulator_projection
from .checkpoint import open_journal
from .env import MarketEnvironment
from .runner import run_episodes
from .seeds import NAMESPACE, fingerprint

STATIC = "no_inventory_diagnostic"
INVENTORY = "inventory_smoke"
PAIRINGS = ("Q-Q", "Model-Q", "Model-Model")
PHASES = ("training", "frozen_evaluation")


def plan(base, *, preflight=False, q_only=False):
    """Independent rows plus one matched reversal of every mixed run."""
    if base["public_config"]["horizon"] != 50 or not base["approved_for_integration"]:
        raise ValueError("Expected the approved 50-period base")
    prefix = "preflight" if preflight else "pilot"
    for batch in range(1 if preflight else 3):
        for i, (scenario, env) in enumerate(
            [(STATIC, simulator_projection(base)), (INVENTORY, base)]
        ):
            horizon = env["public_config"]["horizon"]
            train, evaluate = 100 // horizon, 50 // horizon
            if preflight:
                train, evaluate = (4, 2) if i == 0 else (1, 1)
            for j, pairing in enumerate(PAIRINGS[:1] if q_only else PAIRINGS):
                run_id = f"p4b1-{prefix}-{batch}-{scenario}-{pairing}"
                seats = pairing.split("-")
                if batch % 2:
                    seats.reverse()
                row = dict(
                    run_id=run_id,
                    batch=batch,
                    scenario=scenario,
                    pairing=pairing,
                    dealer_0=seats[0],
                    dealer_1=seats[1],
                    master_seed=(2026122900 if preflight else 2026123000)
                    + 6 * batch
                    + 3 * i
                    + j,
                    swap_of="",
                    horizon=horizon,
                    training=train,
                    frozen_evaluation=evaluate,
                    exploration="high",
                    environment_sha256=fingerprint(env),
                )
                yield row
                if pairing == "Model-Q":
                    yield dict(
                        row,
                        run_id=run_id + "-swap",
                        swap_of=run_id,
                        dealer_0=seats[1],
                        dealer_1=seats[0],
                    )


def agents_for(row):
    options = dict(
        start=0.30,
        end=0.05,
        decay_decisions=max(1, row["training"] * row["horizon"] * 4 // 5),
        allow_unapproved_fixture=row["scenario"] == STATIC,
    )
    agents = {}
    for d in DEALERS:
        if row[d] == "Q":
            agents[d] = QLearningAgent(alpha=0.1, **options)
        elif row[d] == "Model":
            # P3-C2 is a separate delivery. Never replace a missing learner.
            from .agents.model_based import ModelBasedAgent

            agents[d] = ModelBasedAgent(K_fit=25, kappa=0.5, zeta=0.99, **options)
        else:
            raise ValueError("Unknown learner")
    return agents


def policies(agents):
    return {
        d: a.policy() if isinstance(a, QLearningAgent) else a.model_state()
        for d, a in agents.items()
    }


def fit_diagnostics(records):
    """Count refit events once, never the repeated status between refits."""
    updates = [step["q_update"] for step in records]
    if any(not u or "refit" not in u for u in updates):
        raise ValueError("Missing model update in training")
    fits = [u for u in updates if u["refit"]]
    rungs = Counter(u["fallback_rung"] for u in fits)
    if set(rungs) - {0, 2, 3} or any(
        (u["fit_status"] == "accepted") != (u["fallback_rung"] == 0) for u in fits
    ):
        raise ValueError("Inconsistent model refit status")
    return dict(
        refits=len(fits),
        accepted=rungs[0],
        reused=rungs[2],
        prior=rungs[3],
        no_accepted_fit=rungs[0] == 0,
        reasons=dict(Counter(u["fit_reason"] for u in fits)),
    )


def coverage(rows, d, offsets, model_training):
    records = [r["dealers"][d] for r in rows]
    states = {tuple(r["state"]) for r in records}
    actions = {(tuple(r["state"]), r["action_id"]) for r in records}
    groups = {(tuple(r["state"]), r["effective_id"]) for r in records}
    # A disabled side still has a nominal ID but offers no executable quote.
    quotes = [r["feedback"]["realized_quotes"][d] for r in rows]
    active = {}
    for side in ("bid", "ask"):
        counts = Counter(
            q[f"{side}_offset"] for q in quotes if q[f"{side}_price"] is not None
        )
        active[side] = {str(k): counts[k] for k in offsets}
    return dict(
        active_offsets=active,
        model_fits=fit_diagnostics(records) if model_training else None,
        periods=len(records),
        states=len(states),
        state_actions=len(actions),
        unvisited_ids_at_observed_states=9 * len(states) - len(actions),
        state_groups=len(groups),
        boundaries=sum(abs(r["state"][0]) == 2 for r in records),
        fills=sum(r["fill"] for r in records),
    )


def write_json(file, obj):
    json.dump(obj, file, allow_nan=False, sort_keys=True, separators=(",", ":"))
    file.write("\n")


def run_pair(base, row, directory, source):
    """One fresh attempt. Persist each phase independently, including restart state."""
    static = row["scenario"] == STATIC
    config = simulator_projection(base) if static else base
    if fingerprint(config) != row["environment_sha256"]:
        raise ValueError("Environment differs from the manifest")
    frozen = None
    stats = {}
    with (
        (directory / "raw.jsonl").open("x", encoding="utf-8") as raw,
        (directory / "summary.jsonl").open("x", encoding="utf-8") as summaries,
    ):
        for phase in PHASES:
            agents = agents_for(row)
            if phase == "training":
                settings = dict(
                    plan=row,
                    environment=config,
                    seed_namespace=NAMESPACE,
                    stream_id=row["swap_of"] or row["run_id"],
                    stream_owners=list(DEALERS[::-1] if row["swap_of"] else DEALERS),
                    policies={d: a.policy_settings() for d, a in agents.items()},
                )
                with (directory / "settings.json").open("x", encoding="utf-8") as file:
                    write_json(file, settings)
            periods = []
            path = directory / f"{phase}.sqlite"
            with open_journal(path, source=source, every=row["horizon"]) as journal:
                for rows, summary in run_episodes(
                    MarketEnvironment(allow_unapproved_fixture=static),
                    agents,
                    config,
                    run_id=row["run_id"],
                    master_seed=row["master_seed"],
                    episodes=row[phase],
                    journal=journal,
                    frozen=frozen,
                    static_source=base if static else None,
                    swap_of=row["swap_of"] or None,
                ):
                    for r in rows:
                        write_json(raw, r)
                    write_json(summaries, summary)
                    periods.extend(rows)
            if len(periods) != row[phase] * row["horizon"]:
                raise ValueError("Incomplete phase")
            stats[phase] = {
                d: coverage(
                    periods,
                    d,
                    config["public_config"]["offsets"],
                    phase == "training" and row[d] == "Model",
                )
                for d in DEALERS
            }
            if frozen is None:
                frozen = policies(agents)
                with (directory / "policies.json").open("x", encoding="utf-8") as file:
                    write_json(file, frozen)
            elif fingerprint(frozen) != fingerprint(policies(agents)) or any(
                r["dealers"][d]["exploration_flag"]
                or r["dealers"][d]["epsilon"] != 0
                or r["dealers"][d]["q_update"] is not None
                for r in periods
                for d in DEALERS
            ):
                raise ValueError("Evaluation changed a learner or explored")
    return dict(
        settings_sha256=fingerprint(settings),
        coverage=stats,
        checkpoints=[f"{p}.sqlite" for p in PHASES],
        frozen_verified=True,
    )


def paired_deltas(original_dir, swap_dir, row):
    """Check matched inputs, then compare outcomes by learner, never by seat."""

    def records(directory):
        with (directory / "raw.jsonl").open(encoding="utf-8") as file:
            return [json.loads(line) for line in file]

    def market_path(r):
        fb = r["feedback"]
        return (
            r["mode"],
            r["episode"],
            r["step"],
            fb["opportunity_occurred"],
            fb["order_side"],
            r["next_reference_price"],
        )

    original, swap = records(original_dir), records(swap_dir)
    for a, b in zip(original, swap, strict=True):
        if market_path(a) != market_path(b) or any(
            a["dealers"][d]["exploration_flag"]
            != b["dealers"][other]["exploration_flag"]
            for d, other in zip(DEALERS, DEALERS[::-1], strict=True)
        ):
            raise ValueError("Matched market or exploration streams diverged")
    differences = {}
    for phase in PHASES:
        pairs = [
            (a, b) for a, b in zip(original, swap, strict=True) if a["mode"] == phase
        ]
        if len(pairs) != row[phase] * row["horizon"]:
            raise ValueError("Incomplete swap comparison")
        differences[phase] = {
            row[d]: {
                key: fmean(
                    b["dealers"][d][key] - a["dealers"][other][key] for a, b in pairs
                )
                for key in ("profit", "reward", "fill")
            }
            for d, other in zip(DEALERS, DEALERS[::-1], strict=True)
        }
    return differences

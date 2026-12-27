"""P3-A1: run any A2 agent against fixed opponents and audit what it can see.

    python scripts/check_agent_integration.py --agent qd2.agents.baselines:FixedAgent
    python scripts/check_agent_integration.py --agent path/to/agent.py:MyAgent

Every run uses the unmodified MarketEnvironment and B's runner. The agent sits behind
a wrapper that checks each packet it receives against the allowlist saved in
fixtures/fixed_opponents.json. The oracle is built only after the rollouts finish, and
its values go to a separate file. They are never passed to an agent.
"""

import argparse
import importlib
import importlib.util
import json
import math
import platform
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import FunctionType, MethodType, ModuleType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.agents.base import DEALERS  # noqa: E402
from qd2.agents.baselines import FixedAgent, RandomLegalAgent  # noqa: E402
from qd2.env import MarketEnvironment, load_config  # noqa: E402
from qd2.oracle import Oracle  # noqa: E402
from qd2.runner import run_episodes  # noqa: E402
from qd2.seeds import fingerprint  # noqa: E402

FIXTURE = ROOT / "fixtures/fixed_opponents.json"
POLICIES = {"FixedAgent": FixedAgent, "RandomLegalAgent": RandomLegalAgent}
DIAGNOSTIC_MODULES = {"qd2.env", "qd2.oracle", "qd2.planning"}
DIAGNOSTIC_KEYS = {
    "simulator_private",
    "simulator_truth",
    "conditional_choice_probabilities",
    "audit_only",
}
RESET_ARGUMENTS = {"dealer_id", "public_config", "seed_bundle", "mode", "checkpoint"}


class InformationLeak(ValueError):
    """An agent received, or holds, something outside the A2 learner contract."""


def load_fixture(path=FIXTURE):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_agent(spec):
    """Resolve ``package.module:Class`` or ``path/to/file.py:Class``."""
    source, _, name = spec.rpartition(":")
    if not source:
        raise ValueError("Expected module:Class or file.py:Class")
    if source.endswith(".py"):
        path = Path(source).resolve()
        module_name = f"p3a1_agent_{path.stem}"
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(source)
    return getattr(module, name)


def make_opponent(spec):
    return POLICIES[spec["policy"]](**spec["arguments"])


def seats(seat):
    """Learner seat 0 or 1 -> (learner dealer ID, opponent dealer ID)."""
    return DEALERS[seat], DEALERS[1 - seat]


def scenario_config(base, scenario, seat):
    """Change only starting inventories and, for the last-step case, the horizon."""
    config = deepcopy(base)
    learner, opponent = seats(seat)
    start = scenario["initial_state"]
    config["initial_state"] = {
        "reference_price": start["reference_price"],
        "cash": dict.fromkeys(DEALERS, 0),
        "inventories": {
            learner: start["learner_inventory"],
            opponent: start["opponent_inventory"],
        },
    }
    config["public_config"]["horizon"] = start["time_remaining"]
    config["config_id"] = f"p3-a1-{scenario['id']}-seat{seat}"
    config["status"] = "integration_diagnostic_only"
    return config


def expected_first_observation(scenario, seat):
    """Built from the saved fixture alone, without calling environment code."""
    start, expected = scenario["initial_state"], scenario["expected"]
    return {
        "dealer_id": DEALERS[seat],
        "q_self_inventory": start["learner_inventory"],
        "q_opponent_inventory": start["opponent_inventory"],
        "time_remaining": start["time_remaining"],
        "reference_price": start["reference_price"],
        "side_mask": expected["learner_side_mask"],
        "legal_action_ids": expected["legal_action_ids"],
    }


def field_paths(packet, prefix=""):
    """Every nested key, e.g. ``feedback.joint_action.dealer_1``."""
    paths = set()
    for key, value in packet.items():
        path = f"{prefix}{key}"
        paths.add(path)
        if isinstance(value, dict):
            paths |= field_paths(value, f"{path}.")
    return paths


class AuditedAgent:
    """Check every packet, then forward it unchanged to the agent under test."""

    def __init__(self, agent, packets, *, assume_greedy=False):
        self._agent = agent
        self._allowed = {name: set(paths) for name, paths in packets.items()}
        self._assume_greedy = assume_greedy
        self.first_observation = None
        self.seen = {}

    def _check(self, call, name, packet):
        paths = field_paths(packet)
        if paths != self._allowed[name]:
            extra = sorted(paths - self._allowed[name])
            missing = sorted(self._allowed[name] - paths)
            raise InformationLeak(
                f"{call} {name}: unexpected fields {extra}, missing fields {missing}"
            )
        self.seen.setdefault(f"{call}.{name}", set()).update(paths)

    def reset(self, **arguments):
        if set(arguments) != RESET_ARGUMENTS or arguments["checkpoint"] is not None:
            raise InformationLeak("reset received arguments outside the A2 contract")
        self._check("reset", "public_config", arguments["public_config"])
        self._check("reset", "seed_bundle", arguments["seed_bundle"])
        self._agent.reset(**arguments)

    def act(self, observation):
        self._check("act", "observation", observation)
        if self.first_observation is None:
            self.first_observation = deepcopy(observation)
        return self._agent.act(observation)

    def update(self, observation, action_id, result):
        self._check("update", "observation", observation)
        self._check("update", "result", result)
        self._agent.update(observation, action_id, result)

    @property
    def last_exploration(self):
        if hasattr(self._agent, "last_exploration"):
            return self._agent.last_exploration
        if self._assume_greedy:
            return False
        # Not AttributeError: this message must reach the agent's owner.
        raise TypeError(
            "The runner logs agent.last_exploration after act(). Set it to a bool, or "
            "pass --assume-greedy if this agent never explores"
        )

    def __getattr__(self, name):
        # Optional fields the runner logs when an agent provides them.
        if name in ("last_epsilon", "last_update"):
            return getattr(self._agent, name)
        raise AttributeError(name)


def _diagnostic_source(value):
    if isinstance(value, ModuleType):
        name = value.__name__
    elif isinstance(value, (type, FunctionType, MethodType)):
        name = value.__module__
    else:
        name = type(value).__module__
    return name if name in DIAGNOSTIC_MODULES else None


def held_diagnostics(agent):
    """List diagnostic objects reachable from an agent or its module's names.

    This catches accidental integration mistakes. It is not a sandbox: Python code
    that sets out to hide an import or read a file can still do so.
    """
    found, visited = [], set()
    stack = [("agent", agent)]
    for cls in type(agent).__mro__:
        module = sys.modules.get(cls.__module__)
        if module is not None and cls is not object:
            stack += [
                (f"{cls.__module__}.{name}", value)
                for name, value in vars(module).items()
                if _diagnostic_source(value)
            ]
    while stack:
        path, value = stack.pop()
        if id(value) in visited:
            continue
        visited.add(id(value))
        source = _diagnostic_source(value)
        if source:
            found.append(f"{path} comes from {source}")
            continue
        if isinstance(value, dict):
            found += [f"{path}[{k!r}]" for k in DIAGNOSTIC_KEYS if k in value]
            stack += [(f"{path}[{k!r}]", v) for k, v in value.items()]
        elif isinstance(value, (list, tuple, set, frozenset)):
            stack += [(f"{path}[{i}]", v) for i, v in enumerate(value)]
        elif isinstance(value, MethodType):
            stack.append((f"{path}.__self__", value.__self__))
        elif isinstance(value, FunctionType):
            for cell in value.__closure__ or ():
                try:
                    stack.append((f"{path}.<closure>", cell.cell_contents))
                except ValueError:  # Empty cell.
                    pass
        elif not isinstance(value, (ModuleType, type)):
            attributes = dict(getattr(value, "__dict__", {}))
            for cls in type(value).__mro__:
                slots = cls.__dict__.get("__slots__", ())
                for name in (slots,) if isinstance(slots, str) else slots:
                    if hasattr(value, name):
                        attributes[name] = getattr(value, name)
            stack += [(f"{path}.{name}", v) for name, v in attributes.items()]
    return sorted(set(found))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def check_rows(rows, opponent_id, opponent_spec):
    """Recheck masks and the opponent's policy from the exported rows only."""
    for row in rows:
        feedback = row["feedback"]
        for dealer in DEALERS:
            q = feedback["shared_state"]["inventories"][dealer]
            mask, quote = (
                feedback["action_masks"][dealer],
                feedback["realized_quotes"][dealer],
            )
            _require(mask == {"bid": q < 2, "ask": q > -2}, "Mask ignores inventory")
            for side in ("bid", "ask"):
                _require(
                    (quote[f"{side}_price"] is None) == (not mask[side]),
                    "A disabled side has an executable price",
                )
            if feedback["outcome"] == dealer:
                side = "ask" if feedback["order_side"] == "buy" else "bid"
                _require(mask[side], "A dealer traded on a disabled side")
            _require(
                abs(row["dealers"][dealer]["q_after_execution"]) <= 2,
                "Inventory left [-2, 2]",
            )
        action = feedback["joint_action"][opponent_id]
        _require(action in opponent_spec["action_ids"], "Opponent left its policy")
        q = feedback["shared_state"]["inventories"][opponent_id]
        if abs(q) == 2:
            quote = feedback["realized_quotes"][opponent_id]
            for side, offsets in opponent_spec["boundary_offsets"][f"{q:+d}"].items():
                active = quote[f"{side}_price"] is not None
                _require(active == bool(offsets), "Opponent quoted a disabled side")
                _require(
                    not active or quote[f"{side}_offset"] in offsets,
                    "Unexpected opponent quote at a boundary",
                )


def run_case(
    fixture, base, factory, scenario, name, seat, *, episodes=1, assume_greedy=False
):
    """Return (rows, summaries, packet fields seen) for one scenario and opponent."""
    spec = fixture["opponents"][name]
    learner_id, opponent_id = seats(seat)
    config = scenario_config(base, scenario, seat)
    learner = factory()
    audited = AuditedAgent(
        learner, fixture["learner_packets"], assume_greedy=assume_greedy
    )
    opponent = make_opponent(spec)
    settings = opponent.policy_settings()
    header = {"scenario": scenario["id"], "opponent": name, "learner_id": learner_id}
    rows, summaries = [], []
    for episode_rows, summary in run_episodes(
        MarketEnvironment(),
        {learner_id: audited, opponent_id: opponent},
        config,
        run_id=scenario["run_id"],
        master_seed=scenario["master_seed"],
        episodes=episodes,
    ):
        rows += [{**header, **row} for row in episode_rows]
        summaries.append({**header, **summary})
    _require(
        audited.first_observation == expected_first_observation(scenario, seat),
        "First observation differs from the fixture",
    )
    first = rows[0]["feedback"]
    _require(
        first["action_masks"][opponent_id]
        == scenario["expected"]["opponent_side_mask"],
        "Opponent mask differs from the fixture",
    )
    event = scenario["expected"]["first_event"]
    if event is not None:
        _require(
            all(first[key] == value for key, value in event.items()),
            f"Saved seed no longer produces {event}",
        )
    check_rows(rows, opponent_id, spec)
    _require(opponent.policy_settings() == settings, "Opponent policy changed")
    leaks = held_diagnostics(learner)
    if leaks:
        raise InformationLeak("Agent holds diagnostic data: " + "; ".join(leaks))
    return rows, summaries, audited.seen


def oracle_config(base, config):
    """The run's rules and true law without its starting state or labels.

    The oracle covers every state, so scenarios with equal rules share one solve.
    """
    return {**base, **{k: config[k] for k in ("public_config", "simulator_private")}}


def check_oracle(oracle, config, opponent):
    """P2-C3 leaves matching the config and opponent to the caller."""
    solved = oracle.metadata()
    _require(
        solved["config_sha256"] == fingerprint(config),
        "Oracle was solved for a different configuration",
    )
    _require(solved["opponent"] == opponent, "Oracle was solved for another opponent")


def oracle_reference(rows, oracle):
    """Best-response values for the learner's visited states, after the run."""
    records = []
    for row in rows:
        state = row["dealers"][row["learner_id"]]
        key, action = tuple(state["state"]), state["action_id"]
        values, best = oracle.q_values(*key), oracle.value(*key)
        records.append(
            {
                **{
                    k: row[k]
                    for k in ("scenario", "opponent", "learner_id", "episode", "step")
                },
                "state": list(key),
                "action_id": action,
                "oracle_value": best,
                "oracle_action_id": oracle.action(*key),
                "optimal_ids": oracle.optimal_actions(*key),
                "oracle_q_values": values,
                "action_gap": best - values[action],
            }
        )
    return records


def revision():
    try:
        commands = (
            ["git", "rev-parse", "HEAD"],
            ["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
        )
        head, dirty = (
            subprocess.check_output(
                c, cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
            for c in commands
        )
        return head + ("+uncommitted" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def write_lines(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agent", default="qd2.agents.baselines:RandomLegalAgent")
    parser.add_argument(
        "--agent-kwargs", type=json.loads, default={}, help="JSON constructor arguments"
    )
    parser.add_argument("--scenario", action="append", help="Repeat to select several")
    parser.add_argument("--opponent", action="append", help="Repeat to select several")
    parser.add_argument("--seat", choices=("0", "1", "both"), default="both")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--assume-greedy",
        action="store_true",
        help="Log exploration as false for an agent without last_exploration",
    )
    parser.add_argument("--output", type=Path, help="New directory for the exports")
    args = parser.parse_args(argv)

    fixture = load_fixture()
    scenarios = {s["id"]: s for s in fixture["scenarios"]}
    chosen = args.scenario or list(scenarios)
    opponents = args.opponent or list(fixture["opponents"])
    if not set(chosen) <= set(scenarios):
        parser.error(f"Choose scenarios from {list(scenarios)}")
    if not set(opponents) <= set(fixture["opponents"]):
        parser.error(f"Choose opponents from {list(fixture['opponents'])}")
    if args.episodes < 1:
        parser.error("Use at least one episode")
    cls = load_agent(args.agent)
    output = args.output or ROOT / "results/agent_integration" / cls.__name__
    if output.exists():
        parser.error(f"{output} exists; choose a new --output directory")
    base = load_config(ROOT / fixture["base_config"])

    raw, summaries, seen, failures = [], [], {}, []
    for scenario_id in chosen:
        for name in opponents:
            for seat in (0, 1) if args.seat == "both" else (int(args.seat),):
                label = f"{scenario_id} vs {name}, learner {DEALERS[seat]}"
                try:
                    rows, totals, fields = run_case(
                        fixture,
                        base,
                        lambda: cls(**args.agent_kwargs),
                        scenarios[scenario_id],
                        name,
                        seat,
                        episodes=args.episodes,
                        assume_greedy=args.assume_greedy,
                    )
                except Exception as error:  # Report every case to the agent's owner.
                    failures.append(
                        {"case": label, "error": f"{type(error).__name__}: {error}"}
                    )
                    print(f"FAIL {label}: {failures[-1]['error']}")
                    continue
                raw += rows
                summaries += totals
                for call, paths in fields.items():
                    seen.setdefault(call, set()).update(paths)
                print(f"PASS {label}")

    # Rollouts are over, so no agent can receive anything computed below.
    case = ("scenario", "opponent", "learner_id", "episode")
    episodes = {}
    for row in raw:
        episodes.setdefault(tuple(row[k] for k in case), []).append(row)
    oracles, reference = {}, []
    for total in summaries:
        scenario, name = scenarios[total["scenario"]], total["opponent"]
        key = (scenario["initial_state"]["time_remaining"], name)
        seat = DEALERS.index(total["learner_id"])
        config = oracle_config(base, scenario_config(base, scenario, seat))
        opponent = fixture["opponents"][name]["oracle_opponent"]
        if key not in oracles:
            oracles[key] = Oracle(config, opponent=opponent)
        check_oracle(oracles[key], config, opponent)
        rows = episodes[tuple(total[k] for k in case)]
        records = oracle_reference(rows, oracles[key])
        gamma = base["public_config"]["gamma"]
        total["oracle"] = {
            "start_value": records[0]["oracle_value"],
            "discounted_action_gap": math.fsum(
                gamma ** r["step"] * r["action_gap"] for r in records
            ),
        }
        reference += records

    output.mkdir(parents=True)
    write_lines(output / "raw_transitions.jsonl", raw)
    write_lines(output / "oracle_reference.jsonl", reference)
    write_lines(output / "summary.jsonl", summaries)
    metadata = {
        "task": "P3-A1",
        "fixture_version": fixture["fixture_version"],
        "fixture_sha256": fingerprint(fixture),
        "base_config_sha256": fingerprint(base),
        "source_revision": revision(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "agent": args.agent,
        "agent_kwargs": args.agent_kwargs,
        "assume_greedy": args.assume_greedy,
        "episodes_per_case": args.episodes,
        "completed_cases": len(summaries) // args.episodes,
        "failures": failures,
        "fields_received": {k: sorted(v) for k, v in sorted(seen.items())},
        "oracle_label": Oracle.label,
        "oracles": [oracle.metadata() for oracle in oracles.values()],
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{metadata['completed_cases']} passed, {len(failures)} failed: {output}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

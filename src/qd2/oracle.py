"""P2-C3 oracle interface: a known-model benchmark with cached transitions.

**Extra-information diagnostic, not a fair learning opponent.** The oracle reads
``simulator_private`` (the true execution law) and plans against a known, fixed
opponent policy. Use it to measure how far a learner is from the best response
to that opponent. Never let a learning agent read its values.

    from qd2.oracle import Oracle
    oracle = Oracle.from_config("configs/debug.json", opponent=4)
    oracle.value(q_self=0, q_opp=0, time_remaining=3)       # V_3(0, 0)
    oracle.action(0, 0, 3)                                  # greedy id
    oracle.q_values(0, 0, 3)                                # nine Q values
    oracle.action_for(observation)                          # A2 observation dict
    oracle.as_agent()                                       # agent for B's runner

Caching. Against a time-invariant opponent (``"uniform"``, a fixed id, or a
fixed nine-entry distribution) the one-step law depends on time only through
whether this is the last decision, where the reward includes liquidation. The
cache key is therefore ``(q_self, q_opp, action_id, is_last_step)``; each entry
holds the next-inventory distribution and the expected reward. A callable
opponent may depend on time, so its key adds ``time_remaining`` and there is
nothing to reuse across layers. Values agree with ``qd2.planning.solve``
(uncached reference) to 1e-12.
"""

import json
import time
from pathlib import Path

from .agents.baselines import AgentRuntime
from .planning import (
    ACTION_IDS,
    KnownModel,
    marginal_transitions,
    normalize_opponent,
    side_mask,
)
from .seeds import fingerprint

ORACLE_VERSION = "p2-c3-oracle-v1"
LABEL = "extra_information_diagnostic"


def _load(config):
    if isinstance(config, dict):
        return config, None
    path = Path(config)
    return json.loads(path.read_text(encoding="utf-8")), path.as_posix()


def build_transitions(model, opponent_spec):
    """Group by successor and store (successor, mass, probability-weighted reward)."""
    opponent = normalize_opponent(opponent_spec)
    time_varying = callable(opponent_spec)
    table = {}
    states = [(i, j) for i in model.inventories() for j in model.inventories()]
    layers = range(1, model.horizon + 1) if time_varying else (1, 2)
    for h in layers:
        if h > model.horizon:
            continue
        for i, j in states:
            for a in ACTION_IDS:
                key = (i, j, a, h) if time_varying else (i, j, a, h == 1)
                rows = marginal_transitions(model, i, j, h, a, opponent)
                table[key] = tuple(
                    (nxt, p, reward) for nxt, (p, reward) in sorted(rows.items())
                )
    return table, time_varying


def solve_cached(envelope, opponent_spec=4):
    """Backward induction using the cached table. Returns the solution and timings."""
    t0 = time.perf_counter()
    model = KnownModel(envelope)
    table, time_varying = build_transitions(model, opponent_spec)
    t1 = time.perf_counter()
    states = [(i, j) for i in model.inventories() for j in model.inventories()]
    V = {0: dict.fromkeys(states, 0.0)}
    Q, policy, ties = {}, {}, {}
    g = model.gamma
    for h in range(1, model.horizon + 1):
        Vp = V[h - 1]
        Vh, Qh, Ph, Th = {}, {}, {}, {}
        for s in states:
            row = []
            for a in ACTION_IDS:
                key = (*s, a, h) if time_varying else (*s, a, h == 1)
                row.append(sum(r + g * p * Vp[n] for n, p, r in table[key]))
            best = max(row)
            Qh[s], Vh[s] = row, best
            Th[s] = [a for a, v in enumerate(row) if abs(v - best) <= 1e-12]
            Ph[s] = Th[s][0]
        V[h], Q[h], policy[h], ties[h] = Vh, Qh, Ph, Th
    t2 = time.perf_counter()
    timings = {
        "transition_seconds": t1 - t0,
        "backward_seconds": t2 - t1,
        "solve_seconds": t2 - t0,
        "cache_entries": len(table),
        "cached_branch_rows": sum(len(v) for v in table.values()),
    }
    result = {"V": V, "Q": Q, "policy": policy, "ties": ties, "model": model}
    return result, timings


class Oracle:
    """Value, action and Q-value lookups for one config and one fixed opponent."""

    label = LABEL

    def __init__(self, envelope, opponent=4, config_path=None):
        self.config_path = config_path
        self.config_sha256 = fingerprint(envelope)
        self.public_sha256 = fingerprint(envelope["public_config"])
        if not callable(opponent) and not isinstance(opponent, (str, int)):
            # Freeze a supplied distribution so later caller edits cannot relabel it.
            try:
                opponent = tuple(map(float, opponent))
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    "Expected a fixed action, distribution or policy"
                ) from exc
        self.opponent = opponent
        self.result, self.timings = solve_cached(envelope, opponent)
        self.model = self.result["model"]

    @classmethod
    def from_config(cls, config, opponent=4):
        envelope, path = _load(config)
        return cls(envelope, opponent, path)

    def _check(self, q_self, q_opp, time_remaining):
        if any(type(x) is not int for x in (q_self, q_opp, time_remaining)):
            raise ValueError("Inventory and time_remaining must be integers")
        low, high = self.model.bounds
        if not (low <= q_self <= high and low <= q_opp <= high):
            raise ValueError(f"Inventory ({q_self}, {q_opp}) outside {low}..{high}")
        if not 1 <= time_remaining <= self.model.horizon:
            raise ValueError(
                f"time_remaining {time_remaining} outside 1..{self.model.horizon}"
            )
        return (q_self, q_opp)

    def value(self, q_self, q_opp, time_remaining):
        """V_h(q_self, q_opp): best expected discounted penalized return."""
        s = self._check(q_self, q_opp, time_remaining)
        return self.result["V"][time_remaining][s]

    def q_values(self, q_self, q_opp, time_remaining):
        """Nine action values, indexed by action id."""
        s = self._check(q_self, q_opp, time_remaining)
        return list(self.result["Q"][time_remaining][s])

    def action(self, q_self, q_opp, time_remaining):
        """Smallest id within 1e-12 of the maximum."""
        s = self._check(q_self, q_opp, time_remaining)
        return self.result["policy"][time_remaining][s]

    def optimal_actions(self, q_self, q_opp, time_remaining):
        """Every id within 1e-12 of the best value (boundary aliases tie)."""
        s = self._check(q_self, q_opp, time_remaining)
        return list(self.result["ties"][time_remaining][s])

    def action_for(self, observation):
        """Greedy id for an A2 observation dict (as passed to agents)."""
        return self.action(
            observation["q_self_inventory"],
            observation["q_opponent_inventory"],
            observation["time_remaining"],
        )

    def as_agent(self):
        """An agent for B's runner that plays the oracle's greedy table."""
        return OracleAgent(self)

    def metadata(self):
        opponent = self.opponent
        if callable(opponent):
            opponent = "callable"
        elif isinstance(opponent, tuple):
            opponent = list(opponent)
        return {
            "version": ORACLE_VERSION,
            "label": LABEL,
            "config_path": self.config_path,
            "config_sha256": self.config_sha256,
            "opponent": opponent,
            "horizon": self.model.horizon,
            "inventory_bounds": list(self.model.bounds),
            "gamma": self.model.gamma,
            "tie_rule": "smallest id among values within 1e-12 of the maximum",
        }

    def export(self, path):
        """Write a versioned JSON table of every state's value, policy and Q."""
        rows = []
        for h in range(1, self.model.horizon + 1):
            for (i, j), q_row in sorted(self.result["Q"][h].items()):
                mask = side_mask(i, self.model.bounds)
                rows.append(
                    {
                        "time_remaining": h,
                        "q_self": i,
                        "q_opp": j,
                        "value": round(self.result["V"][h][(i, j)], 12),
                        "action_id": self.result["policy"][h][(i, j)],
                        "optimal_ids": self.result["ties"][h][(i, j)],
                        "bid_enabled": mask["bid"],
                        "ask_enabled": mask["ask"],
                        "q_values": [round(v, 12) for v in q_row],
                    }
                )
        payload = {**self.metadata(), "states": rows}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        return path


class OracleAgent(AgentRuntime):
    """Plays the oracle's greedy table. Diagnostic only; it never learns."""

    def __init__(self, oracle):
        super().__init__()
        self.oracle = oracle

    def reset(self, *, dealer_id, public_config, seed_bundle, mode, checkpoint=None):
        self._ready = False
        if fingerprint(public_config) != self.oracle.public_sha256:
            raise ValueError(
                "Public settings differ from the solved oracle configuration"
            )
        super().reset(
            dealer_id=dealer_id,
            public_config=public_config,
            seed_bundle=seed_bundle,
            mode=mode,
            checkpoint=checkpoint,
        )

    def policy_settings(self):
        settings = {"class": type(self).__name__, **self.oracle.metadata()}
        if callable(self.oracle.opponent):
            # A generic "callable" label alone cannot identify a saved policy.
            settings["policy_sha256"] = fingerprint(
                [
                    (h, state, action)
                    for h, layer in self.oracle.result["policy"].items()
                    for state, action in sorted(layer.items())
                ]
            )
        return settings

    def act(self, observation):
        ids = self._legal(observation)
        self.last_exploration = False
        action = self.oracle.action_for(observation)
        if action not in ids:
            raise ValueError("Oracle chose an illegal id")
        return action

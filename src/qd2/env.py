"""P2-A1 market simulator implementing A2 and the versioned A3 accounting rules.

Learners receive only reset observations and the six-field step result. Config
truth, cash ledgers, forced outcomes and transition enumeration are diagnostic
interfaces for the runner/reviewer, not learner inputs.
"""

import copy
import json
import math
from collections.abc import Mapping
from pathlib import Path
from random import Random

from .agents.base import DEALERS
from .seeds import ENVIRONMENT, fingerprint

PUBLIC_FIELDS = {
    "contract_version",
    "approved_for_integration",
    "offsets",
    "offset_units",
    "inventory_bounds",
    "horizon",
    "gamma",
    "fee",
    "inventory_penalty",
    "liquidation_rule",
    "liquidation_cost",
    "mask_policy_version",
}
EVENT_FIELDS = {"opportunity_occurred", "order_side", "outcome", "price_increment"}
RNG_IMPLEMENTATION = (
    "CPython random.Random MT19937; one random() per named stream per sampled step"
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    _require(
        type(value) in (int, float) and math.isfinite(value), "Expected finite number"
    )
    return value


def _state(state, horizon):
    _require(
        isinstance(state, Mapping)
        and set(state) == {"reference_price", "cash", "inventories", "time_remaining"},
        "Expected complete audit state",
    )
    _finite(state["reference_price"])
    h = state["time_remaining"]
    _require(type(h) is int and 0 <= h <= horizon, "Invalid time remaining")
    for name in ("cash", "inventories"):
        _require(
            isinstance(state[name], Mapping) and set(state[name]) == set(DEALERS),
            "Invalid dealer map",
        )
    for d in DEALERS:
        _finite(state["cash"][d])
        q = state["inventories"][d]
        _require(type(q) is int and -2 <= q <= 2, "Inventory outside [-2, 2]")
    return copy.deepcopy(dict(state))


def load_config(source):
    """Load a path or mapping; validate required settings without inventing defaults."""
    try:
        config = (
            json.loads(Path(source).read_text(encoding="utf-8"))
            if isinstance(source, (str, Path))
            else copy.deepcopy(source)
        )
        _require(isinstance(config, Mapping), "Expected configuration object")
        p, truth = config["public_config"], config["simulator_private"]
        _require(
            isinstance(p, Mapping) and isinstance(truth, Mapping),
            "Expected public/private config objects",
        )
        _require(
            type(config["schema_version"]) is int
            and config["schema_version"] == 1
            and config["rules_version"] == "p1-a3-accounting-v1",
            "Unsupported configuration/rules version",
        )
        _require(set(p) == PUBLIC_FIELDS, "Expected exact A2 PublicConfig fields")
        _require(p["contract_version"] == "1.0.0-draft.1", "Unsupported contract")
        _require(
            p["mask_policy_version"] == "side-disable-nine-ids-draft.1",
            "Unsupported mask policy",
        )
        _require(
            p["liquidation_rule"] == "negative_cost_times_absolute_inventory",
            "Unsupported liquidation convention",
        )
        _require(
            p["offset_units"] == "currency_per_asset_unit", "Unsupported offset units"
        )
        _require(
            p["inventory_bounds"] == [-2, 2]
            and all(type(q) is int for q in p["inventory_bounds"]),
            "Unsupported inventory bounds",
        )
        _require(type(p["horizon"]) is int and p["horizon"] > 0, "Invalid horizon")
        offsets = p["offsets"]
        _require(
            len(offsets) == 3
            and all(_finite(x) > 0 for x in offsets)
            and offsets[0] < offsets[1] < offsets[2],
            "Expected three increasing positive offsets",
        )
        _require(0 <= _finite(p["gamma"]) <= 1, "Invalid gamma")
        for name in ("fee", "inventory_penalty", "liquidation_cost"):
            _require(_finite(p[name]) >= 0, "Negative cost")
        _require(
            type(config["approved_for_integration"]) is bool
            and type(p["approved_for_integration"]) is bool
            and config["approved_for_integration"] is p["approved_for_integration"],
            "Approval flags must agree",
        )
        for name in ("arrival_probability", "customer_buy_probability"):
            _require(0 <= _finite(truth[name]) <= 1, "Invalid probability")
        _finite(truth["fill_intercept"])
        _require(
            _finite(truth["fill_sensitivity"]) > 0
            and _finite(truth["outside_weight"]) == 1,
            "Invalid fill law",
        )
        _require(
            truth["choice_model"] == "masked_mnl_with_outside_option",
            "Unsupported choice model",
        )
        _require(
            truth["price_move_timing"] == "after_execution_before_reward"
            and truth["price_move_independent_of_order_event"] is True,
            "Unsupported price timing/dependence",
        )
        moves, probabilities = (
            truth["price_increments"],
            truth["price_increment_probabilities"],
        )
        _require(
            len(moves) == len(probabilities) > 0 and len(set(moves)) == len(moves),
            "Invalid price distribution",
        )
        for value in moves:
            _finite(value)
        _require(
            all(_finite(v) >= 0 for v in probabilities)
            and math.isclose(math.fsum(probabilities), 1, rel_tol=0, abs_tol=1e-12),
            "Price probabilities must sum to one",
        )
        _require(
            abs(math.fsum(x * p for x, p in zip(moves, probabilities))) <= 1e-12,
            "Expected zero-mean price increments",
        )
        _require(
            set(config["initial_state"]) == {"reference_price", "cash", "inventories"},
            "Invalid initial-state fields",
        )
        _state(config["initial_state"] | {"time_remaining": p["horizon"]}, p["horizon"])
        _require(
            config["execution_mode"]
            in ("stochastic_candidate", "deterministic_fixture_replay"),
            "Unsupported execution mode",
        )
        if config["execution_mode"] == "deterministic_fixture_replay":
            _require(
                len(config["debug_replay"]) == p["horizon"],
                "Replay length must equal horizon",
            )
            # Validate the whole forced episode before accepting reset.
            state = config["initial_state"] | {"time_remaining": p["horizon"]}
            for row in config["debug_replay"]:
                _require(
                    set(row) == EVENT_FIELDS | {"joint_action"}, "Invalid replay row"
                )
                quotes = _quotes(config, state, row["joint_action"])
                event = {k: row[k] for k in EVENT_FIELDS}
                _validate_event(config, state, row["joint_action"], event)
                _, audit, state = _apply(
                    config, state, row["joint_action"], event, quotes
                )
        return config
    except (KeyError, TypeError, OverflowError, OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid environment configuration: {exc}") from exc


def _mask(q, h):
    return {"bid": h > 0 and q < 2, "ask": h > 0 and q > -2}


def _observations(state):
    inv, h, price = (
        state["inventories"],
        state["time_remaining"],
        state["reference_price"],
    )
    return {
        d: {
            "dealer_id": d,
            "q_self_inventory": inv[d],
            "q_opponent_inventory": inv[DEALERS[1 - i]],
            "time_remaining": h,
            "reference_price": price,
            "side_mask": _mask(inv[d], h),
            "legal_action_ids": list(range(9)) if h else [],
        }
        for i, d in enumerate(DEALERS)
    }


def _quotes(config, state, actions):
    _require(
        isinstance(actions, Mapping) and set(actions) == set(DEALERS),
        "Joint action must name both dealers",
    )
    _require(state["time_remaining"] > 0, "No action at terminal")
    offsets, price = config["public_config"]["offsets"], state["reference_price"]
    result = {}
    for d in DEALERS:
        a = actions[d]
        _require(type(a) is int and 0 <= a <= 8, "Illegal action ID")
        bid, ask = offsets[a // 3], offsets[a % 3]
        mask = _mask(state["inventories"][d], state["time_remaining"])
        result[d] = {
            "bid_offset": bid,
            "ask_offset": ask,
            "bid_price": _finite(price - bid) if mask["bid"] else None,
            "ask_price": _finite(price + ask) if mask["ask"] else None,
        }
    return result


def _choice(config, quotes):
    truth, result = config["simulator_private"], {}
    for side, quote_side in (("buy", "ask"), ("sell", "bid")):
        # Outside log-weight is zero. Center logits to avoid exp overflow.
        logits = {"no_trade": 0.0}
        for d in DEALERS:
            if quotes[d][quote_side + "_price"] is not None:
                logits[d] = _finite(
                    truth["fill_intercept"]
                    - truth["fill_sensitivity"] * quotes[d][quote_side + "_offset"]
                )
        shift = max(logits.values())
        weights = {k: math.exp(v - shift) for k, v in logits.items()}
        total = math.fsum(weights.values())
        result[side] = {k: weights.get(k, 0.0) / total for k in (*DEALERS, "no_trade")}
    return result


def _events(config, quotes):
    """Preserve no arrival and outside rejection as distinct events."""
    truth = config["simulator_private"]
    p, buy = truth["arrival_probability"], truth["customer_buy_probability"]
    rows = [
        (1 - p, {"opportunity_occurred": False, "order_side": None, "outcome": None})
    ]
    for side, share in (("buy", buy), ("sell", 1 - buy)):
        for outcome, probability in _choice(config, quotes)[side].items():
            rows.append(
                (
                    p * share * probability,
                    {
                        "opportunity_occurred": True,
                        "order_side": side,
                        "outcome": outcome,
                    },
                )
            )
    return [(p, event) for p, event in rows if p > 0]


def _validate_event(config, state, actions, event):
    _require(
        isinstance(event, Mapping) and set(event) == EVENT_FIELDS,
        "Invalid forced event fields",
    )
    _require(type(event["opportunity_occurred"]) is bool, "Arrival must be boolean")
    _finite(event["price_increment"])
    quotes = _quotes(config, state, actions)
    market = {k: event[k] for k in EVENT_FIELDS if k != "price_increment"}
    _require(
        any(market == e for _, e in _events(config, quotes)),
        "Forced event has zero probability or a masked winner",
    )
    truth = config["simulator_private"]
    _require(
        any(
            event["price_increment"] == move and p > 0
            for move, p in zip(
                truth["price_increments"], truth["price_increment_probabilities"]
            )
        ),
        "Forced price move outside support",
    )


def _apply(config, before, actions, event, quotes):
    """Direct ledger; independent of scripts/check_accounting_fixtures.py."""
    public = config["public_config"]
    h, price = before["time_remaining"], before["reference_price"]
    next_price, terminal = _finite(price + event["price_increment"]), h == 1
    ledger = {}
    winner, side = event["outcome"], event["order_side"]
    execution_price = (
        quotes[winner]["ask_price" if side == "buy" else "bid_price"]
        if winner in DEALERS
        else None
    )
    for d in DEALERS:
        cash, q = before["cash"][d], before["inventories"][d]
        wealth_before, fee = cash + q * price, 0.0
        if d == winner:
            change = -1 if side == "buy" else 1
            fee = public["fee"]
            cash -= change * execution_price + fee
            q += change
        _require(-2 <= q <= 2, "Execution exceeds inventory bounds")
        wealth_pre = cash + q * next_price
        penalty = public["inventory_penalty"] * q * q
        adjustment = -public["liquidation_cost"] * abs(q) if terminal else 0.0
        flow = q * next_price + adjustment if terminal else 0.0
        final_cash, final_q = cash + flow, 0 if terminal else q
        ledger[d] = {
            "wealth_before": wealth_before,
            "cash_after_execution": cash,
            "inventory_after_execution": q,
            "wealth_pre_liquidation": wealth_pre,
            "fee": fee,
            "inventory_penalty": penalty,
            "liquidation_adjustment": adjustment,
            "liquidation_cash_flow": flow,
            "cash_after_step": final_cash,
            "inventory_after_step": final_q,
            "wealth_after_step": final_cash + final_q * next_price,
            "reward": wealth_pre - wealth_before - penalty + adjustment,
        }
        for v in ledger[d].values():
            _finite(v)
    after = {
        "reference_price": next_price,
        "time_remaining": h - 1,
        "cash": {d: ledger[d]["cash_after_step"] for d in DEALERS},
        "inventories": {d: ledger[d]["inventory_after_step"] for d in DEALERS},
    }
    result = {
        "observations": _observations(after),
        "rewards": {d: ledger[d]["reward"] for d in DEALERS},
        "terminal": terminal,
        "truncated": False,
        "termination_reason": "horizon" if terminal else None,
        "feedback": {
            "step_t": public["horizon"] - h,
            "shared_state": {
                k: copy.deepcopy(before[k])
                for k in ("inventories", "time_remaining", "reference_price")
            },
            "joint_action": dict(actions),
            "action_masks": {d: _mask(before["inventories"][d], h) for d in DEALERS},
            "realized_quotes": copy.deepcopy(quotes),
            "opportunity_occurred": event["opportunity_occurred"],
            "order_side": side,
            "outcome": winner,
            "execution_price": execution_price,
            "quantity": int(winner in DEALERS),
        },
    }
    audit = {
        "state_before": copy.deepcopy(before),
        "state_after": copy.deepcopy(after),
        "ledger": ledger,
        "price_move": event["price_increment"],
    }
    return result, audit, after


def enumerate_transitions(config, state, joint_action):
    """Diagnostic-only exact event/price branches; no RNG consumption or mutation.

    `state` has reference_price, time_remaining, inventories and cash. Cash can
    be zero when C only needs inventory transitions and rewards. Each branch
    retains post-execution inventory as well as the liquidated terminal state.
    """
    config = load_config(config)
    state = _state(state, config["public_config"]["horizon"])
    quotes = _quotes(config, state, joint_action)
    truth, rows = config["simulator_private"], []
    for probability, event in _events(config, quotes):
        for move, price_p in zip(
            truth["price_increments"], truth["price_increment_probabilities"]
        ):
            if price_p == 0:
                continue
            event_with_price = event | {"price_increment": move}
            result, audit, after = _apply(
                config, state, joint_action, event_with_price, quotes
            )
            rows.append(
                {
                    "probability": probability * price_p,
                    "event": event_with_price,
                    "next_state": after,
                    "rewards": result["rewards"],
                    "inventory_after_execution": {
                        d: audit["ledger"][d]["inventory_after_execution"]
                        for d in DEALERS
                    },
                    "terminal": result["terminal"],
                }
            )
    _require(
        math.isclose(
            math.fsum(row["probability"] for row in rows), 1, rel_tol=0, abs_tol=1e-12
        ),
        "Transition mass is not one",
    )
    return rows


def _pick(probabilities, draw):
    cumulative, last = 0.0, None
    for label, probability in probabilities.items():
        if probability > 0:
            last = label
            cumulative += probability
            if draw < cumulative:
                return label
    return last  # Protect the last positive category against roundoff.


class MarketEnvironment:
    def __init__(self, *, allow_unapproved_fixture=False):
        _require(
            type(allow_unapproved_fixture) is bool, "Fixture opt-in must be boolean"
        )
        self.allow_unapproved_fixture = allow_unapproved_fixture
        self._config = None
        self._audit = None

    def reset(self, seed, config):
        candidate = load_config(config)
        if (
            not candidate["approved_for_integration"]
            and not self.allow_unapproved_fixture
        ):
            raise ValueError(
                "Unapproved configuration; explicit fixture/review opt-in required"
            )
        _require(
            isinstance(seed, Mapping)
            and set(seed) == set(ENVIRONMENT)
            and all(type(v) is int and v >= 0 for v in seed.values()),
            "Expected four named nonnegative environment seeds",
        )
        state = candidate["initial_state"] | {
            "time_remaining": candidate["public_config"]["horizon"]
        }
        self._config, self._state = (
            candidate,
            _state(state, candidate["public_config"]["horizon"]),
        )
        self._rngs = {name: Random(seed[name]) for name in ENVIRONMENT}
        self._draw_counts = dict.fromkeys(ENVIRONMENT, 0)
        self._audit = None
        return _observations(self._state)

    def snapshot(self):
        """Private restart data. Do not pass this object to learners."""
        if self._config is None:
            raise RuntimeError("reset() required")
        return {
            "state": copy.deepcopy(self._state),
            "config_hash": fingerprint(self._config),
            "draw_counts": self._draw_counts.copy(),
            "rng": {name: rng.getstate() for name, rng in self._rngs.items()},
        }

    def restore(self, saved):
        """Restore on a reset instance. The last-step audit is not an input."""
        if self._config is None:
            raise RuntimeError("reset() required")
        _require(
            saved["config_hash"] == fingerprint(self._config),
            "Checkpoint config mismatch",
        )
        horizon = self._config["public_config"]["horizon"]
        state = _state(saved["state"], horizon)
        elapsed = horizon - state["time_remaining"]
        draws = (
            elapsed if self._config["execution_mode"] == "stochastic_candidate" else 0
        )
        _require(
            set(saved["rng"]) == set(ENVIRONMENT)
            and saved["draw_counts"] == dict.fromkeys(ENVIRONMENT, draws)
            and all(type(v) is int for v in saved["draw_counts"].values()),
            "Checkpoint streams or draw counts mismatch",
        )
        rngs = {}
        for name, (version, words, gaussian) in saved["rng"].items():
            rngs[name] = Random(0)
            rngs[name].setstate((version, tuple(words), gaussian))
        self._state, self._rngs = state, rngs
        self._draw_counts = saved["draw_counts"].copy()
        self._audit = None
        return _observations(state)

    def reset_fixture(self, *, seed, config, state):
        """Reviewer-only reset to a hand-worked state; never silently change config."""
        _require(self.allow_unapproved_fixture, "Fixture opt-in required")
        candidate = load_config(config)
        state = _state(state, candidate["public_config"]["horizon"])
        self.reset(seed, candidate)
        self._state = state
        return _observations(self._state)

    def _ready(self):
        if self._config is None:
            raise RuntimeError("reset() required")
        if self._state["time_remaining"] == 0:
            raise RuntimeError("Episode is terminal; reset() required")

    def legal_actions(self, observation):
        if self._config is None:
            raise RuntimeError("reset() required")
        _require(
            isinstance(observation, Mapping)
            and observation.get("dealer_id") in DEALERS,
            "Invalid observation owner",
        )
        expected = _observations(self._state)[observation["dealer_id"]]
        _require(set(observation) == set(expected), "Invalid observation fields")
        for k in ("q_self_inventory", "q_opponent_inventory", "time_remaining"):
            _require(type(observation[k]) is int, "Invalid integer observation field")
        _require(
            isinstance(observation["side_mask"], Mapping)
            and type(observation["side_mask"].get("bid")) is bool
            and type(observation["side_mask"].get("ask")) is bool,
            "Invalid side mask",
        )
        _require(
            isinstance(observation["legal_action_ids"], list)
            and all(type(a) is int for a in observation["legal_action_ids"]),
            "Invalid action ID",
        )
        _finite(observation["reference_price"])
        _require(
            observation == expected,
            "Observation is inconsistent with current environment state",
        )
        return tuple(expected["legal_action_ids"])

    def _finish(self, actions, event, quotes, mode):
        result, audit, after = _apply(self._config, self._state, actions, event, quotes)
        audit.update(
            execution_mode=mode,
            simulator_truth=copy.deepcopy(self._config["simulator_private"]),
            conditional_choice_probabilities=_choice(self._config, quotes),
            rng={
                "implementation": RNG_IMPLEMENTATION,
                "draw_counts": self._draw_counts.copy(),
            },
        )
        self._state, self._audit = after, audit
        return result

    def step(self, joint_action):
        self._ready()
        quotes = _quotes(self._config, self._state, joint_action)
        if self._config["execution_mode"] == "deterministic_fixture_replay":
            index = (
                self._config["public_config"]["horizon"] - self._state["time_remaining"]
            )
            row = self._config["debug_replay"][index]
            _require(
                joint_action == row["joint_action"],
                "Actions do not match deterministic replay",
            )
            event = {k: row[k] for k in EVENT_FIELDS}
            _validate_event(self._config, self._state, joint_action, event)
            # The accepted debug configuration explicitly authorizes its fixed
            # replay. Arbitrary diagnostic overrides still use step_forced.
            return self._finish(
                joint_action, event, quotes, "forced_accounting_fixture"
            )
        truth = self._config["simulator_private"]
        choices = _choice(self._config, quotes)  # Validate arithmetic before draws.
        draws = {name: self._rngs[name].random() for name in ENVIRONMENT}
        for name in ENVIRONMENT:
            self._draw_counts[name] += 1
        arrival = draws["arrival"] < truth["arrival_probability"]
        side = (
            ("buy" if draws["side"] < truth["customer_buy_probability"] else "sell")
            if arrival
            else None
        )
        winner = _pick(choices[side], draws["allocation"]) if arrival else None
        move = _pick(
            dict(
                zip(truth["price_increments"], truth["price_increment_probabilities"])
            ),
            draws["price"],
        )
        event = {
            "opportunity_occurred": arrival,
            "order_side": side,
            "outcome": winner,
            "price_increment": move,
        }
        return self._finish(
            joint_action,
            event,
            quotes,
            "sampled_market_review"
            if not self._config["approved_for_integration"]
            else "sampled_market",
        )

    def step_forced(self, joint_action, event):
        """Force a supported event without draws; for accounting checks only."""
        self._ready()
        _require(self.allow_unapproved_fixture, "Fixture opt-in required")
        quotes = _quotes(self._config, self._state, joint_action)
        _validate_event(self._config, self._state, joint_action, event)
        return self._finish(joint_action, event, quotes, "forced_accounting_fixture")

    def audit_last_step(self):
        if self._audit is None:
            raise RuntimeError("No completed step to audit")
        return copy.deepcopy(self._audit)

    def transition_table(self, joint_action):
        self._ready()
        return enumerate_transitions(self._config, self._state, joint_action)

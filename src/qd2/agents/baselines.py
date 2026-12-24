"""A2-compatible stateless policies with caller-visible exploration metadata."""

import copy
import math
from random import Random

from .base import DEALERS, decision_ids


class AgentRuntime:
    """Shared public input checks and private streams for B's policies."""

    def __init__(self, *, allow_unapproved_fixture=False):
        self.allow_fixture = allow_unapproved_fixture
        self._ready = False
        self.last_exploration = False

    def reset(self, *, dealer_id, public_config, seed_bundle, mode, checkpoint=None):
        self._ready = False
        if dealer_id not in DEALERS or mode not in ("training", "frozen_evaluation"):
            raise ValueError("Invalid dealer or mode")
        if checkpoint is not None:
            raise ValueError("Stateless stub has no checkpoint format")
        required = {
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
        if set(public_config) != required:
            raise ValueError("Expected learner-safe A2 PublicConfig only")
        if public_config["contract_version"] != "1.0.0-draft.1":
            raise ValueError("Unsupported contract")
        if (
            public_config["approved_for_integration"] is not True
            and not self.allow_fixture
        ):
            raise ValueError("Unapproved configuration; fixture opt-in required")
        if public_config["inventory_bounds"] != [-2, 2]:
            raise ValueError("Unsupported inventory bounds")
        if public_config["mask_policy_version"] != "side-disable-nine-ids-draft.1":
            raise ValueError("Unsupported mask policy")
        if type(public_config["horizon"]) is not int or public_config["horizon"] < 1:
            raise ValueError("Invalid horizon")
        offsets = public_config["offsets"]
        if (
            len(offsets) != 3
            or any(not math.isfinite(v) for v in offsets)
            or not offsets[0] < offsets[1] < offsets[2]
        ):
            raise ValueError("Invalid offsets")
        purposes = {"exploration_gate", "exploratory_action", "greedy_tie_break"}
        if set(seed_bundle) != purposes or any(
            type(v) is not int for v in seed_bundle.values()
        ):
            raise ValueError("Expected three private agent seed streams")
        self.dealer_id, self.mode = dealer_id, mode
        self.public_config = copy.deepcopy(public_config)
        self._rngs = {k: Random(v) for k, v in seed_bundle.items()}
        self.last_exploration = False
        self._ready = True

    def snapshot(self):
        return {
            "dealer_id": self.dealer_id,
            "rng": {p: rng.getstate() for p, rng in self._rngs.items()},
        }

    def restore(self, state):
        if state["dealer_id"] != self.dealer_id or set(state["rng"]) != set(self._rngs):
            raise ValueError("Checkpoint dealer or RNG bundle mismatch")
        for p, rng in self._rngs.items():
            version, words, gaussian = state["rng"][p]
            rng.setstate((version, tuple(words), gaussian))

    def _legal(self, observation):
        if not self._ready:
            raise RuntimeError("reset() required")
        if observation["dealer_id"] != self.dealer_id:
            raise ValueError("Observation belongs to another dealer")
        q, h = observation["q_self_inventory"], observation["time_remaining"]
        if h == 0:
            raise RuntimeError("No action at terminal")
        if h > self.public_config["horizon"] or not math.isfinite(
            observation["reference_price"]
        ):
            raise ValueError("Invalid time or price")
        if observation["side_mask"] != {"bid": q < 2, "ask": q > -2}:
            raise ValueError("Invalid inventory side mask")
        return decision_ids(observation, observation["legal_action_ids"])

    def update(self, observation, action_id, result):
        ids = self._legal(observation)
        if type(action_id) is not int or action_id not in ids:
            raise ValueError("Invalid action")
        if set(result) != {
            "observations",
            "rewards",
            "terminal",
            "truncated",
            "termination_reason",
            "feedback",
        }:
            raise ValueError("Expected learner-facing StepResult; audit data forbidden")
        if result["truncated"]:
            raise ValueError("Truncation policy not approved")
        for key in ("observations", "rewards"):
            if set(result[key]) != set(DEALERS):
                raise ValueError("Invalid result dealer map")
        if result["feedback"]["joint_action"][self.dealer_id] != action_id:
            raise ValueError("Action does not match feedback")
        # No learning, training counters, or mutation of caller packets.


class FixedAgent(AgentRuntime):
    def __init__(self, preferred_action=4, *, allow_unapproved_fixture=False):
        if type(preferred_action) is not int or not 0 <= preferred_action <= 8:
            raise ValueError("Preferred action must be an ID in 0..8")
        self.preferred_action = preferred_action
        super().__init__(allow_unapproved_fixture=allow_unapproved_fixture)

    def policy_settings(self):
        return {"class": type(self).__name__, "preferred_action": self.preferred_action}

    def act(self, observation):
        ids = self._legal(observation)
        self.last_exploration = False
        return self.preferred_action if self.preferred_action in ids else ids[0]


class RandomLegalAgent(FixedAgent):
    def act(self, observation):
        ids = self._legal(observation)
        self.last_exploration = True
        return ids[int(self._rngs["exploratory_action"].random() * len(ids))]

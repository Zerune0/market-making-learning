"""A2 private stream bundles. Keep the historical B2 derivation unchanged."""

import hashlib
import json

from .agents.base import DEALERS

NAMESPACE = "qd2-v1"
ENVIRONMENT = ("arrival", "side", "allocation", "price")
AGENT = ("exploration_gate", "exploratory_action", "greedy_tie_break")


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def seed_bundle(master, run_id, phase, owner, *, episode=None):
    """Agents reset once per phase. Only environment streams restart per episode."""
    if (
        type(master) is not int
        or master < 0
        or not isinstance(run_id, str)
        or not run_id
    ):
        raise ValueError("Expected nonnegative master seed and nonempty run ID")
    if phase not in ("training", "frozen_evaluation", "fixture"):
        raise ValueError("Unknown phase")
    if owner == "environment":
        if type(episode) is not int or episode < 0:
            raise ValueError("Environment requires an episode index")
        purposes = ENVIRONMENT
    elif owner in DEALERS and episode is None:
        purposes = AGENT
    else:
        raise ValueError("Unknown stream owner or per-episode agent reseeding")
    prefix = [NAMESPACE, master, run_id, phase, owner, episode]
    return {p: int(fingerprint([*prefix, p]), 16) for p in purposes}

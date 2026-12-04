"""A2 contract 1.0.0-draft.1 agent protocol; no learner implementation."""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

DEALERS = ("dealer_0", "dealer_1")


@runtime_checkable
class Agent(Protocol):
    def reset(
        self,
        *,
        dealer_id: str,
        public_config: Mapping[str, Any],
        seed_bundle: Mapping[str, int],
        mode: str,
        checkpoint=None,
    ) -> None: ...

    def act(self, observation: Mapping[str, Any]) -> int: ...

    def update(
        self, observation: Mapping[str, Any], action_id: int, result: Mapping[str, Any]
    ) -> None: ...


def legal_ids(actions: Sequence[int]) -> tuple[int, ...]:
    ids = tuple(actions)
    if not ids or any(type(a) is not int or not 0 <= a <= 8 for a in ids):
        raise ValueError("Expected nonempty legal action IDs in 0..8")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate legal IDs")
    return tuple(sorted(ids))


def state_key(observation: Mapping[str, Any]) -> tuple[int, int, int]:
    key = tuple(
        observation[k]
        for k in ("q_self_inventory", "q_opponent_inventory", "time_remaining")
    )
    if any(type(v) is not int for v in key):
        raise ValueError("State fields must be integers")
    if not (-2 <= key[0] <= 2 and -2 <= key[1] <= 2 and key[2] >= 0):
        raise ValueError("State out of range")
    return key


def decision_ids(observation, actions):
    if state_key(observation)[2] == 0:
        raise ValueError("No action at terminal state")
    return legal_ids(actions)

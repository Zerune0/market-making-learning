"""No learning, Q values, or simulator execution rules."""

from .base import Decision, decision_ids


class FixedAgent:
    def __init__(self, preferred_action: int = 4):
        if type(preferred_action) is not int or not 0 <= preferred_action <= 8:
            raise ValueError("Preferred action must be an ID in 0..8")
        self.preferred_action = preferred_action

    def act(self, observation, legal_actions, rng):
        ids = decision_ids(observation, legal_actions)
        action = self.preferred_action if self.preferred_action in ids else ids[0]
        return Decision(action, False)

    def update(self, transition):
        """Intentionally no learning or reward mutation."""

    def reset(self):
        """Stateless; RNG ownership stays with the caller."""


class RandomLegalAgent:
    def act(self, observation, legal_actions, rng):
        ids = decision_ids(observation, legal_actions)
        # random() is the recorded MT19937 stream; sorted IDs remove input ordering.
        return Decision(ids[int(rng.random() * len(ids))], True)

    def update(self, transition):
        """Intentionally no learning or reward mutation."""

    def reset(self):
        """Stateless; reseed externally to replay a run."""

"""Independent tabular Q learner for A2. All rewards come from StepResult."""

from copy import copy, deepcopy
from math import isfinite

from .base import state_key
from .baselines import AgentRuntime

ZERO = (0.0,) * 9


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


class QLearningAgent(AgentRuntime):
    """One independent table per dealer, keyed by (own q, rival q, steps left).

    A missing row has nine zeros. Only training writes rows. The environment
    disables quote sides at inventory boundaries, keeping distinct submitted IDs.
    """

    def __init__(
        self, *, alpha, start, end, decay_decisions, allow_unapproved_fixture=False
    ):
        super().__init__(allow_unapproved_fixture=allow_unapproved_fixture)
        if (
            not all(map(_finite, (alpha, start, end)))
            or not 0 < alpha <= 1
            or not 0 <= end <= start <= 1
            or type(decay_decisions) is not int
            or decay_decisions < 1
        ):
            raise ValueError("Invalid learning rate or epsilon schedule")
        self.alpha, self.start, self.end, self.decay = (
            alpha,
            start,
            end,
            decay_decisions,
        )

    def policy_settings(self):
        return dict(
            algorithm="tabular-q-v1",
            alpha=self.alpha,
            start=self.start,
            end=self.end,
            decay_decisions=self.decay,
        )

    def reset(self, *, dealer_id, public_config, seed_bundle, mode, checkpoint=None):
        super().reset(
            dealer_id=dealer_id,
            public_config=public_config,
            seed_bundle=seed_bundle,
            mode=mode,
        )
        self._ready = False
        self.gamma = public_config["gamma"]
        if not _finite(self.gamma) or not 0 <= self.gamma <= 1:
            raise ValueError("Invalid shared discount")
        if (mode == "frozen_evaluation") != (checkpoint is not None):
            raise ValueError(
                "Frozen evaluation needs a saved policy. Resume training via restore()."
            )
        self.q, self.visits, self.decisions = {}, {}, 0
        self.last_epsilon, self.last_update = None, None
        if checkpoint is not None:
            self._load_policy(checkpoint)
        self._ready = True

    def act(self, observation):
        ids = self._legal(observation)
        training = self.mode == "training"
        self.last_epsilon = 0.0
        if training:
            self.last_epsilon = (
                self.end
                if self.decisions >= self.decay
                else self.start
                + (self.end - self.start) * (self.decisions / self.decay)
            )
        self.last_exploration = (
            training and self._rngs["exploration_gate"].random() < self.last_epsilon
        )
        if self.last_exploration:
            return self._rngs["exploratory_action"].choice(ids)
        values = self.q.get(state_key(observation), ZERO)
        best = max(values[a] for a in ids)
        return self._rngs["greedy_tie_break"].choice(
            [a for a in ids if values[a] == best]
        )

    def update(self, observation, action_id, result):
        super().update(observation, action_id, result)
        current = state_key(observation)
        after = result["observations"][self.dealer_id]
        nxt = state_key(after)
        reward = result["rewards"][self.dealer_id]
        terminal = current[2] == 1
        if (
            result["terminal"] is not terminal
            or result["truncated"] is not False
            or result["termination_reason"] != ("horizon" if terminal else None)
            or after["dealer_id"] != self.dealer_id
            or nxt[2] != current[2] - 1
            or not _finite(reward)
        ):
            raise ValueError("Invalid reward, horizon or transition")
        # Liquidation is included in reward. Never look up a time-zero row.
        if terminal:
            if (
                after["legal_action_ids"]
                or nxt != (0, 0, 0)
                or after["side_mask"] != {"bid": False, "ask": False}
            ):
                raise ValueError("Expected liquidated terminal state and empty mask")
        else:
            legal = self._legal(after)
        if self.mode == "frozen_evaluation":
            self.last_update = None
            return
        target = reward
        if not terminal:
            values = self.q.get(nxt, ZERO)
            target += self.gamma * max(values[a] for a in legal)
        old = self.q.get(current, ZERO)[action_id]
        error = target - old
        new = old + self.alpha * error
        if not all(map(_finite, (error, new, target))):
            raise ValueError("Nonfinite Q update")
        if current not in self.q:
            self.q[current] = list(ZERO)
        if current not in self.visits:
            self.visits[current] = [0] * 9
        self.q[current][action_id] = new
        self.visits[current][action_id] += 1
        self.decisions += 1
        self.last_update = dict(
            alpha=self.alpha,
            gamma=self.gamma,
            old_q=old,
            target=target,
            td_error=error,
            new_q=new,
        )

    def policy(self):
        """Training state without random streams, safe to copy to a fresh evaluation."""
        return dict(
            settings=self.policy_settings(),
            public_config=deepcopy(self.public_config),
            dealer_id=self.dealer_id,
            decisions=self.decisions,
            rows=[
                [list(key), list(self.q[key]), list(self.visits.get(key, (0,) * 9))]
                for key in sorted(self.q)
            ],
        )

    def _load_policy(self, policy):
        if (
            not isinstance(policy, dict)
            or set(policy)
            != {"settings", "public_config", "dealer_id", "decisions", "rows"}
            or not isinstance(policy["rows"], list)
            or policy["settings"] != self.policy_settings()
            or policy["public_config"] != self.public_config
            or policy["dealer_id"] != self.dealer_id
        ):
            raise ValueError("Incompatible policy")
        q, visits = {}, {}
        low, high = self.public_config["inventory_bounds"]
        for row in policy["rows"]:
            if (
                not isinstance(row, list)
                or len(row) != 3
                or not all(isinstance(x, list) for x in row)
            ):
                raise ValueError("Corrupt Q row")
            key, values, counts = row
            state = tuple(key)
            if (
                len(state) != 3
                or any(type(x) is not int for x in state)
                or state in q
                or not all(low <= i <= high for i in state[:2])
                or not 1 <= state[2] <= self.public_config["horizon"]
                or len(values) != 9
                or len(counts) != 9
                or not all(map(_finite, values))
                or any(type(n) is not int or n < 0 for n in counts)
            ):
                raise ValueError("Corrupt Q state")
            q[state], visits[state] = list(values), list(counts)
        decisions = sum(sum(v) for v in visits.values())
        if type(policy["decisions"]) is not int or decisions != policy["decisions"]:
            raise ValueError("Q visit totals disagree")
        self.q, self.visits, self.decisions = q, visits, decisions

    def snapshot(self):
        """Exact continuation includes the phase and all three independent streams."""
        return {**super().snapshot(), "mode": self.mode, "policy": self.policy()}

    def restore(self, state):
        """Validate both policy and streams before replacing any live state."""
        if not self._ready:
            raise RuntimeError("reset() required")
        if not isinstance(state, dict) or state.get("mode") != self.mode:
            raise ValueError("Checkpoint phase mismatch")
        candidate = copy(self)
        candidate._rngs = deepcopy(self._rngs)
        try:
            candidate._load_policy(state["policy"])
            if self.mode == "frozen_evaluation" and candidate.policy() != self.policy():
                raise ValueError("Checkpoint differs from frozen policy")
            AgentRuntime.restore(candidate, state)
        except (KeyError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError("Invalid Q checkpoint") from exc
        self.q, self.visits, self.decisions = (
            candidate.q,
            candidate.visits,
            candidate.decisions,
        )
        self._rngs = candidate._rngs
        self.last_update = self.last_epsilon = None
        self.last_exploration = False

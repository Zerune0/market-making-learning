"""Debug simulator; configuration and public contract await B/C approval."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class Config:
    offsets: tuple[float, float, float]
    arrival_probability: float
    customer_buy_probability: float
    fill_sensitivity: float
    outside_weight: float
    price_moves: tuple[float, ...]
    price_probabilities: tuple[float, ...]
    horizon: int
    gamma: float
    inventory_penalty: float
    fee: float
    liquidation_cost: float
    initial_price: float
    initial_inventories: tuple[int, int]
    initial_cash: tuple[float, float]
    status: str

    def __post_init__(self):
        for name in (
            "offsets",
            "price_moves",
            "price_probabilities",
            "initial_inventories",
            "initial_cash",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if (
            len(self.offsets) != 3
            or any(not _finite(value) or value < 0 for value in self.offsets)
            or not self.offsets[0] < self.offsets[1] < self.offsets[2]
        ):
            raise ValueError("offsets must be three increasing nonnegative numbers")
        for name in ("arrival_probability", "customer_buy_probability", "gamma"):
            value = getattr(self, name)
            if not _finite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in (
            "fill_sensitivity",
            "inventory_penalty",
            "fee",
            "liquidation_cost",
        ):
            value = getattr(self, name)
            if not _finite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not _finite(self.outside_weight) or self.outside_weight <= 0:
            raise ValueError("outside_weight must be finite and positive")
        if not _finite(self.initial_price):
            raise ValueError("initial_price must be finite")
        if type(self.horizon) is not int or self.horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if (
            len(self.initial_inventories) != 2
            or any(
                type(value) is not int or abs(value) > 2
                for value in self.initial_inventories
            )
            or len(self.initial_cash) != 2
            or any(not _finite(value) for value in self.initial_cash)
        ):
            raise ValueError(
                "initial state needs two finite cash values and legal inventories"
            )
        if (
            not self.price_moves
            or len(self.price_moves) != len(self.price_probabilities)
            or any(not _finite(value) for value in self.price_moves)
            or len(set(self.price_moves)) != len(self.price_moves)
            or any(
                not _finite(value) or value < 0 for value in self.price_probabilities
            )
            or not math.isclose(
                sum(self.price_probabilities), 1, rel_tol=0, abs_tol=1e-12
            )
        ):
            raise ValueError(
                "price moves need distinct finite values and probabilities summing to 1"
            )
        if self.status != "debug_unapproved":
            raise ValueError(
                "this draft accepts only explicitly unapproved debug configurations"
            )


def load_config(path: str | Path) -> Config:
    with Path(path).open(encoding="utf-8") as source:
        return Config(**json.load(source))


@dataclass(frozen=True)
class Observation:
    inventories: tuple[int, int]
    time_remaining: int
    reference_price: float


def legal_sides(observation: Observation, dealer: int) -> tuple[bool, bool]:
    if type(dealer) is not int or dealer not in (0, 1):
        raise ValueError("dealer must be 0 or 1")
    if observation.time_remaining <= 0:
        return False, False
    inventory = observation.inventories[dealer]
    return inventory < 2, inventory > -2


def legal_actions(observation: Observation, dealer: int) -> tuple[int, ...]:
    enabled = legal_sides(observation, dealer)
    return tuple(range(9)) if any(enabled) else ()


@dataclass(frozen=True)
class Feedback:
    joint_action: tuple[int, int]
    quotes: tuple[tuple[float | None, float | None], ...]
    event: str
    customer_side: str | None
    winner: int | None
    execution_price: float | None
    quantity: int


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    rewards: tuple[float, float]
    done: bool
    feedback: Feedback


@dataclass(frozen=True)
class Audit:
    before: Observation
    after_execution_inventories: tuple[int, int]
    cash_before: tuple[float, float]
    cash_after_execution: tuple[float, float]
    cash_after_liquidation: tuple[float, float]
    wealth_before: tuple[float, float]
    wealth_pre_liquidation: tuple[float, float]
    wealth_after_liquidation: tuple[float, float]
    fees: tuple[float, float]
    penalties: tuple[float, float]
    liquidation_adjustments: tuple[float, float]
    price_move: float


@dataclass(frozen=True)
class Transition:
    probability: float
    result: StepResult
    audit: Audit


class MarketEnvironment:
    def __init__(self):
        self._config = None
        self._last_audit = None

    def reset(self, seed: int, config: Config) -> Observation:
        if type(seed) is not int or not isinstance(config, Config):
            raise ValueError("reset requires an integer seed and an explicit Config")
        self._config = config
        self._rng = random.Random(seed)
        self._cash = config.initial_cash
        self._observation = Observation(
            config.initial_inventories, config.horizon, config.initial_price
        )
        self._last_audit = None
        return self._observation

    def _validate_actions(self, joint_action):
        if self._config is None:
            raise RuntimeError("call reset before using the environment")
        if self._observation.time_remaining == 0:
            raise RuntimeError("episode ended; call reset before another step")
        if not isinstance(joint_action, (tuple, list)) or len(joint_action) != 2:
            raise ValueError("joint_action must contain exactly two action IDs")
        if any(
            type(action) is not int or action not in range(9) for action in joint_action
        ):
            raise ValueError("action IDs must be integers from 0 through 8")
        return tuple(joint_action)

    def _quotes(self, actions):
        quotes = []
        for dealer, action in enumerate(actions):
            bid_index, ask_index = divmod(action, 3)
            bid_enabled, ask_enabled = legal_sides(self._observation, dealer)
            price = self._observation.reference_price
            quotes.append(
                (
                    price - self._config.offsets[bid_index] if bid_enabled else None,
                    price + self._config.offsets[ask_index] if ask_enabled else None,
                )
            )
        return tuple(quotes)

    def _choice_weights(self, actions, side):
        log_weights = [math.log(self._config.outside_weight)]
        for dealer, action in enumerate(actions):
            bid_index, ask_index = divmod(action, 3)
            side_index = 1 if side == "buy" else 0
            enabled = legal_sides(self._observation, dealer)[side_index]
            offset = self._config.offsets[ask_index if side == "buy" else bid_index]
            log_weights.append(
                -self._config.fill_sensitivity * offset if enabled else -math.inf
            )
        maximum = max(log_weights)
        weights = [math.exp(value - maximum) for value in log_weights]
        total = sum(weights)
        return tuple(value / total for value in weights)

    def _events(self, actions):
        config = self._config
        yield 1 - config.arrival_probability, None, None
        for side, side_probability in (
            ("buy", config.customer_buy_probability),
            ("sell", 1 - config.customer_buy_probability),
        ):
            for winner, probability in zip(
                (None, 0, 1), self._choice_weights(actions, side)
            ):
                yield (
                    config.arrival_probability * side_probability * probability,
                    side,
                    winner,
                )

    def _transition(self, actions, side, winner, price_move):
        config = self._config
        before = self._observation
        inventories = list(before.inventories)
        cash = list(self._cash)
        fees = [0.0, 0.0]
        quotes = self._quotes(actions)
        execution_price = None
        if winner is not None:
            execution_price = quotes[winner][1 if side == "buy" else 0]
            quantity_change = -1 if side == "buy" else 1
            inventories[winner] += quantity_change
            cash[winner] -= quantity_change * execution_price + config.fee
            fees[winner] = config.fee
        next_price = before.reference_price + price_move
        wealth_before = tuple(
            balance + inventory * before.reference_price
            for balance, inventory in zip(self._cash, before.inventories)
        )
        wealth_pre = tuple(
            balance + inventory * next_price
            for balance, inventory in zip(cash, inventories)
        )
        penalties = tuple(
            config.inventory_penalty * inventory**2 for inventory in inventories
        )
        done = before.time_remaining == 1
        liquidation = tuple(
            -config.liquidation_cost * abs(inventory) if done else 0.0
            for inventory in inventories
        )
        wealth_after = tuple(
            wealth + cost for wealth, cost in zip(wealth_pre, liquidation)
        )
        cash_after = wealth_after if done else tuple(cash)
        rewards = tuple(
            next_wealth - old_wealth - penalty + cost
            for next_wealth, old_wealth, penalty, cost in zip(
                wealth_pre, wealth_before, penalties, liquidation
            )
        )
        if not all(
            math.isfinite(value)
            for group in (
                cash,
                wealth_before,
                wealth_pre,
                wealth_after,
                penalties,
                rewards,
            )
            for value in group
        ) or not math.isfinite(next_price):
            raise ValueError("configuration/state caused nonfinite accounting")
        observation = Observation(
            (0, 0) if done else tuple(inventories),
            before.time_remaining - 1,
            next_price,
        )
        feedback = Feedback(
            actions,
            quotes,
            "trade"
            if winner is not None
            else "no_arrival"
            if side is None
            else "outside",
            side,
            winner,
            execution_price,
            int(winner is not None),
        )
        result = StepResult(observation, rewards, done, feedback)
        audit = Audit(
            before,
            tuple(inventories),
            self._cash,
            tuple(cash),
            cash_after,
            wealth_before,
            wealth_pre,
            wealth_after,
            tuple(fees),
            penalties,
            liquidation,
            price_move,
        )
        return result, audit

    def _commit(self, result, audit):
        self._observation = result.observation
        self._cash = audit.cash_after_liquidation
        self._last_audit = audit
        return result

    def step(self, joint_action) -> StepResult:
        actions = self._validate_actions(joint_action)
        config = self._config
        side = None
        winner = None
        if self._rng.random() < config.arrival_probability:
            side = (
                "buy"
                if self._rng.random() < config.customer_buy_probability
                else "sell"
            )
            winner = self._rng.choices(
                (None, 0, 1), self._choice_weights(actions, side)
            )[0]
        price_move = self._rng.choices(config.price_moves, config.price_probabilities)[
            0
        ]
        return self._commit(*self._transition(actions, side, winner, price_move))

    def step_forced(self, joint_action, *, side, winner, price_move) -> StepResult:
        """Audit-only fixture hook; never supply this method to learner code."""
        actions = self._validate_actions(joint_action)
        if side not in (None, "buy", "sell"):
            raise ValueError("side must be None, buy, or sell")
        if winner is not None and (type(winner) is not int or winner not in (0, 1)):
            raise ValueError("winner must be None, 0, or 1")
        supported = any(
            probability > 0 and event_side == side and event_winner == winner
            for probability, event_side, event_winner in self._events(actions)
        )
        supported_move = _finite(price_move) and any(
            probability > 0 and move == price_move
            for move, probability in zip(
                self._config.price_moves, self._config.price_probabilities
            )
        )
        if not supported or not supported_move:
            raise ValueError(
                "forced outcome is impossible under this configuration or mask"
            )
        return self._commit(*self._transition(actions, side, winner, price_move))

    def enumerate_transitions(self, joint_action) -> tuple[Transition, ...]:
        """Oracle/audit-only outcomes; leaves state and random stream unchanged."""
        actions = self._validate_actions(joint_action)
        transitions = []
        for event_probability, side, winner in self._events(actions):
            for move, move_probability in zip(
                self._config.price_moves, self._config.price_probabilities
            ):
                probability = event_probability * move_probability
                if probability > 0:
                    result, audit = self._transition(actions, side, winner, move)
                    transitions.append(Transition(probability, result, audit))
        return tuple(transitions)

    def audit(self) -> Audit:
        """Separate ledger diagnostics for the last step, excluded from StepResult."""
        if self._last_audit is None:
            raise RuntimeError("no completed transition to audit")
        return self._last_audit

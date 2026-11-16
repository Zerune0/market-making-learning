import json
import math
import sys
import unittest
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class MarketEnvironmentTests(unittest.TestCase):
    def setUp(self):
        from qd2.env import MarketEnvironment, load_config

        self.config = load_config(ROOT / "configs/debug.json")
        self.environment_type = MarketEnvironment
        self.env = MarketEnvironment()
        self.env.reset(42, self.config)

    def assert_numbers(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for observed, reference in zip(actual, expected):
            self.assertAlmostEqual(observed, reference, delta=1e-10)

    def test_independent_accounting_fixtures(self):
        fixtures = json.loads((ROOT / "fixtures/accounting_cases.json").read_text())
        for case in fixtures["cases"]:
            with self.subTest(case=case["name"]):
                self.env.reset(42, replace(self.config, **case["overrides"]))
                result = self.env.step_forced(
                    (0, 0),
                    side=case["side"],
                    winner=case["winner"],
                    price_move=case["price_move"],
                )
                audit = self.env.audit()
                self.assert_numbers(audit.cash_after_liquidation, case["cash"])
                self.assertEqual(
                    result.observation.inventories, tuple(case["inventory"])
                )
                self.assert_numbers(audit.wealth_pre_liquidation, case["wealth"])
                self.assert_numbers(audit.penalties, case["penalties"])
                self.assert_numbers(audit.liquidation_adjustments, case["liquidation"])
                self.assert_numbers(result.rewards, case["rewards"])
                self.assertEqual(result.done, case["done"])

    def test_worked_round_trip(self):
        self.env.reset(0, replace(self.config, horizon=2, fee=0, inventory_penalty=0))
        first = self.env.step_forced((0, 8), side="sell", winner=0, price_move=0)
        self.assert_numbers(self.env.audit().cash_after_execution, (-99, 0))
        self.assertEqual(first.observation.inventories, (1, 0))
        self.assert_numbers(first.rewards, (1, 0))
        second = self.env.step_forced((0, 8), side="buy", winner=0, price_move=0)
        self.assert_numbers(self.env.audit().cash_after_liquidation, (2, 0))
        self.assert_numbers(second.rewards, (1, 0))
        self.assertTrue(second.done)

    def test_every_inventory_and_action_pair_has_normalized_bounded_transitions(self):
        for inventories in product(range(-2, 3), repeat=2):
            self.env.reset(0, replace(self.config, initial_inventories=inventories))
            for actions in product(range(9), repeat=2):
                rows = self.env.enumerate_transitions(actions)
                self.assertAlmostEqual(
                    sum(row.probability for row in rows), 1, delta=1e-12
                )
                for row in rows:
                    self.assertTrue(
                        all(
                            abs(inventory) <= 2
                            for inventory in row.result.observation.inventories
                        )
                    )
                    changes = tuple(
                        after - before
                        for after, before in zip(
                            row.audit.after_execution_inventories, inventories
                        )
                    )
                    self.assertLessEqual(sum(abs(change) for change in changes), 1)

    def test_choice_probabilities_independently(self):
        config = replace(
            self.config,
            arrival_probability=1,
            customer_buy_probability=1,
            fill_sensitivity=0,
            price_moves=(0,),
            price_probabilities=(1,),
        )
        self.env.reset(0, config)
        rows = self.env.enumerate_transitions((0, 8))
        self.assertEqual(len(rows), 3)
        self.assert_numbers([row.probability for row in rows], (1 / 3, 1 / 3, 1 / 3))
        self.env.reset(0, replace(config, initial_inventories=(-2, 0)))
        rows = self.env.enumerate_transitions((0, 8))
        self.assertEqual([row.result.feedback.winner for row in rows], [None, 1])
        self.assert_numbers([row.probability for row in rows], (0.5, 0.5))
        self.env.reset(0, replace(config, initial_inventories=(-2, -2)))
        rows = self.env.enumerate_transitions((0, 8))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].probability, 1)
        self.assertEqual(rows[0].result.feedback.event, "outside")

    def test_seed_replay_and_oracle_does_not_consume_rng(self):
        first = [self.env.step((0, 8)) for _ in range(self.config.horizon)]
        self.env.reset(42, self.config)
        second = []
        for _ in range(self.config.horizon):
            self.env.enumerate_transitions((0, 8))
            second.append(self.env.step((0, 8)))
        self.assertEqual(first, second)

    def test_illegal_inputs_preserve_state_and_random_stream(self):
        reference = self.environment_type()
        reference.reset(42, self.config)
        for invalid in ((-1, 0), (9, 0), (True, 0), (0.0, 0), (0,), None):
            with self.assertRaises(ValueError):
                self.env.step(invalid)
        with self.assertRaises(RuntimeError):
            self.env.audit()
        self.assertEqual(self.env.step((0, 8)), reference.step((0, 8)))

    def test_forced_illegal_boundary_and_impossible_events(self):
        for inventory, side in ((2, "sell"), (-2, "buy")):
            self.env.reset(0, replace(self.config, initial_inventories=(inventory, 0)))
            with self.assertRaises(ValueError):
                self.env.step_forced((0, 0), side=side, winner=0, price_move=0)
        self.env.reset(0, self.config)
        for side, winner, move in (
            (None, 0, 0),
            ("buy", True, 0),
            ("bad", None, 0),
            ("buy", 0, 7),
        ):
            with self.assertRaises(ValueError):
                self.env.step_forced((0, 0), side=side, winner=winner, price_move=move)

    def test_terminal_once_and_reset_clears_audit(self):
        from qd2.env import legal_actions

        self.env.reset(0, replace(self.config, horizon=1))
        result = self.env.step_forced((0, 0), side="sell", winner=0, price_move=0)
        self.assert_numbers(result.rewards, (0.65, 0))
        self.assertEqual(result.observation.time_remaining, 0)
        self.assertEqual(legal_actions(result.observation, 0), ())
        with self.assertRaises(RuntimeError):
            self.env.step((0, 0))
        with self.assertRaises(RuntimeError):
            self.env.enumerate_transitions((0, 0))
        self.env.reset(0, self.config)
        with self.assertRaises(RuntimeError):
            self.env.audit()

    def test_no_current_actions_or_truth_in_learner_packets(self):
        before = self.env.reset(0, self.config)
        self.assertEqual(
            set(asdict(before)), {"inventories", "time_remaining", "reference_price"}
        )
        result = self.env.step((0, 8))
        self.assertEqual(
            set(asdict(result)), {"observation", "rewards", "done", "feedback"}
        )
        for forbidden in (
            "fill_sensitivity",
            "outside_weight",
            "probability",
            "audit",
            "config",
            "rng",
        ):
            self.assertNotIn(forbidden, json.dumps(asdict(result)))

    def test_dealer_swap_preserves_enumerated_distribution_and_accounting(self):
        original = replace(
            self.config, initial_inventories=(2, -1), initial_cash=(-198, 99), horizon=1
        )
        self.env.reset(0, original)
        rows = self.env.enumerate_transitions((1, 7))
        self.env.reset(
            0, replace(original, initial_inventories=(-1, 2), initial_cash=(99, -198))
        )
        swapped = self.env.enumerate_transitions((7, 1))

        def key(row):
            return (
                row.result.feedback.customer_side,
                row.result.feedback.winner,
                row.audit.price_move,
            )

        index = {key(row): row for row in swapped}
        for row in rows:
            side, winner, move = key(row)
            other = index[(side, None if winner is None else 1 - winner, move)]
            self.assertAlmostEqual(row.probability, other.probability)
            self.assert_numbers(row.result.rewards, other.result.rewards[::-1])
            self.assert_numbers(
                row.audit.cash_after_liquidation,
                other.audit.cash_after_liquidation[::-1],
            )

    def test_sample_frequencies_against_independent_uniform_choice(self):
        config = replace(
            self.config,
            horizon=1,
            arrival_probability=1,
            customer_buy_probability=1,
            fill_sensitivity=0,
            price_moves=(0,),
            price_probabilities=(1,),
        )
        counts = Counter()
        for seed in range(1234, 11234):
            self.env.reset(seed, config)
            result = self.env.step((0, 8))
            counts[result.feedback.winner] += 1
        for category in (None, 0, 1):
            self.assertLess(
                abs(counts[category] - 10000 / 3),
                6 * math.sqrt(10000 * (1 / 3) * (2 / 3)),
            )

    def test_action_ids_and_side_masks(self):
        from qd2.env import legal_actions, legal_sides

        for inventory in range(-2, 3):
            observation = self.env.reset(
                0, replace(self.config, initial_inventories=(inventory, 0))
            )
            self.assertEqual(
                legal_sides(observation, 0), (inventory < 2, inventory > -2)
            )
            self.assertEqual(legal_actions(observation, 0), tuple(range(9)))
            for action in range(9):
                row = self.env.enumerate_transitions((action, 0))[0]
                bid, ask = row.result.feedback.quotes[0]
                self.assertEqual(
                    bid, 100 - (action // 3 + 1) if inventory < 2 else None
                )
                self.assertEqual(
                    ask, 100 + (action % 3 + 1) if inventory > -2 else None
                )

    def test_slope_and_arrival_probabilities(self):
        config = replace(self.config, price_moves=(0,), price_probabilities=(1,))
        self.env.reset(0, config)
        rows = self.env.enumerate_transitions((0, 8))
        probabilities = {
            (
                row.result.feedback.customer_side,
                row.result.feedback.winner,
            ): row.probability
            for row in rows
        }
        total = 1 + math.exp(-0.5) + math.exp(-1.5)
        self.assertAlmostEqual(probabilities[(None, None)], 0.2)
        for side in ("buy", "sell"):
            self.assertAlmostEqual(probabilities[(side, None)], 0.4 / total)
            self.assertAlmostEqual(
                probabilities[(side, 0)], 0.4 * math.exp(-0.5) / total
            )
            self.assertAlmostEqual(
                probabilities[(side, 1)], 0.4 * math.exp(-1.5) / total
            )

    def test_invalid_configs(self):
        for changes in (
            {"horizon": 0},
            {"horizon": True},
            {"gamma": 2},
            {"fee": -1},
            {"offsets": (1, 1, 3)},
            {"initial_cash": (float("nan"), 0)},
            {"initial_inventories": (3, 0)},
            {"price_probabilities": (0.1, 0.1, 0.1)},
            {"price_moves": (0, 0, 1)},
            {"outside_weight": 0},
            {"status": "approved"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.config, **changes)

    def test_uninitialized_environment(self):
        with self.assertRaises(RuntimeError):
            self.environment_type().step((0, 0))


if __name__ == "__main__":
    unittest.main()

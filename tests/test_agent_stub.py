import copy
import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qd2.agents.base import Agent, state_key
from qd2.agents.baselines import FixedAgent, RandomLegalAgent
from qd2.scaffold import fixture, run, save, stream

CONFIG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/scaffold.json").read_text()
)


class AgentStubTests(unittest.TestCase):
    def test_replay_and_coverage(self):
        rows, coverage = run(CONFIG)
        self.assertEqual((rows, coverage), run(CONFIG))
        self.assertEqual(coverage["total_actions"], len(rows))
        self.assertEqual(sum(v["count"] for v in coverage["visits"]), 3)
        self.assertEqual([r["action"] for r in rows], [8, 8, 6])
        self.assertTrue(rows[-1]["done"])
        self.assertEqual(rows[-1]["next_legal_actions"], [])

    def test_independent_streams(self):
        market = stream(101, "market")
        control = stream(101, "market")
        for seed in (0, 1, 202, 999):
            rows, _ = run(CONFIG | {"agent_seed": seed})
            self.assertEqual([r["reward"] for r in rows], [0.6, 0.9, 1.0])
            self.assertEqual(fixture(market), fixture(control))
        self.assertEqual(market.random(), control.random())
        a, _ = run(CONFIG)
        b, _ = run(CONFIG | {"agent_seed": 999})
        for old, new in zip(a, b):
            for field in fixture(stream(101, "market"))[0]:
                self.assertEqual(old[field], new[field])

    def test_masks_and_boundary(self):
        for inventory in (-2, 2):
            obs = dict(
                q_self_inventory=inventory, q_opponent_inventory=0, time_remaining=2
            )
            for mask in ([0], [8], [1, 3, 7], list(range(9))):
                for agent in (FixedAgent(), RandomLegalAgent()):
                    self.assertIsInstance(agent, Agent)
                    rng = Random(17)
                    for _ in range(100):
                        self.assertIn(agent.act(obs, mask, rng).action, mask)
            self.assertEqual(FixedAgent().act(obs, [7, 1], Random(0)).action, 1)
        boundary = fixture(stream(101, "market"))[1]
        self.assertFalse(boundary["bid_enabled"])
        self.assertTrue(boundary["ask_enabled"])
        self.assertEqual(boundary["next_observation"]["q_self_inventory"], 1)

    def test_fixture_ledger_tolerance(self):
        for row in fixture(stream(101, "market")):
            before = row["observation"]["q_self_inventory"]
            after = row["next_observation"]["q_self_inventory"]
            expected = (
                row["next_cash"]
                + after * row["reference_price"]
                - row["cash"]
                - before * row["reference_price"]
                - 0.1 * after**2
            )
            self.assertTrue(
                math.isclose(
                    row["reward"],
                    expected,
                    rel_tol=CONFIG["float_rel_tolerance"],
                    abs_tol=CONFIG["float_abs_tolerance"],
                )
            )

    def test_invalid_and_terminal(self):
        obs = dict(q_self_inventory=0, q_opponent_inventory=0, time_remaining=1)
        for agent in (FixedAgent(), RandomLegalAgent()):
            for mask in ([], [9], [-1], [True], [0, 0]):
                with self.assertRaises(ValueError):
                    agent.act(obs, mask, Random(0))
            with self.assertRaises(ValueError):
                agent.act(obs | {"time_remaining": 0}, [0], Random(0))
        with self.assertRaises(ValueError):
            state_key(obs | {"q_self_inventory": 0.1})

    def test_stateless_and_logging(self):
        transitions = fixture(stream(101, "market"))
        original = copy.deepcopy(transitions)
        for agent in (FixedAgent(), RandomLegalAgent()):
            for transition in transitions:
                agent.update(transition)
            agent.reset()
        self.assertEqual(transitions, original)
        rows, coverage = run(CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            save(rows, coverage, tmp)
            output = Path(tmp)
            logged = [
                json.loads(s)
                for s in (output / "agent_stub.jsonl").read_text().splitlines()
            ]
            with (output / "agent_stub.csv").open(newline="") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(logged), 3)
            self.assertEqual(
                [int(r["action"]) for r in csv_rows], [r["action"] for r in logged]
            )
            self.assertEqual(
                json.loads((output / "coverage.json").read_text())["total_actions"], 3
            )


if __name__ == "__main__":
    unittest.main()

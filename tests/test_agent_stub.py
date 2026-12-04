import copy
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.agents.base import Agent, state_key  # noqa: E402
from qd2.agents.baselines import FixedAgent, RandomLegalAgent  # noqa: E402
from qd2.scaffold import (  # noqa: E402
    PUBLIC_CONFIG,
    agent_seeds,
    fixture,
    observations,
    run,
    save,
    stream,
)

CONFIG = json.loads((ROOT / "configs/scaffold.json").read_text())
PACKET = json.loads((ROOT / "docs/examples/step_example.json").read_text())


def reset(agent, dealer="dealer_0", cfg=None, mode="training"):
    agent.reset(
        dealer_id=dealer,
        public_config=cfg or PUBLIC_CONFIG,
        seed_bundle=agent_seeds(202, dealer),
        mode=mode,
    )
    return agent


class AgentStubTests(unittest.TestCase):
    def test_a2_examples_both_dealers(self):
        original = copy.deepcopy(PACKET)
        for example in PACKET["examples"]:
            for dealer in ("dealer_0", "dealer_1"):
                expected = example["expected_b_views"][dealer]
                o, result = example["before"][dealer], example["after"]
                self.assertEqual(list(state_key(o)), expected["state_key"])
                self.assertEqual(
                    list(state_key(result["observations"][dealer])),
                    expected["next_state_key"],
                )
                self.assertEqual(result["rewards"][dealer], expected["reward"])
                for cls in (FixedAgent, RandomLegalAgent):
                    agent = reset(
                        cls(allow_unapproved_fixture=True),
                        dealer,
                        PACKET["public_config"],
                    )
                    self.assertIsInstance(agent, Agent)
                    action = agent.act(copy.deepcopy(o))
                    self.assertIs(type(action), int)
                    self.assertIn(action, o["legal_action_ids"])
                    # Replay the recorded transition with its recorded action, not the new proposal.
                    agent.update(
                        copy.deepcopy(o),
                        example["joint_action"][dealer],
                        copy.deepcopy(result),
                    )
        self.assertEqual(PACKET, original)

    def test_replay_rng_and_coverage(self):
        a, cov = run(CONFIG)
        self.assertEqual((a, cov), run(CONFIG))
        self.assertEqual(cov["total_actions"], 3)
        self.assertEqual(sum(v["count"] for v in cov["visits"]), 3)
        self.assertEqual(sum(v["count"] for v in cov["effective_group_visits"]), 3)
        self.assertEqual(fixture(stream(101, "market")), fixture(stream(101, "market")))
        control, market = stream(101, "market"), stream(101, "market")
        b, _ = run(CONFIG | {"agent_seed": 999})
        self.assertEqual(control.random(), market.random())
        for x, y in zip(a, b):
            self.assertEqual(
                x["result"]["feedback"]["order_side"],
                y["result"]["feedback"]["order_side"],
            )
            self.assertEqual(
                x["result"]["feedback"]["outcome"], y["result"]["feedback"]["outcome"]
            )
        self.assertNotEqual(agent_seeds(202, "dealer_0"), agent_seeds(202, "dealer_1"))
        frozen = reset(
            RandomLegalAgent(allow_unapproved_fixture=True), mode="frozen_evaluation"
        )
        frozen.act(a[0]["observation"])
        self.assertTrue(
            frozen.last_exploration
        )  # random baseline remains stochastic; no Q updates

    def test_masks_identity_and_lifecycle(self):
        for cls in (FixedAgent, RandomLegalAgent):
            agent = cls(allow_unapproved_fixture=True)
            with self.assertRaises(RuntimeError):
                agent.act({})
            reset(agent)
            for q in (-2, 2):
                o = observations({"dealer_0": q, "dealer_1": 0}, 2)["dealer_0"]
                for mask in ([0], [8], [1, 3, 7]):
                    for _ in range(100):
                        self.assertIn(agent.act(o | {"legal_action_ids": mask}), mask)
                for mask in ([], [9], [True], [0, 0]):
                    with self.assertRaises(ValueError):
                        agent.act(o | {"legal_action_ids": mask})
                with self.assertRaises(ValueError):
                    agent.act(o | {"dealer_id": "dealer_1"})
            with self.assertRaises(RuntimeError):
                agent.act(observations({"dealer_0": 0, "dealer_1": 0}, 0)["dealer_0"])
        o = observations({"dealer_0": 2, "dealer_1": 0}, 2)["dealer_0"]
        self.assertEqual(
            reset(FixedAgent(allow_unapproved_fixture=True)).act(
                o | {"legal_action_ids": [7, 1]}
            ),
            1,
        )
        with self.assertRaises(ValueError):
            reset(FixedAgent())

    def test_audit_separation_and_mutation_isolation(self):
        captured = []

        class Spy(FixedAgent):
            def update(self, observation, action_id, result):
                super().update(observation, action_id, result)
                captured.append(copy.deepcopy(result))
                result["feedback"]["outcome"] = "mutated"
                observation["q_self_inventory"] = 999

        agents = {
            d: Spy(0, allow_unapproved_fixture=True) for d in ("dealer_0", "dealer_1")
        }
        rows, _ = run(CONFIG | {"agent": "fixed"}, agents)
        for packet in captured:
            self.assertNotIn("cash", json.dumps(packet))
            self.assertEqual(packet["feedback"]["outcome"], "dealer_0")
        for row in rows:
            self.assertEqual(row["result"]["feedback"]["outcome"], "dealer_0")
            self.assertIn("cash_before", row["audit_only"])

    def test_original_arithmetic_and_serialization(self):
        rows, cov = run(CONFIG | {"agent": "fixed"})
        for row, reward in zip(rows, [0.6, 0.9, 1.0]):
            self.assertTrue(
                math.isclose(row["reward"], reward, rel_tol=0, abs_tol=1e-12)
            )
        self.assertEqual(rows[-1]["audit_only"]["cash_after"]["dealer_0"], 4)
        self.assertFalse(rows[1]["observation"]["side_mask"]["bid"])
        with tempfile.TemporaryDirectory() as tmp:
            save(rows, cov, tmp)
            self.assertEqual(
                len((Path(tmp) / "agent_stub.jsonl").read_text().splitlines()), 3
            )
        ex = PACKET["examples"][0]
        agent = reset(FixedAgent(allow_unapproved_fixture=True))
        with self.assertRaises(ValueError):
            agent.update(ex["before"]["dealer_0"], 0, ex["after"] | {"cash": 123})

    @unittest.skipUnless(
        importlib.util.find_spec("numpy"),
        "C planner check requires existing research numpy environment",
    )
    def test_c_planner_consumes_b2_packets_both_seats(self):
        spec = importlib.util.spec_from_file_location(
            "c_reference", ROOT / "docs/design/planner_reference.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for dealer in ("dealer_0", "dealer_1"):
            planner = module.PlannerAgent(allow_unapproved_fixture=True)
            agents = {
                d: FixedAgent(0, allow_unapproved_fixture=True)
                for d in ("dealer_0", "dealer_1")
            }
            agents[dealer] = planner
            rows, _ = run(CONFIG | {"agent": "fixed", "dealer_id": dealer}, agents)
            self.assertEqual(planner.n_steps, 3)
            self.assertEqual(planner.n_arr, 3)
            self.assertTrue(rows[-1]["done"])
            for row in rows:
                self.assertIs(type(row["action"]), int)
                self.assertIn(row["action"], row["legal_actions"])
            # C's own shared example adapter, unchanged from main.
        module.check_packet(PACKET)


if __name__ == "__main__":
    unittest.main()

"""Run from the repository root: python scripts/demo_environment.py --worked."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class FixedQuoteStub:
    def __init__(self, dealer, action):
        self.dealer = dealer
        self.action = action
        self.reset()

    def reset(self):
        self.steps = 0

    def act(self, observation):
        from qd2.env import legal_actions

        if self.action not in legal_actions(observation, self.dealer):
            raise ValueError("stub has no legal action")
        return self.action

    def update(self, before, action, result):
        self.steps += 1


def main():
    from qd2.env import MarketEnvironment, load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/debug.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--worked", action="store_true", help="force the hand-calculated round trip"
    )
    parser.add_argument(
        "--enumerate", action="store_true", help="print initial oracle outcomes instead"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.worked:
        config = replace(config, horizon=2, fee=0.0, inventory_penalty=0.0)
    environment = MarketEnvironment()
    observation = environment.reset(args.seed, config)
    agents = (FixedQuoteStub(0, 0), FixedQuoteStub(1, 8))
    print("DEBUG ONLY: parameters and interface await B/C approval.", file=sys.stderr)
    if args.enumerate:
        for transition in environment.enumerate_transitions((0, 8)):
            print(json.dumps(asdict(transition), allow_nan=False))
        return
    step = 0
    while observation.time_remaining:
        actions = tuple(agent.act(observation) for agent in agents)
        if args.worked:
            result = environment.step_forced(
                actions, side="sell" if step == 0 else "buy", winner=0, price_move=0
            )
        else:
            result = environment.step(actions)
        for agent, action in zip(agents, actions):
            agent.update(observation, action, result)
        print(
            json.dumps(
                {
                    "step": step,
                    "learner": asdict(result),
                    "audit_only": asdict(environment.audit()),
                },
                allow_nan=False,
            )
        )
        observation = result.observation
        step += 1


if __name__ == "__main__":
    main()

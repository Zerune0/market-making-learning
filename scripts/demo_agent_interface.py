"""Run from repository root without installing a package."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qd2.scaffold import run, save  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="FIXTURE/STUB; no market or learning")
    parser.add_argument("--config", default="configs/scaffold.json")
    parser.add_argument("--output", default="results/examples/b2")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rows, coverage = run(config)
    save(rows, coverage, args.output)
    print("FIXTURE/STUB: forced transitions, no simulator or trained model")
    for row in rows:
        print(row["state_key"], row["action"], row["exploration"])
    print("Recorded actions:", coverage["total_actions"])


if __name__ == "__main__":
    main()

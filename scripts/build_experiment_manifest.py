"""Generate or check the P1-B3 planning matrix. No simulator or learner runs."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

from check_accounting_fixtures import proposal_identity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qd2.seeds import NAMESPACE, fingerprint  # noqa: E402

DRAFT = "configs/experiment_draft.json"
OUTPUT = ROOT / "configs/experiment_manifest_draft.csv"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def rows():
    plan = read(DRAFT)
    base = read(plan["environment"])
    learner = read(plan["learner"])
    configs = {p: read(p) for p in ("configs/base.json", "configs/debug.json")}
    identity = proposal_identity(configs, read("fixtures/accounting_cases.json"))
    if plan["proposal_fingerprint"] != identity["proposal_fingerprint"]:
        raise ValueError(
            "A3 proposal changed. Reconcile the draft before regeneration."
        )
    if (
        plan["approved_for_integration"] is not False
        or plan["status"] != "draft_not_runnable"
        or plan["seed_namespace"] != NAMESPACE
        or plan["mixed_model_seat"] != "replicate_mod_2"
        or base != configs["configs/base.json"]
    ):
        raise ValueError("Expected the P1 draft only")
    digest = fingerprint({"plan": plan, "environment": base, "learner": learner})
    public = base["public_config"]
    serial = 0
    for pairing in plan["pairings"]:
        for treatment in plan["exploration"]:
            levels = learner["exploration"]["intensities"][treatment]
            for rep in range(plan["independent_runs_per_cell"]):
                seats = pairing.split("-")
                if pairing == "Model-Q" and rep % 2:
                    seats.reverse()
                run_id = f"{plan['protocol']}-{pairing}-{treatment}-{rep:02d}"
                yield dict(
                    run_id=run_id,
                    status=plan["status"],
                    pairing=pairing,
                    dealer_0=seats[0],
                    dealer_1=seats[1],
                    exploration=treatment,
                    replicate=rep,
                    master_seed=plan["first_master_seed"] + serial,
                    epsilon_start=levels["start"],
                    epsilon_end=levels["end"],
                    horizon=public["horizon"],
                    gamma=public["gamma"],
                    training_episodes=plan["training_episodes"],
                    evaluation_episodes=plan["evaluation_episodes"],
                    budget_status=plan["budget_status"],
                    config=DRAFT,
                    config_sha256=digest,
                )
                serial += 1


def render():
    records = list(rows())
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = render()
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != content:
            sys.exit("Draft CSV differs from current inputs")
    else:
        OUTPUT.write_text(content, encoding="utf-8", newline="\n")
    print(
        f"{len(content.splitlines()) - 1} planned rows. No training or evaluation authorized."
    )

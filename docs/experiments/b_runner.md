# P2-B1 · baseline replay and sampled episodes

Use Python 3.13 with the pinned requirements. Run from the repository root.
For the cross-machine comparison use the exact producer commit
`f2338b3a783934ed9c30b17d9e24afc1079405fa` and the first command.
The following evidence commit adds the examples and comparison sheet.

```sh
python scripts/run_experiment.py --config configs/debug.json --seed 20261221 --attempt B
python scripts/run_experiment.py --config configs/base.json --seed 20261221 --attempt B
python -m pytest -q tests/test_baseline_runner.py
```

Outputs go to `results/baseline_runs/B/<run_id>/`. Use a new alphanumeric
attempt or a fresh `--output` directory to repeat a run. Attempts do not
change the seed stream. Only consume folders with complete metadata and
contiguous raw and summary rows. These checks train no learners.

## Reconciliation

The A1 debug replay uses fixed IDs 0 and 8. The diagnostic seat swap exchanges
initial accounts, actions and winners. The runner checks every dealer row and
both totals under this permutation. A third diagnostic forces the same events
with random legal quotes through A1's explicit fixture API. Those fills cannot
be used to estimate a choice model. All three consume zero market draws.

The [machine sheet](../../results/validation/three_machine_environment.csv)
records B's run. A and C need to supply their own OS, Python patch, dependency
versions and outcomes on the same producer commit. Check discrete events,
masks, inventories, step indices and termination exactly against the
[fixed replay](../../results/examples/p2_b1/fixture/raw.jsonl). Allow absolute
error 1e-10 and zero relative error on amounts and returns. Dealer pairs
are in ID order. Cash after liquidation is 0.75 and 2.75. Discounted
returns are 0.48425 and 2.43675. Report differences before pooling results.

## Sample for C

[Sampled fixed ID 4 against ID 4](../../results/examples/p2_b1/smoke/raw.jsonl)
includes all 50 joint steps. See its [summary](../../results/examples/p2_b1/smoke/summary.jsonl)
and [metadata](../../results/examples/p2_b1/smoke/metadata.json).
The base command also runs random against random. The four independent
market streams each advance once per step. Both agents receive separate
public observations and legal masks before a single joint step. Each update
uses its own dealer ID and a private copy of the shared post-step packet.
The runner verifies each reward against the change in marked wealth less
inventory penalty, with a single final liquidation. See the
[log schema](../design/log_schema.md) for denominators and seed derivation.

The source hash identifies the executable files even outside Git. The
archived examples record the matching producer revision and archive path.
Runtime covers the episode before writing files. These short diagnostics
are excluded from main comparisons and cannot validate the oracle alone.

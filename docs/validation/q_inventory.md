# P3-B3 · Three-step inventory response gaps

[Issue #49](https://github.com/Zerune0/market-making-learning/issues/49) ·
[Per-run estimates](../../results/validation/q_inventory_gap.csv) ·
[Checkpoints and paired returns](../../results/validation/q_inventory_checkpoints.json.gz) ·
[Example ledgers](../../results/validation/q_inventory_trace.csv) ·
[Run plan](../../configs/q_inventory.json)

The fixed-opponent best response gained **0.1115** in expected discounted reward
over the frozen Q policy, averaged equally over 56 training runs. The first
decision contributed 0.0401 and the remaining two contributed 0.0714 (64.1%).
All 56 exact gaps were positive, from 0.0140 to 0.3190. This measures room for
improvement against a specified rival. It gives no equilibrium or collusion test.

## Results

Each row averages four seeds. Q and Oracle are sampled mean returns. Paired is
the mean within-episode difference, Oracle minus Q. Exact uses both policies'
expected values under the same transition law. SE is the sample standard
deviation of the four exact gaps divided by two. First and Later divide the
exact gap by decision time. Columns are rounded independently.

| Start (own, rival) | Fixed rival | Q | Oracle | Paired | Exact | SE | First | Later |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (-2, 0) | narrow | -1.1868 | -1.1178 | 0.0690 | 0.0751 | 0.0191 | 0.0000 | 0.0751 |
| (-2, 0) | wide | -1.0932 | -0.9964 | 0.0968 | 0.0829 | 0.0284 | 0.0000 | 0.0829 |
| (-1, 0) | narrow | -0.1147 | -0.0005 | 0.1142 | 0.1139 | 0.0152 | 0.0462 | 0.0677 |
| (-1, 0) | wide | -0.0920 | 0.0107 | 0.1027 | 0.1187 | 0.0261 | 0.0441 | 0.0746 |
| (0, 0) | narrow | 0.2618 | 0.3062 | 0.0443 | 0.0577 | 0.0059 | 0.0241 | 0.0336 |
| (0, 0) | wide | 0.3534 | 0.4240 | 0.0706 | 0.0567 | 0.0078 | 0.0192 | 0.0374 |
| (1, 0) | narrow | -0.1970 | -0.0794 | 0.1176 | 0.1126 | 0.0162 | 0.0704 | 0.0422 |
| (1, 0) | wide | -0.1376 | -0.0082 | 0.1294 | 0.1188 | 0.0396 | 0.0439 | 0.0750 |
| (2, 0) | narrow | -1.2914 | -1.2256 | 0.0658 | 0.0847 | 0.0247 | 0.0312 | 0.0535 |
| (2, 0) | wide | -1.2247 | -1.0289 | 0.1958 | 0.1941 | 0.0579 | 0.0869 | 0.1072 |
| (-2, -2) | narrow | -1.3269 | -1.1390 | 0.1879 | 0.1491 | 0.0269 | 0.0451 | 0.1040 |
| (-2, -2) | wide | -1.1159 | -1.0200 | 0.0959 | 0.1039 | 0.0298 | 0.0363 | 0.0676 |
| (2, 2) | narrow | -1.2410 | -1.1258 | 0.1152 | 0.1261 | 0.0421 | 0.0610 | 0.0651 |
| (2, 2) | wide | -1.2289 | -1.0344 | 0.1945 | 0.1668 | 0.0242 | 0.0526 | 0.1142 |

### What explains the gap?

- **Later decisions matter.** In 20 of 56 runs the first greedy choice was
  optimal, yet the average remaining gap in those runs was 0.0823. For each
  start, First subtracts the mean optimal action value over the frozen
  policy's greedy ties from the best value. Later is the residual. A separate
  test propagates the frozen state distribution forward and sums discounted
  optimal action losses for each of the three steps.
- **The largest gap was at (+2, 0) against wide, seed 2026122903.**
  With bids disabled the learner chose ID 2 (ask offset 3). The optimal IDs
  0, 3 and 6 all quote ask offset 1. This one decision cost 0.1377 with
  optimal continuation. Later decisions cost another 0.1813. The submitted
  IDs for that same optimal ask received 17, 33 and 48 visits separately.
- **Coverage is incomplete.** Per run, 36.6% of reachable state and ID pairs
  were unvisited on average. After merging disabled-side aliases, the mean
  fraction covered was 61.5%. Rare states, splitting visits across equivalent
  IDs and a constant learning rate can all leave noisy estimates. This design
  does not isolate a causal effect or show convergence.

### Uncertainty

The average sampled gap was **0.1143**. Each CSV row reports `q_se`,
`oracle_se` and `paired_se` using the sample standard deviation of the
corresponding 256 observations divided by 16. The paired SE uses the
differences directly. These errors condition on a trained policy. Training
variability is reported separately in the table. Four seeds per cell give a
limited estimate of it.

The sole negative sampled gap was −0.0192 (paired SE 0.0317) at (0, 0)
against narrow, seed 2026122903. Its exact gap was +0.0415. This run and
every other assigned seed remain in the archive.

## Design and verification

- The [debug fixture](../../configs/debug.json) sets the horizon to three.
  Its recorded actions are mandatory for replay. For adaptive decisions we
  use the [sampled base law](../../configs/base.json) with that horizon and
  seven starting inventory pairs. This preserves the five inventory levels
  and base price and fill processes. Neither shared file changes. These are
  short diagnostics outside the main experiment.
- Dealer 0 trains independently in each cell against A's fixed narrow
  (ID 0) or wide (ID 8) agent. Each seed has 512 training episodes, 1,536
  decisions, learning rate 0.1 and discount 0.95. B2's high exploration
  schedule goes from 0.30 to 0.05 over 1,228 decisions. The endpoint policy
  is saved without selecting on evaluation results.
- Each frozen evaluation starts fresh streams, with epsilon zero, no learning,
  and uniform random selection among exact greedy ties. A missing Q row has
  nine zeros. The oracle uses the smallest optimal ID within its tolerance.
  Only the diagnostic evaluator and oracle have access to the true law.
- Both evaluation arms use the same master seed, run ID, frozen phase,
  episode index and rival. The simulator consumes one draw per stream per
  step. Arrivals, sides and price changes must agree. Allocation uses the
  same uniform draw but the winning dealer can change with quotes. To join
  rows include `role` as well as run, episode, step and dealer.
- The P2-C3 solve is checked against the public and private law, horizon
  and opponent. Its table covers every inventory pair, so the lookup uses
  the actual start. The P3-B2 backward evaluator averages all greedy ties.
  It includes the liquidation in the last reward and sets continuation to
  zero. No additional liquidation is applied.
- The runner and an independent ledger replay checked 86,016 training and
  86,016 evaluation steps. Both dealers stayed within bounds. Fees,
  post-trade inventory exposure, penalties and terminal costs matched
  within 1e-10. All 56 training tables and counts matched the replayed
  updates. All saved checkpoints round-tripped with RNG state intact.

## A and C handoff

The trace contains both dealers for the first training episode and the
first pair of evaluations for seed 2026122901 in every cell. `q_after_execution`
is measured before liquidation. `q_next` is zero after the terminal step.
Training rows include the Q target and updated value for the learner.

For mechanism analysis, look up each gap CSV `run_id` under `runs` in the
gzipped JSON. Each entry contains an agent `checkpoint` and 256 `returns`
pairs in frozen-Q, oracle order. The checkpoint's `policy.rows` stores the
state, nine Q values and nine visits. Match `config_sha256` to `configs`
for the actual simulator envelope. Keep that envelope out of learner
inputs. The agent snapshot is taken at an episode boundary and does not
replace a full runner journal.

The integration replay combined [A's audit at a2b8ebe](https://github.com/Zerune0/market-making-learning/pull/109)
with [C's agent at 234cbe9](https://github.com/Zerune0/market-making-learning/pull/108)
in a separate checkout. All 42 Q cases passed for packets, rewards, Q
updates, logging and freezing. Q resumed with every row unchanged, rejected
all four altered public settings and retained its state on a failed restore.
The first-plan test applies only to C. All 50 Q training rows in F5
contained an update.

The B runner now copies an agent's update payload at each step. The
[proposed model payload](../design/log_schema.md#model-training-records-for-p3-a2-f5)
passed F5 with a temporary adapter. The unmodified model still failed
F1–F5, including 50 missing update records in F5. C must supply the payload
and resolve the planning and restore findings before the joint pilot check.
The Q-only results here do not certify the model learner.

## Reproduce

From the repository root with the pinned Python 3.13 environment, use a
fresh directory for each run.

```sh
python analysis/q_inventory.py --workers 4 --output results/local/p3_b3
python -m pytest -q tests/test_q_inventory.py
```

The three files named `q_inventory*` go under the requested directory.
Its `logs/` subdirectory holds per-step training and frozen-Q records.
Two runs on Python 3.13.18 produced identical CSVs, checkpoint archives
and all 56 decompressed log streams. A repeat with the same seeds checks
reproducibility and contributes no new observations.

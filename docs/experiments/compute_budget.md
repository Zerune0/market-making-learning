# P2-B3 · preliminary compute budget

**Update for A and C, 1 January 2027.** The
[P4-B2 measurements](p4_b2.md#cost-at-1000-training-episodes) include
complete learners and growing restart snapshots at 1,000 training and 100
evaluation episodes. Use those timings for planning. Do not extrapolate
linearly from the 10- or 80-episode tables. The estimates below document
the original assumptions and are retained for reproduction.

**Decision for A and C on 27 December 2026 (Beijing) — uncertain.** In the
illustrative 180-run scenario, B's machine needs an estimated **3.59 hours**
plus **1.08 hours for reruns**, or **4.67 hours total**. Serial analysis
accounts for 3.90 hours including reserve. The largest uncertainty is the
training length. Replanning is the most expensive measured reference
operation per refresh. We still need integrated learner costs and confirmed
machine allocations before assessing the 10 January deadline.

[Issue #47](https://github.com/Zerune0/market-making-learning/issues/47) ·
[Six-cell budget](../../results/performance/compute_budget_v0.csv) ·
[B's measurements](../../results/performance/b_component_timing.csv) ·
[A3 and C3 inputs](../../results/performance/b_handoff_timing.json)

## Scope and reproduction

The [draft](../../configs/experiment_draft.json) leaves both episode counts
unset. The calculation assumes 1,000 training and 100 frozen evaluation
episodes per run, each with 50 joint steps. Three pairings, two exploration
levels and 30 independent seeds per cell give 180 runs. This diagnostic
does not train the matrix or authorize a launch.

```sh
python scripts/build_experiment_manifest.py --check
python -m pytest -q tests/test_compute_budget.py
python scripts/benchmark_b.py --output results/local_budget --episodes 25 --repeats 3 --train 1000 --evaluate 100
```

The tests reconstruct the archived CSV from the recorded measurements.
The last command remeasures on the current host. Its timings will vary.
The C3 sensitivity columns always refer to B's archived Mac measurements.
Supply `--available-hours` only for a confirmed allocation on one machine.

## What B measured

B used a MacBook Air with Apple M4, 24 GB RAM, macOS 27.2.1 arm64 and
CPython 3.13.18. Each serial sample ran 25 complete base-market episodes
after warmup. Values below are medians of three samples. Seed 20261224,
source and configuration hashes are in the component CSV. The seed is held
fixed across time trials to measure comparable work.

| Measured operation | Time | Includes |
| --- | ---: | --- |
| B's market loop | 1.176 ms/episode | Reset, seed generation and 50 fixed joint steps |
| B1 fixed pair | 6.771 ms/episode | Market, both agents, reconciliation and in-memory logs |
| Fixed with JSONL | 7.399 ms/episode | Serialization, file writes and close |
| Fixed with JSONL and B2 journal | 9.985 ms/episode | One SQLite commit per episode |
| Two reference planners | 14.704 ms/episode | Public feedback and JSONL, without learner checkpoint writes |
| Reference refit | 0.225 ms/call | Includes sparse-data fallbacks |
| Reference replan | 1.421 ms/call | Vectorized table rebuild |
| Remaining model work | 8.251 µs/dealer step | Act and update excluding fit and plan |
| Uncached ID 4 solve | 119.013 ms/solve | Separate known-model diagnostic |

The two reference agents together performed 100 refits and 100 plans per
sample. Six fits per sample used fallback. Peak process RSS was **52.41 MiB**
across these workloads. The largest observed ratio of fixed-agent journal
plus JSONL bytes to episodes projects to **36.14 GiB** before retries.
Learner snapshots, analysis outputs and backups require additional capacity.

With each of one and two live workers, the benchmark timed the same four
25-episode jobs with seeds 20261224 through 20261227. Pool startup and
warmup were excluded. Dispatch, computation and file writes were included.
The single-worker to two-worker median wall-time ratio was **1.924** for
journaled fixed policies and **1.937** for two reference planners. Use the
smaller ratio, capped at two. Select a single worker if either workload
slows down. One worker would take an estimated **5.38 reserved hours**.
Sustained throughput still needs a longer pilot.

## Reconciliation with A and C

The input snapshot contains verbatim CSV fields for H = 50 at the study
bounds ±2. Each entry identifies its source commit, file path and SHA-256
of the full original CSV. The snapshot keeps this estimate reproducible if
a later timing run replaces a shared file.

- [A3 on A's M4](https://github.com/Zerune0/market-making-learning/blob/68cc79e489ec74a59c123d7078a05fbf3189b025/results/performance/environment_timing.csv)
  measured three batches of 200 episodes. Median step time was 26.271 µs,
  or 1.314 ms for 50 steps. The complete loop including reset and caller
  checks took 1.391 ms/episode. B's loop has a different host and checks.
  Both measurements are cross-checks. B's fixed runner already includes the market.
- [C3 on Windows](https://github.com/Zerune0/market-making-learning/blob/68cc79e489ec74a59c123d7078a05fbf3189b025/results/performance/planner_timing.csv)
  included both uncached comparisons at H = 50. The original source label
  includes local changes. The [C3 review on B's Mac](https://github.com/Zerune0/market-making-learning/blob/9d515914e37148cdc234f8901aa4cd0004dc0e26/results/performance/planner_timing.csv)
  separately verified all 30 cells. Use only the Mac results in B's two
  alternative planning scenarios.

| Measured C3 solve | Fixed ID 4 cached / uncached | Uniform cached / uncached |
| --- | ---: | ---: |
| C's Windows host | 38.615 / 502.715 ms | 172.179 / 3,599.134 ms |
| B's Mac | 10.288 / 120.172 ms | 46.083 / 976.944 ms |

The baseline uses C's vectorized reference agent, which consumes public
feedback. The known-model oracle has private information. To show sensitivity
to planning cost, replace only the replan time in the baseline with each
cached Mac solve time. There are 180 model dealers across the matrix and
2,001 plans per model dealer including frozen evaluation. The resulting
totals with reserve are **5.27 hours** for ID 4 and **7.69 hours** for
uniform play. These alternatives cannot bound the production learner's
time-varying opponent model. Do not add the oracle costs to the baseline.

## Cost calculation

Let T and E be training and evaluation episodes per run, m the number of
model dealers, F the measured fixed-pair time per episode, R and P the
measured refit and replan times, and U the remaining model time per dealer
step. D is the larger logged episode time minus F, floored at zero. Use
unrounded seconds in the following formulas.

- Training per run is T × F + 2Tm × (R + P) + 50T × [mU + (2 − m) × 0.000050].
  The reference refits at steps 25 and 50. Count the terminal boundary once.
  Each dealer plans initially and after each change before the next decision.
- Frozen evaluation per run is E × F + 100E × 0.000010 + mP. This includes
  one initial plan per model dealer. The evaluation makes no updates.
- Logging per run is (T + E) × (D + 0.005).
- Hours per cell before reserve are [30 × (training + evaluation + logging)
  / effective concurrency + 1,800] / 3,600. Serial analysis is charged once
  per cell. Multiply the sum over six cells by 1.30 for the reserved total.
  Matrix totals, capacity and sensitivity columns repeat across rows.

**Unmeasured allowances** are 50 µs per Q dealer step, 10 µs per frozen
dealer lookup, 5 ms per episode for larger snapshots and 1,800 seconds of
analysis per cell. Keeping baseline policy overhead while adding learning
costs is conservative. The 30% reserve provides extra compute time.

| Pairing, each exploration level | Estimated training s/run | Evaluation s/run | Logging s/run | Reserved hours per 30 runs |
| --- | ---: | ---: | ---: | ---: |
| Q–Q | 11.771 | 0.777 | 9.036 | 0.772 |
| Model–Q | 12.975 | 0.778 | 9.036 | 0.778 |
| Model–Model | 14.180 | 0.780 | 9.036 | 0.785 |

## Capacity and next measurements

The window from noon on 6 January to noon on 10 January 2027 Beijing time
has a ceiling of 96 hours, or 73.85 hours before adding the reserve.
Confirmed machine hours are blank. No capacity from A or C is assumed.
At 10,000 training and 1,000 evaluation episodes, the same assumptions
would imply 11.60 reserved hours. At 100,000 and 10,000 they imply 80.90.
A scenario exceeding the smaller of confirmed hours and the window fails.
All other preliminary scenarios stay uncertain.

1. At [P4-B2](https://github.com/Zerune0/market-making-learning/issues/50),
   replace episode assumptions and marginal costs with paired inventory
   pilots in every cell. Measure Q updates, fits and failures, planning,
   frozen evaluation, checkpoint writes and restores, memory, disk,
   analysis and sustained concurrency.
2. At the P5 restart, repeat on each approved machine with the actual
   manifest, restart overhead, free space and confirmed availability.
   Allocate balanced seeds, use the slowest finish, charge analysis once
   and recompute the reserve before making a deadline commitment.

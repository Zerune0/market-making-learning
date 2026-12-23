# P2-B3 · preliminary compute budget

**Uncertain as of 24 December 2026, Beijing.** The illustrative 180-run
matrix costs **4.66 hours** on B's machine including 30% reserve. This
does not establish feasibility by noon on 10 January. Actual machine hours
and pilot budgets are unknown. The largest assumption is the number of
training episodes. Serial analysis contributes 3.90 reserved hours in this
short scenario. Among measured learning operations, replanning dominates
refitting. The integrated learners, long-run checkpoint sizes and sustained
throughput still need measurement.

## Reproduce the measurements

```sh
python scripts/build_experiment_manifest.py --check
python scripts/benchmark_b.py --output results/local_budget --episodes 10 --repeats 3 --train 1000 --evaluate 100
python -m pytest -q tests/test_compute_budget.py
```

The [component measurements](../../results/performance/b_component_timing.csv)
and [six-cell forecast](../../results/performance/compute_budget_v0.csv)
are a frozen v0 snapshot. The benchmark runs diagnostics only. The train and
evaluate options scale costs without launching the matrix. Use a fresh output
directory for later samples. Supply `--available-hours` only after confirming
the machine allocation. A blank value means unknown.

B used a MacBook Air with an Apple M4, 24 GB RAM, macOS 27.2.1 arm64,
CPython 3.13.18 and the ten pinned dependencies. The timing rows record
seed 20261224, source and input hashes. Pool job j uses seed 20261224 + j
for j from 0 through 3. All workloads use the accepted 50-step base market.
Numbers below are medians of three warmed measurements unless marked otherwise.

| Measured operation | Time | Scope |
| --- | ---: | --- |
| A1 market only | 1.165 ms/episode | Reset, fixed actions and 50 joint steps |
| B1 fixed pair | 6.670 ms/episode | Market, both policies, reconciliation and in-memory logs |
| Fixed with JSONL | 7.332 ms/episode | Includes file close |
| Fixed with JSONL and B2 journal | 9.624 ms/episode | Includes one SQLite commit per episode |
| Two C reference planners | 14.333 ms/episode | Real feedback and JSONL, no learner checkpoint |
| Reference refit | 0.216 ms/call | Includes sparse-data fallback attempts |
| Reference replan | 1.388 ms/call | Vectorized table rebuild |
| Other reference work | 8.12 µs/dealer step | Act and update excluding the two timed calls |
| C1 known-model solve | 117.183 ms/solve | Fixed opponent ID 4, diagnostic only |

Each serial batch uses ten complete episodes. Model measurements use
C's reference defaults, including estimated buy share. Each batch spans
40 refreshes per component across both dealers. Peak process RSS observed
across the benchmark was **51.38 MiB**. Integrated learners may require more memory. The largest fixed-agent JSONL plus database
size per episode projects to about **37.77 GiB** for one matrix before retries.
Growing learner snapshots, analysis files and backups need extra space.

For each pool, run the same four ten-episode jobs with one and two live
processes. Exclude pool startup and warmup. Include dispatch, generation and
file writes. Median wall-time ratios were **1.900** for journaled fixed
policies and **2.030** for the two-reference workload. Bound the smaller
ratio to [1, 2] for effective concurrency **1.900**. This short measurement
cannot rule out throttling. One worker would cost about 5.35 reserved hours.

## Formula and assumptions

The draft allocates 30 seeds per pairing and exploration level. Low and high
share cost proxies. The 1,000 training and 100 frozen evaluation episodes
are illustrative. The draft keeps both official counts unset. The model
refits every 25 training periods and at episode end. At H = 50 the last
period coincides with a scheduled refit. Count each boundary once and
include the initial plan in the two plans per episode.

Let T and E be training and evaluation episode counts, m the number of
model dealers, F the measured fixed episode cost, R and P the measured
refit and replan costs and U the measured remaining model cost per step.
Use seconds throughout. Let D be the larger of the two logged episode
costs less F, floored at zero. The market is already included in F.

- Training per run is T × F + 2Tm × (R + P) + 50T × [mU + (2 − m) × 0.000050].
- Frozen evaluation per run is E × F + 100E × 0.000010 + mP. Allow one initial model plan and no fitting or learning.
- Logging per run is (T + E) × (D + 0.005).
- Reserved hours per cell are 1.30 × [30 × (training + evaluation + logging) / effective concurrency + 1800] / 3600.
- Sum six cell hours once. The matrix total, window and machine allocation columns repeat for context. Do not sum those columns.

The 50 µs Q surcharge per dealer step, 10 µs frozen lookup, 5 ms extra
snapshot allowance per episode and 1,800 s serial analysis per cell are
**unmeasured assumptions**. Adding full learner costs on top of the fixed
policies conservatively retains baseline agent overhead. The 30% reserve
covers reruns and analysis time. It adds no independent observations.

| Pairing | Estimated training s/run | Estimated evaluation s/run | Estimated logging s/run | Reserved hours per 30-run cell |
| --- | ---: | ---: | ---: | ---: |
| Q–Q | 11.670 | 0.767 | 8.750 | 0.771 |
| Model–Q | 12.784 | 0.768 | 8.750 | 0.777 |
| Model–Model | 13.898 | 0.770 | 8.750 | 0.784 |

## Decision and handoffs

From noon on 6 January to noon on 10 January 2027 Beijing time, the maximum
window is 96 hours. This leaves at most 73.85 hours before reserve. Assign
only confirmed availability, compare the slowest machine finish and charge
analysis once. A scenario over capacity fails. All other v0 cases remain
uncertain.

1. Replace B's simulator cross-check with A's [#31](https://github.com/Zerune0/market-making-learning/issues/31) environment timing when released. Reconcile differences with the complete episode measurement to avoid counting the market twice.
2. Compare C's [#63](https://github.com/Zerune0/market-making-learning/issues/63) cached and uncached timings with the reference refresh rate. The known-model diagnostic uses extra information and cannot price a trained agent by itself. Neither timing table was available on main on 24 December.
3. At P4-B2, replace the assumed episode budgets and marginal costs with paired inventory pilot measurements for every cell. Include Q updates, fit failures, replanning, frozen evaluation, full checkpoint writes and restores, sustained memory, storage, analysis and effective concurrency.
4. At the P5 restart, repeat on each approved machine using the actual manifest, restart overhead, free disk and confirmed hours. Reallocate balanced seeds and recompute the reserve before committing to the deadline.

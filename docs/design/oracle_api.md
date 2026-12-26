# P2-C3 · fixed-opponent planning benchmark

[Issue #63](https://github.com/Zerune0/market-making-learning/issues/63) ·
[Oracle](../../src/qd2/oracle.py) · [Uncached reference](../../src/qd2/planning.py) ·
[Measurements](../../results/performance/planner_timing.csv) ·
[Summary](../../results/performance/planner_timing_summary.md)

**Extra-information diagnostic.** This benchmark knows the simulator's true execution law and the opponent's policy. Use it to measure the gap to a best response against that same opponent. Keep private inputs and oracle values out of the learners and exclude these runs from fair learning comparisons.

## 1. Lookups and runner use

From the repository root with `src` on the Python path, the following example solves once and looks up the first decision.

```python
from qd2.oracle import Oracle

oracle = Oracle.from_config("configs/debug.json", opponent=4)
state = (0, 0, 3)
print(oracle.value(*state))  # about 0.829516
print(oracle.action(*state))  # 8
print(oracle.optimal_actions(2, 0, 3))  # [1, 4, 7]
print(oracle.q_values(*state))  # nine values in submitted ID order
```

The state is `(q_self, q_opp, time_remaining)`. Each input must be an integer. The inventories must be in bounds and time must be in 1 through H. Invalid requests raise `ValueError`. The objective is the expected discounted penalized return logged by B's runner. Liquidation enters the last reward once and the continuation at h = 0 is zero.

Use `action_for(observation)` for an A2 observation. Use `as_agent()` in a diagnostic rollout such as the following. The approved debug tape fixes the submitted action IDs, so this example uses the sampled base environment.

```python
from qd2.agents.baselines import FixedAgent
from qd2.env import MarketEnvironment, load_config
from qd2.oracle import Oracle
from qd2.runner import run_episodes

config = load_config("configs/base.json")
oracle = Oracle.from_config(config, opponent=4)
agents = {"dealer_0": oracle.as_agent(), "dealer_1": FixedAgent(4)}
episodes = run_episodes(
    MarketEnvironment(),
    agents,
    config,
    run_id="p2c3-diagnostic",
    master_seed=20261226,
    episodes=2,
    frozen=dict.fromkeys(agents),
)
for _, summary in episodes:
    print(summary["dealers"]["dealer_0"]["discounted_return"])
```

The agent checks the public settings at reset. Only the caller can check the full config hash and ensure that the actual opponent agrees with the solver input. Give a callable opponent the signature `policy(q_opp, q_self, h)` from the opponent's perspective. Its result and any fixed probability vector must have nine finite nonnegative entries summing to one within 1e-12 absolute error. Other accepted forms are a fixed ID from 0 to 8 and `"uniform"`.

### Versioned exports

`export(path)` saves the metadata and one row for every nonterminal state. The [debug table](../../results/validation/oracle_debug_v1.json) contains 75 states and the [base table](../../results/validation/oracle_base_v1.json) contains 1,250. Each row has V, nine Q-values, the chosen ID, optimal IDs and side masks. At the upper bound, bids are disabled and action IDs with the same ask tie. The chosen ID is the smallest ID within 1e-12 of the maximum. Use the saved tie set before rounding for display.

Check `version` (`p2-c3-oracle-v1`), `label`, `config_sha256`, opponent ID 4 and tie rule against `oracle.metadata()` before reuse. The original Windows exports use backslashes in their path labels. The full config digest identifies the input across operating systems. Rebuild for a changed configuration or opponent.

## 2. Caching and independent checks

For a time-invariant opponent, the key is `(q_self, q_opp, action_id, is_last_step)`. Only the final layer liquidates inventory. There are 25 × 9 × 2 = 450 entries at the study size. Each cached row holds a successor inventory pair, its probability mass and the **probability-weighted reward** summed over events leading to that pair. The recursion adds the weighted reward to the discounted continuation multiplied by probability.

For a callable opponent, `time_remaining` replaces the last-step flag. All layers get separate tables. At H = 50 this requires 25 × 9 × 50 = 11,250 entries. Keep the callable deterministic for a given state and time.

The [regression tests](../../tests/test_oracle.py) compare the cached entries with all 328 individual event and price records in A's [transition export](../../results/validation/inventory_transitions.csv), grouped into 28 cases across both laws. They use post-execution inventories, including on terminal steps, and compare aggregated probability and weighted reward. They also check 900 short-horizon Q-values against [A's independent calculation](../../results/validation/inventory_oracle_comparison.csv). These checks use absolute tolerance 1e-12 and zero relative tolerance.

## 3. Reproduce the measurements

```sh
python -m pytest -q tests/test_oracle.py tests/test_planning.py
python scripts/benchmark_planner.py --quick
python scripts/benchmark_planner.py --output results/local/planner_timing.csv
```

Quick mode runs two cells and defaults to a local file. A full run with a custom destination writes only the requested CSV and its sibling summary. Running without options regenerates the published measurements and both versioned tables after all comparisons pass. Use a positive repeat count. For a source snapshot outside Git, supply its verified revision with `--source-revision`. The CSV also records the source and base configuration hashes.

The 30-cell grid uses the base law with bounds ±2, ±4 and ±6, horizons 3, 10, 50, 100 and 200, and two opponents (ID 4 and uniform). Only ±2 is approved for the study. The other two bounds are timing-only scale tests. For every cell the script compares the unrounded state and action values against an uncached solve with absolute tolerance 1e-12. Chosen IDs and tie sets must agree exactly.

The CSV reports separate medians over three cached solves for transition construction, backward induction and total time. Component medians can differ from the median total when added. Speedup divides one uncached time by the median cached time. A separate solve measures peak Python allocations using `tracemalloc`. Lookup times average 100,000 calls with the query indices prepared before timing. They exclude state construction, file I/O and memory tracing.

The [original Windows measurements](https://github.com/Zerune0/market-making-learning/blob/68cc79e489ec74a59c123d7078a05fbf3189b025/results/performance/planner_timing.csv) remain available at the merge commit. That run recorded an uncommitted source state and timed all 30 cached cells. Only 24 had uncached comparisons. The six uniform H = 100 and 200 rows had blank reference fields despite their pass flags. Use the new single-machine measurements for a complete comparison.

## 4. Cost inputs for B

B reran the grid on macOS 27.2.1 (arm64, 10 logical cores, Python 3.13.18) with [source revision 1ab41c0](https://github.com/Zerune0/market-making-learning/commit/1ab41c07023f421d1aec39ef046a3b1cdcc0e845). Across 30 cells, the largest absolute differences in V and Q were both 3.553e-14. The comparisons covered 1,796,850 action values. All chosen IDs and tie sets agreed.

At the study size of 25 states and H = 50, the measured times were as follows.

| Opponent | Build (ms) | Backward (ms) | Cached total (ms) | Uncached (ms) | Speedup | Lookup (µs) | Python peak (bytes) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed ID 4 | 5.065 | 5.223 | 10.288 | 120.172 | 11.68× | 0.291 | 985,804 |
| Uniform | 40.826 | 5.277 | 46.083 | 976.944 | 21.20× | 0.294 | 985,796 |

For ID 4, transition construction and backward induction cost about the same. For uniform play, transition construction took 89% of the cached solve time. Denser opponent support increases the number of branches averaged into each entry.

- **Fixed-model diagnostics.** Solve once for each configuration and opponent. Reuse the plan during frozen evaluation. Fifty lookups take about 15 µs per episode on this host, excluding simulation and logging.
- **Periodic updates.** A fresh solve every K episodes adds approximately the cached total divided by K per episode over a long run. At K = 10 this is about 1.03 ms for ID 4 or 4.61 ms for uniform play. At K = 1 use the full cached total.
- **Updates after training fits.** The [model planner design](model_planner.md) uses `K_fit = 25` and also fits at episode end. In an aligned 50-step training episode, that gives two updates, at steps 25 and 50. Use the next decision after each change to refresh the plan. Count initial planning separately. Frozen evaluation requires no refits.

These timings cover known transitions and time-invariant policies only. Online fitting, screening and estimated-model planning add unmeasured cost. A time-varying opponent requires a separate transition table for each layer. Measure that implementation directly before budgeting the learning runs.

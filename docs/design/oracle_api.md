# P2-C3: Oracle interface and planning cost

Issue: [P2-C3 / #63](https://github.com/Zerune0/market-making-learning/issues/63).
Inputs: [P2-C1](https://github.com/Zerune0/market-making-learning/issues/21) planner, [P2-C2](https://github.com/Zerune0/market-making-learning/issues/62) checks, [P2-A1](https://github.com/Zerune0/market-making-learning/issues/5) simulator, [P2-A3](https://github.com/Zerune0/market-making-learning/issues/31) transition table and simulator timing.
Code: `src/qd2/oracle.py`. Evidence: [planner_timing.csv](../../results/performance/planner_timing.csv) and its [summary table](../../results/performance/planner_timing_summary.md), plus versioned tables [oracle_debug_v1.json](../../results/validation/oracle_debug_v1.json) and [oracle_base_v1.json](../../results/validation/oracle_base_v1.json).

> **Extra-information diagnostic, not a fair learning opponent.** The oracle reads `simulator_private` (the true execution law) and knows the opponent's fixed policy. Use it to measure how far a learner is from the best response to that opponent. Never feed its values to a learning agent, and never report it as a competitor in the learning comparison. A test checks that no other `src/qd2` module imports `oracle` or `planning`.

## 1. Interface for B

```python
from qd2.oracle import Oracle

oracle = Oracle.from_config(
    "configs/base.json", opponent=4
)  # opponent: id, "uniform", nine probs or callable

oracle.value(
    q_self, q_opp, time_remaining
)  # V_h: best expected discounted penalized return
oracle.action(q_self, q_opp, time_remaining)  # greedy id (smallest id among exact ties)
oracle.optimal_actions(
    q_self, q_opp, time_remaining
)  # every id within 1e-12 of the best (boundary aliases)
oracle.q_values(q_self, q_opp, time_remaining)  # nine Q values, by id
oracle.action_for(observation)  # same, from an A2 observation dict
oracle.as_agent()  # OracleAgent for qd2.runner.run_episodes
oracle.metadata()  # version, label, config hash, opponent, horizon, tie rule
oracle.export(path)  # versioned JSON table of every state
```

- **State convention.** `q_self` is the inventory of the dealer the oracle plays (`dealer_0` when used as an agent), `q_opp` the rival's, and `time_remaining` runs from `horizon` down to 1. Requests outside the inventory bounds or `1..horizon` raise `ValueError`.
- **Objective.** $V_h = \max_a \mathbb E[r_h + \gamma V_{h-1}]$ with $V_0=0$ and A3's reward (liquidation only at h = 1). It is the same quantity B's runner logs as `discounted_return`, not raw cash profit (P2-C2 §"Why raw profit is not comparable").
- **Example** (debug config, opponent id 4): `value(0, 0, 3)` = 0.829516, `action(0, 0, 3)` = 8 (quote 3/3), `optimal_actions(2, 0, 3)` = [1, 4, 7]. The bid is disabled at +2, so ids differing only in bid tie.

### Versioned tables

`results/validation/oracle_debug_v1.json` and `oracle_base_v1.json` hold every `(time_remaining, q_self, q_opp)` with `value`, `action_id`, `optimal_ids`, side masks and nine `q_values`. Each carries `version` (`p2-c3-oracle-v1`), `label`, the SHA-256 of the full config envelope, the opponent (id 4) and the tie rule. Later tasks should check `config_sha256` before using a table. A changed config needs a new export, not a reuse.

## 2. Caching

`qd2.planning.solve` (P2-C1, checked in P2-C2) rebuilds every one-step transition at every time layer. Against a **time-invariant** opponent (a fixed id, `"uniform"`, or a fixed nine-entry distribution), the one-step law depends on time only through whether this is the last decision, where the reward includes liquidation. `solve_cached` therefore builds:

- **Cache key:** `(q_self, q_opp, action_id, is_last_step)`, which is 25 × 9 × 2 = 450 entries for the study grid.
- **Entry:** the list of `((q_self', q_opp'), probability, expected reward to the oracle's dealer)`.

A **callable** opponent may depend on time, so its key becomes `(q_self, q_opp, action_id, time_remaining)` and nothing is reused across layers.

**Numerical agreement.** Every cached Q-value is compared with the uncached reference. The tolerance is 1e-12 absolute; the observed maximum is 2.8e-14, at ±6 inventory and H ≥ 50. Policies and tie sets are identical in every compared row. Summation order differs between the two solvers, which accounts for the last-digit differences. Tests repeat the comparison for both configs and three opponent forms, including a time-varying callable.

## 3. Timing benchmark

`python scripts/benchmark_planner.py` (about 2 minutes) runs a grid:
- the base law
- inventory bounds ±2 (the study's 25 states), ±4 (81) and ±6 (169), the last two being timing-only scaled copies
- horizons 3, 10, 50, 100 and 200
- opponents fixed id 4 and uniform over nine ids

Each row records:
- **Dimensions:** states, layers, 9 own ids, opponent support, cache entries and cached branch rows
- **Times:** transition construction, backward induction, total cached solve (median of 3) and uncached solve, plus the speed-up
- **Lookups:** mean policy-lookup time over 100,000 calls
- **Memory:** Python allocation peak of one solve (`tracemalloc`, measured separately from the timed runs)
- **Agreement and machine:** maximum Q difference, policy identity, Python, platform and core count
- **Code revision:** marked `+uncommitted` if source files differed from it

The uncached reference runs for every fixed-opponent row and for uniform rows up to H = 50; beyond that it takes minutes.

Measured shape of the cost, which holds on any machine (exact numbers are in the summary table):
1. **Transitions dominate cached solves** at the study size: building the 450 entries costs more than all 50 backward layers combined.
2. **Cached solve time grows with states × horizon**, and uncached roughly with states × horizon × opponent support. The speed-up therefore grows with H: about 13× (fixed) and 21× (uniform) at 25 states and H = 50.
3. **Policy lookups take about 0.5 µs**, so acting from a finished plan costs nothing next to the simulator's ~26 µs per step (P2-A3, Apple M4).
4. **Memory is small:** under about 1 MB of Python allocations at the study size.

## 4. Compute-budget options for B

At the study size (25 states, H = 50), one known-model solve took 0.039 s (fixed opponent) to 0.17 s (uniform opponent) on the Windows machine recorded in `planner_timing.csv`. A 50-step episode of the simulator alone costs about 1.3 ms on A's Apple M4 (P2-A3: 26 µs × 50). The two figures come from different machines, so treat ratios between them as rough. Options for how often the oracle or planner replans:

| Option | Planning cost per episode | Fits when |
| --- | --- | --- |
| Solve once per configuration and opponent (oracle diagnostics) | One solve total, then lookups | **B's learning diagnostics.** The opponent is fixed, so nothing changes between episodes |
| Replan at each episode end | 1 solve per episode (tens of times the simulator cost of the episode) | The planner's model changes slowly |
| Replan every K episodes | 1/K solve per episode | Cost must stay close to simulator cost; K in the tens to about 100 brings planning to roughly 1× simulator time |
| Replan when the fit changes (P1-C2 dirty flag, `K_fit` = 25 decisions) | 1 solve per refit, at most 2 per 50-step episode | The P3 learner; the default in `model_planner.md` |

**What this does not measure.** Online fitting (P3-C1: the MNL MAP fit, Beta counts, screening) and estimated-model planning (P3-C2) add cost that is not measured here.

The P3 planner uses a **state-conditioned, time-varying** opponent model. It is a callable opponent, so the cache cannot be reused across layers, and with a dense nine-id distribution the pure-Python solve took about **1.4 s at H = 50** on a Linux reference machine (about 2.5× faster than the Windows machine above), because all 50 layers × 450 entries are rebuilt. C2's vectorized numpy reference (`docs/design/planner_reference.py`) does the same planning in about 2 ms at H = 50 (P1-C2 §5.1), so P3-C2 should use that implementation pattern. B's preliminary budget should treat this pure-Python figure as an upper bound, not as the P3 planner's cost.

## 5. Sign-off against A's transition export

P2-A3's `inventory_transitions.csv` (328 branches, 28 cases) was reproduced with `qd2.planning.KnownModel.branches`, which the cached table is built from. Probabilities match exactly, rewards to 4.4e-16, and inventories, terminal flags and liquidation to zero all agree. This was recorded in the P2-A3 review. The cached solver adds no new transition logic: it averages the same branches over the opponent's distribution once instead of once per layer.

## 6. Limits

- Timing comes from one machine per run. The CSV records which, and numbers from different machines should not be mixed in one comparison.
- Scaled inventory grids (±4, ±6) are timing-only. The study's approved configs use ±2.
- Only the base law is timed. The debug law (H = 3) is a fixture, not a scale point.

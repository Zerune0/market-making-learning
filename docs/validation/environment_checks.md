# P2-A3: Inventory transitions, oracle reconciliation and simulator cost

Task: [P2-A3 / #31](https://github.com/Zerune0/market-making-learning/issues/31).
Checks executed on **2026-12-24 ET**. The simulator/configuration source for the
transition export and timing run is `2eeefa4ee5cc56434fc63d67555b64d2570998a1`.
The new checking scripts and exact input/output hashes are recorded in the
corresponding JSON evidence files. Accepted base/debug configurations are unchanged.

## Results and handoff

| Check | Executed scope | Result |
| --- | --- | --- |
| Event probabilities and both dealer ledgers | 14 scenarios in each of base/debug; 328 supported event branches | Pass; maximum probability difference 0; maximum ledger difference 1.16e-14 |
| Independent short-horizon oracle | All 25 inventory pairs, 9 own actions, horizons 1 and 2, both configurations; 900 action values | Pass; maximum difference 2.23e-16 |
| C2 saved oracle targets | Complete 180 arithmetic rows and 5 H=50 policy values | Pass within numerical/serialization tolerances |
| C2 integrated Monte Carlo reproduction | 5 initial states, 2,000 episodes each, H=50; 500,000 sampled steps | All 185 output rows pass; CSV byte-identical to C's supplied evidence |
| Simulator measurement | H=10/50/100, 200 episodes and 3 fresh-process repetitions per horizon | 96,000 timed steps; separate identical 96,000-step memory workload |

**B:** use [environment_timing.csv](../../results/performance/environment_timing.csv)
and [timing metadata](../../results/performance/p2_a3_timing_metadata.json).
These measure the simulator, not complete learner training or the production matrix.

**C:** use [inventory_transitions.csv](../../results/validation/inventory_transitions.csv),
[independent action values](../../results/validation/inventory_oracle_comparison.csv)
and [C2 reconciliation](../../results/validation/c2_oracle_reconciliation.csv).
All checked rows passed; no unresolved discrepancy was found in this scope.
Publishing this evidence is a review handoff, not a claim that B/C reviewed it.

## Independent transition checks

`scripts/check_inventory_transitions.py` uses A3's independent Decimal ledger
in `scripts/check_accounting_fixtures.py` to compute cash, inventory, marked
wealth, fees, holding penalties and terminal liquidation. It does not derive
expected rewards by calling the simulator's ledger or C's planner recursion.
Event probabilities come from the independent A3 choice formula: remove
disabled dealer sides, retain outside weight 1, normalize remaining weights,
then multiply by arrival, customer-side and independent price-move probabilities.
No-arrival and outside rejection remain distinct events.

For each supported event, compare that reference with:

1. The real environment's `enumerate_transitions` probability, reward and next state.
2. C's `KnownModel.branches` probability, reward and pre-liquidation inventory.
3. A separate `reset_fixture` / `step_forced` execution and its full two-dealer ledger.

Forced executions consume zero RNG draws. They check arithmetic; they are not
Monte Carlo samples. The debug transition export describes its underlying
probability law, independently of the three-step deterministic replay tape.

The 14 cases cover neutral inventory; each dealer separately at +2 and -2;
both dealers at +2 and both at -2; opposite boundaries in both orders; interior
holdings; and terminal flat, opposite/reversed-boundary and interior states.
Each case includes all positive-probability no-arrival, outside-rejection and
legal winning-dealer outcomes crossed with supported price increments. Masks
remove impossible winners. When both dealers are at +2, a customer sell must
use the outside option; at -2, the same holds for a customer buy.

Probability mass must sum to one within absolute tolerance `1e-12` separately
for every case/configuration. Cash, wealth and reward comparisons use `1e-10`;
integer inventories, remaining time and terminal flags must match exactly.

### Reading the transition table

Each row is an **event branch**, not an already aggregated next-state row.
Sum probabilities when several rows reach the same inventory pair. Rewards
are realized currency for that branch, not probability-weighted contributions.
Compute expected reward as `sum(probability * reward_i)`.

`q_0/q_1`, `cash_0/cash_1`, `reference_price` and `time_remaining` describe the
pre-trade state. Actions use the merged nine-ID mapping. Dealer suffixes `_0`
and `_1` preserve reward ownership. Empty CSV side/outcome cells represent
`null` on no-arrival rows; `no_trade` explicitly denotes outside rejection.

`inventory_after_execution_i` is q-prime **before terminal liquidation**.
It is the inventory used for the holding penalty and C's branch representation.
`inventory_after_step_i` is the actual next environment inventory, zero on the
terminal step. Both remain in the table to avoid a false mismatch between C's
pre-liquidation branch and A's returned terminal state. Pre/post-liquidation
cash and wealth, fee, penalty, liquidation adjustment and reward are separate.

For example, start with S=100, cash `(7,-3)`, inventories `(2,-2)`, one step
remaining, no arrival and price increment -1. Initial wealth is `(207,-203)`;
wealth before liquidation is `(205,-201)`. Each holding penalty is 0.4 and
each liquidation adjustment is -0.4. Rewards are therefore `(-2.8,1.2)`.
Closing cash is `(204.6,-201.4)` and inventory becomes `(0,0)`. There is no
transaction fee without a fill; liquidation enters the reward exactly once.
This literal arithmetic case and individual buy/sell cases are regression tests.

## Oracle comparison and C2 evidence

The short-horizon reference explicitly sums one- and two-period outcome trees
using A's ledger, including the single final liquidation charge, gamma=0.95
and zero continuation after termination. It does not reuse C's solver.
The opponent holds action ID 4 (bid/ask offsets 2/2); inventory-side disabling
still applies. All own nine actions and all 25 inventory pairs are included.
The expected continuation can omit reference price under the accepted
translation-invariant, independent zero-mean price increments.

C's supplied table is pinned to PR [#98](https://github.com/Zerune0/market-making-learning/pull/98),
head `29df59f33e743c3e87e413643693ba6319c69a85`, and retained verbatim in
[the reference fixture](../../fixtures/references/p2_c2_oracle_mc_checks.csv).
The checker rejects missing, duplicated or failed C2 rows. Arithmetic targets
use absolute tolerance `1e-12`. The five saved H=50 targets are independently
recomputed with A3's fixed-opponent oracle; tolerance `5.1e-7` accommodates
C's six-decimal CSV serialization. This is a dynamic response to one frozen
opponent, not the dynamic game's competitive equilibrium or the static Nash.

A separate execution reran C's script with its original seeds and 2,000
episodes from each of `(0,0)`, `(-2,2)`, `(2,-2)`, `(2,2)` and `(-1,1)`.
It used C2's exact script with the integrated runtime at `2eeefa4`; all ten
executed script/runtime/config files match merged main
`04b64d2c6bfb27a5f69092c0722f1089a04144ed`. This version distinction matters:
C2's older branch did not yet contain B2's added checkpoint interfaces.

[The rerun CSV](../../results/validation/c2_reproduced_checks.csv) is byte-identical
to C's supplied 185-row CSV. Its largest absolute Monte Carlo z-score is 0.809
under C's declared three-standard-error check. Means and standard errors are
retained, including negative returns at boundary starts. This is a same-seed
integrated reproduction, not a new independent statistical sample, converged
learning experiment, or full training rerun. Version, source hashes, episode
counts and output hashes are in
[the reproduction record](../../results/validation/p2_a3_c2_reproduction.json).

## Measured simulator cost

Machine: Apple M4, 10 physical/10 logical cores, 32 GiB installed RAM;
macOS 26.7.3 arm64; CPython 3.13.5. CPU/core/RAM values were read from `sysctl`.
Installed RAM is hardware metadata, not measured process memory consumption.

Each repetition uses a fresh timing subprocess and a separate fresh memory
subprocess. Each warms up for 10 full episodes, then measures 200 full episodes.
Processes run serially. All repeats use the same seeded workload, action 4 for
both dealers and B's four named environment RNG streams, master seed 20261224.
Derived configurations vary only horizon and diagnostic/review metadata;
both approval flags are false. Full effective configs are saved in metadata.

| Horizon | Measured steps per repetition | Median microseconds/step | Range of total step seconds | Maximum process peak MiB | Maximum Python traced peak bytes |
| --- | --- | --- | --- | --- | --- |
| 10 | 2,000 | 26.884 | 0.052693–0.053902 | 23.80 | 51,608 |
| 50 | 10,000 | 26.271 | 0.261982–0.263304 | 23.83 | 51,832 |
| 100 | 20,000 | 26.264 | 0.523455–0.530827 | 23.75 | 51,832 |

These are three repetitions per horizon, with 96,000 measured steps plus
4,800 warm-up steps in each of timing and memory modes. The CSV retains all
repetitions, step counts, elapsed seconds, seeds, hardware and config versions.

`step_seconds` measures actual `env.step` calls with normal internal audit
construction. It excludes reset, seed derivation, caller validation and all
agent/runner/fit/planning, external logging and checkpoint work. Reset time is
reported separately. `loop_seconds` also includes seed derivation and caller
checks. Imports and warm-up are outside these elapsed measurements. Clock-call
overhead is not subtracted, and timing runs have no tracemalloc instrumentation.

`process_peak_rss_bytes` is the timing process's measured lifetime resident
memory high-water mark, including imports and warm-up; it is not a memory
increase or a peak restricted to the timed interval. macOS bytes and Linux KiB
are converted explicitly; unsupported platforms leave this field empty.
`python_traced_peak_bytes` is a separate tracemalloc worker's Python allocation
peak after warm-up/reset_peak, including its still-live baseline. Tracking starts
before environment creation. It excludes untracked native allocations and is
not interchangeable with process RSS. Timing/memory workload signatures must
match before a row is accepted.

These local fixed-policy timings are not a production-matrix forecast. Different
machines, quotes, implementations, fitting/planning frequency, logging and
checkpoint workloads can change cost. A fast simulator does not establish that
the model-based learner or full experiment pipeline is fast.

## Reproduce

From this PR's repository root, the two new CLIs require only the standard library:

```sh
python -S scripts/check_inventory_transitions.py --source-revision 2eeefa4ee5cc56434fc63d67555b64d2570998a1
python -S scripts/measure_environment.py --horizons 10 50 100 --episodes 200 --warmup-episodes 10 --repeats 3 --seed 20261224 --source-revision 2eeefa4ee5cc56434fc63d67555b64d2570998a1 --cpu-model 'Apple M4' --physical-cores 10 --logical-cores 10 --ram-bytes 34359738368 --hardware-source 'sysctl CPU/core/RAM queries on the measured Mac'
```

The timing command above records the actual measured Mac. On another machine,
replace those hardware arguments with its measured values or omit them to
leave unavailable details empty. Do not label another CPU as this Mac. Use the
actual simulator/config revision when sources change; the scripts also save
their executed source hashes. Repeat timing values need not be identical.

To repeat the integrated C2 run, use merged revision `04b64d2` (or this PR,
whose relevant C2/runtime/config files are identical) and the pinned project
test environment:

```sh
python -m pip install -r requirements.txt
python -u scripts/check_oracle_mc.py --episodes 2000 --output results/local/p2_a3_c2_reproduction.csv
python -m pytest -q
python -m pip check
python -m ruff check .
python -m ruff format --check .
```

Local validation against the integrated main plus this change passed **239 tests**,
Ruff lint/format checks (61 Python files), and `pip check` with the pinned dependencies.
These are executed local results; GitHub CI and teammate review remain separate checks.

The C2 reproduction uses NumPy through the project environment; the standard-library
claim applies only to the two new A3 CLIs. Regression coverage includes literal
ledger examples, injected probability/reward failures, duplicate C2 evidence,
independent short-horizon construction, timing/memory workload equality and
rejection of a forced debug replay as a stochastic timing substitute.
This evidence validates the stated cases and version; it is not a formal proof
of the simulator or approval of future model/data changes.

# P2-A2: Static payoffs, Nash candidates and probability validation

Task: [P2-A2 / #30](https://github.com/Zerune0/market-making-learning/issues/30).
Simulator/config source: `c21a6fba45f488daf55aa0606f8f1c94606c7e9b`.
This is the **static no-inventory game** authorized by the research design. It
is not the dynamic inventory game's equilibrium, a learned-policy result, or a
real-market competition claim. Base and debug remain unchanged and accepted;
the derived one-period simulation settings are explicitly diagnostic-only.

## Results and interpretation

Payoffs below are expected currency **per dealer per period**, including periods
with no arrival. They are not cash balances, conditional-on-fill profits, or
H=50 discounted returns. All nine action IDs use `3 * bid_index + ask_index`.

| Source law | Pure Nash IDs | Nash bid/ask offsets | Profit per dealer | Joint-profit maximizing IDs | Joint optimum bid/ask offsets | Maximum total profit |
| --- | --- | --- | --- | --- | --- | --- |
| Base v2, sensitivity 1.0 | (0, 0) | Both 1/1 | 0.161075583789 | (4, 4) | Both 2/2 | 0.332301774228 |
| Debug v2 underlying law, sensitivity 0.5 | (8, 8) | Both 3/3 | 0.364102624237 | (8, 8) | Both 3/3 | 0.728205248475 |

These are the complete pure-Nash and joint-maximizer sets on the specified grid,
within absolute payoff tolerance `1e-12`. Base's joint optimum yields
0.166150887114 to each dealer, but either can gain **0.019842750888 per period** by
unilaterally switching to ID 0 while the other keeps ID 4. Thus the base joint
optimum is not Nash. Debug's two benchmark sets happen to coincide; that does
not make joint-profit maximization a Nash solver in general.

The base static Nash offsets differ from the earlier dynamic fixed-opponent
oracle's flat-inventory offsets. That oracle includes inventory costs and future
state transitions against a specified rival policy. These are different games
and objectives, not conflicting calculations. A static joint optimum is not an
upper bound for every dynamic inventory statistic.

## Independent payoff derivation

Let `p = 0.8` be the arrival probability, `s = 0.5` the conditional probability
that the customer buys, `f = 0.05` the fee, and `alpha = 0` the fill intercept.
Offsets are `[1, 2, 3]`; sensitivity beta is 1.0 for base and 0.5 for debug.
For the side hit by the customer, dealer i's weight is
`w_i = exp(alpha - beta * offset_i)` and the outside weight is 1.

- No arrival has probability `1-p` and both payoffs zero.
- A customer buy has mass `p*s` and uses **ask** offsets. A customer sell has
  mass `p*(1-s)` and uses **bid** offsets.
- Conditional on that side, winner probabilities are `w_0 / (1+w_0+w_1)` and
  `w_1 / (1+w_0+w_1)`; outside rejection is `1 / (1+w_0+w_1)`.
- Only the winner earns `offset - f`; the other dealer earns zero. An outside
  rejection earns neither dealer anything. There is one winner at most.

The seven disjoint categories are no arrival plus buy/sell crossed with
dealer 0/dealer 1/outside rejection. Their unconditional probabilities sum to
one. Aggregate no execution includes both no arrival and outside rejection;
those causes remain separate in the saved tables.

For both dealers quoting 2/2 in the base law, a given dealer's conditional fill
probability on either side is `exp(-2)/(1+2*exp(-2))`. Its unconditional expected
profit is therefore `0.8 * (2-0.05) * exp(-2)/(1+2*exp(-2))`, or
0.166150887114. At S=100, a customer buy from that dealer pays ask 102:
cash becomes 101.95, inventory -1 and marked wealth 1.95. Closing that position
at 100 with zero liquidation cost leaves cash 1.95. A customer sell at bid 98
instead gives cash -98.05, inventory +1 and the same wealth/profit 1.95.
This diagnostic charges the fee once and has no holding penalty or liquidation
cost; it does not replace A3's dynamic terminal convention.

`src/qd2/benchmarks.py` computes these event probabilities and payoffs without
calling simulator allocation, ledger or planner recursion code. A separate
45-digit Decimal side formula checks every payoff in both 81-cell tables.
For each cell, each dealer's nine possible actions are searched with the rival
held fixed. The largest gain determines pure Nash; the sum of both payoffs
independently determines the joint optimum. All ties are retained.

A game with no pure Nash yields no reported Nash pair, an explicit status in
the summary, and the complete best-response-gap table. The code does not choose
a high-profit pair in its place or silently run a mixed-strategy solver. A
nine-ID cyclic-game regression exercises that case. A mixed solver would require
a separate team decision if this occurs in a future admitted setting.

## Checking the actual simulator

The source configs are copied in memory into a named `static-no-inventory`
diagnostic. Its horizon is one, both dealers start with cash/inventory zero,
price increments are zero, inventory penalty and liquidation cost are zero,
and both approval flags are false. Arrival, customer side, fill law, fee,
quote grid and outside option remain exactly the source values. Debug's forced
replay is removed: its Monte Carlo uses the **underlying stochastic law**.
The full effective diagnostic config is saved in the summary.

The inventory simulator still enforces its bounds. Starting flat with at most
one execution means those bounds cannot bind in these isolated trials. Closing
at the unchanged reference price for zero cost yields the static trade edge
as the simulator's actual reward. Each next trial starts flat; no persistent
inventory state, penalty, price exposure or discounted continuation is modeled.
Thus no production mask, reward formula or accepted config is modified.

For all 81 joint actions in each source law, the independent seven-event table
is compared with `enumerate_transitions` from the real environment. Maximum
probability error is `5.56e-17`; maximum reward error is `2.89e-15`, below the
absolute tolerances `1e-12` and `1e-10` respectively. All event masses sum to one
and terminal inventories close to zero.

Monte Carlo then runs **10,000 independent real `MarketEnvironment.step`
trials per pair per config** at the six predeclared pairs `(0,0)`, `(4,4)`,
`(8,8)`, `(0,8)`, `(8,0)` and `(2,6)`: **120,000 trials total**. Each reset uses
B's `qd2-v1` derivation, master seed `20261224`, benchmark/action-specific run ID
and trial index. Every sampled step consumes one draw from each of arrival,
side, allocation and price. No outcomes are forced and no private simulator
state is patched. Each ledger is checked for zero final inventory, zero
penalty/liquidation cost and reward equal to closing cash.

Twelve metrics per pair/config give 144 checks: seven event frequencies, two
aggregate dealer fill frequencies, aggregate no execution and two dealer mean
profits. CSV rows record sample counts, expected/observed values, errors, both
model and empirical standard errors, seeds and uncertainty intervals.

Frequency intervals are marginal 95% Wilson intervals; profit intervals are
approximate marginal 95% normal intervals using empirical variance. They are
**descriptive, not 144 simultaneous tests**. Ten of these marginal intervals
exclude the exact expectation in the saved run; these rows remain visible.
Pass/fail instead uses a declared two-sided bounded Bernstein threshold with a
1% family error budget across all 144 predeclared checks. With variance v,
outcome range R, n trials and `x=log(2*144/0.01)`, the absolute error threshold is
`sqrt(2*v*x/n) + 2*R*x/(3*n)`, plus numerical tolerance `1e-10`.
The variance and range come from the independently enumerated event law.
Under the stated independent-trial model the union bound controls false alerts;
this is sampling evidence using pseudorandom draws, not a formal proof.

**All 144 checks passed**; the largest observed error was 0.514 times its
simultaneous threshold. The original seed and every result are retained,
including marginal interval misses. A failed check writes its evidence and
returns a nonzero exit; it is not dropped or automatically retried.

## Reproduction and artifacts

From the repository root, no third-party package is needed for the benchmark:

```sh
python -S scripts/static_benchmarks.py --samples 10000 --seed 20261224 --source-revision c21a6fba45f488daf55aa0606f8f1c94606c7e9b
```

The run took 13.57 seconds on the recorded Mac/CPython 3.13.5 environment. This
includes reset, enumeration, simulation, ledger audit and output preparation;
it is not a production-learning runtime forecast. `--source-revision` identifies
the owning simulator/config revision, while SHA-256 values identify the exact
benchmark scripts and source files executed. Do not reuse the recorded revision
for modified simulator/config sources.

- [static_payoffs.csv](../../results/validation/static_payoffs.csv): 162 cells,
  both dealer payoffs, total profit and all seven probabilities, tagged by law.
- [equilibrium_candidates.csv](../../results/validation/equilibrium_candidates.csv):
  all 162 cells with both best-response ID sets, unilateral gaps and separate
  Nash/joint-maximum flags. This is not only a list of favorable candidates.
- [unilateral_deviations.csv](../../results/validation/unilateral_deviations.csv):
  all 18 own-action alternatives for each reported Nash pair (36 rows total).
- [probability_checks.csv](../../results/validation/probability_checks.csv): all
  144 sampling checks with uncertainty and pass/fail.
- [p2_a2_static_summary.json](../../results/validation/p2_a2_static_summary.json):
  effective settings, fingerprints, exact-check errors, equilibrium sets, seeds,
  commands, runtime, machine and output hashes.

Functional checks use the repository's pinned test environment:

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python -m pytest docs/design/planner_reference.py -q
python -m ruff check .
python -m ruff format --check .
```

Validation on 2026-12-24 ET passed **197 repository tests**, plus **8 separate
C reference tests**, after installing the exact repository dependency pins.
Dependency, Ruff lint and format checks also passed.

Focused tests cover independent Decimal arithmetic, all unilateral deviations,
player swaps, conditional customer-side action coordinates, zero-arrival ties,
negative payoffs with high fees, invalid inputs, a no-pure-Nash game, real
simulator compatibility, seeded sampling reproducibility, zero-variance cases
and preservation of failed evidence. Teammate review of the candidate/deviation
tables remains the PR review step; automated checks do not stand in for that
review. These findings validate this discrete static model only.

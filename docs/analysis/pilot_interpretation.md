# P4-C2: pilot interpretation and model-planning diagnostics (provisional)

Issue #66. Owner: C. Reviewer: B.

> **Status: rehearsal, not pilot data.** B's formal pilot batches (P4-B1 #15,
> P4-B2 #50) had not been delivered when this memo was written: B's PR #116
> says execution is pending and A's P4-A2 audit (PR #118) says the same. So
> every number below comes from **C's rehearsal of B's pilot plan**: B's own
> runner (`qd2.pilots.run_pair`), B's folder layout and manifest, but its own
> run IDs (`crehearsal-…`) and seeds. Nothing here is a pilot result, and
> nothing here is a main result. When B's batch arrives, the same analysis
> runs on it unchanged:
>
> ```
> python analysis/pilot_interpretation.py --pilot results/pilots/<attempt> --label pilot_batch_0
> ```
>
> and this memo is rewritten from `results/pilots/interpretation/pilot_batch_0/`.

## 1. What was run

| Market | Pairings | Seeds | Training episodes | Frozen episodes | Settings |
| --- | --- | --- | --- | --- | --- |
| No inventory (`no_inventory_diagnostic`, horizon 1) | Q-Q, Model-Q, Model-Q seat swap, Model-Model | 3 | 100 | 50 | B's P4-B1 plan, unchanged |
| Inventory (`inventory_smoke`, horizon 50) | Q-Q, Model-Q, Model-Model | 3 | 80 | 8 | one P4-B2 cell: high exploration, K_fit 25 |

Both learners use B's pilot settings: ε from 0.30 to 0.05 over 80% of
training decisions, Q step size 0.1, model K_fit 25, κ 0.5, ζ 0.99. The other
P4-B2 cells (low exploration, K_fit 50, other lengths) need B's unmerged
P4-B2 code. P4-B2 has no inventory seat swaps, so none were run.

Two seed sets were run with the same plan:

- **Main set** (`c_rehearsal`, seeds from 2027010200): the basis of this memo.
- **First set** (`c_rehearsal_first_seeds`, seeds from 2027010100): run first,
  kept because it disagrees with the main set (section 4). Its no-inventory
  runs use the same seeds as A's P4-A2 rehearsal, so they are not independent
  of A's numbers; the main set was moved to its own seeds for that reason.

All numbers describe the **frozen evaluation** (learning and exploration off)
and are attributed **by learner** (Model or Q), never by seat. Per-run
standard errors are over frozen episodes. Pooled values use one value per
random stream (a run and its seat swap are one stream, because they share a
seed), with a t interval over the three streams. With three streams these
intervals are wide by design: the pilot shows the direction of each seed, it
is not powered to rank learners.

## 2. Integrity before interpretation

The issue asks to reconcile coverage and accounting flags before releasing
any interpretation. Both seed sets passed every check:

| Check | Result (each seed set) | Source |
| --- | --- | --- |
| P4-C1 integrity: status, `frozen_verified`, manifest, row counts, unique and contiguous keys, frozen invariants, training update records, **replay of the frozen evaluation** | 21 of 21 runs pass | `analysis/prediction_diagnostics.py` (`validate_all`) |
| Episode summaries rebuilt from raw rows (profit, reward, fills, mean q², boundary occupancy; 1e-9) | 21 of 21 runs pass | `check_summaries` in `analysis/pilot_interpretation.py` |
| A's independent accounting audit (P4-A2, PR #118 at 8c8d27b, not merged) | 212 of 233 checks pass. The other 21 (one per run) are the configuration rule "run ID is not in any committed plan", which a rehearsal breaks by design. Actions and masks, wealth and rewards, market events, decision order, summaries, restart journals, frozen evaluation and benchmark kernel pass for all 21 runs | `scripts/audit_pilots.py --pilot-logs` from PR #118 |
| Illegal actions, all seats, training and frozen | 0 | `illegal_actions` |

Any failed check makes the analysis stop and write nothing (tested).

## 3. Pairing comparison (main set)

Seed level: each seed is one point. In Q-Q and Model-Model both seats of a
seed belong to the same learner, so they are averaged first; a seat swap is
its own group. The table shows the mean over the 3 seeds and the range over
seeds in brackets (`pilot_seed_level.csv`; per-seat values are in
`pilot_summary.csv`).

| Market | Pairing | Learner | Seats per seed | Raw profit | Penalized return | Quoted spread | Executed spread* | Fills | Mean q² | Boundary occupancy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No inventory | Q-Q | Q | 2 | 0.14 [0.10, 0.16] | 0.14 [0.10, 0.16] | 3.50 [2.50, 5.00] | 2.80 [2.00, 4.40] | 0.13 [0.06, 0.17] | 0.13 [0.06, 0.17] | 0.00 [0.00, 0.00] |
| No inventory | Model-Q | Q | 1 | 0.10 [0.04, 0.17] | 0.10 [0.04, 0.17] | 3.33 [2.00, 4.00] | 2.00 [2.00, 2.00] | 0.11 [0.04, 0.18] | 0.11 [0.04, 0.18] | 0.00 [0.00, 0.00] |
| No inventory | Model-Q (swap) | Q | 1 | 0.13 [0.12, 0.15] | 0.13 [0.12, 0.15] | 4.00 [2.00, 6.00] | 3.33 [2.00, 6.00] | 0.11 [0.04, 0.16] | 0.11 [0.04, 0.16] | 0.00 [0.00, 0.00] |
| No inventory | Model-Q | Model | 1 | 0.17 [0.15, 0.21] | 0.17 [0.15, 0.21] | 2.00 [2.00, 2.00] | 2.00 [2.00, 2.00] | 0.18 [0.16, 0.22] | 0.18 [0.16, 0.22] | 0.00 [0.00, 0.00] |
| No inventory | Model-Q (swap) | Model | 1 | 0.16 [0.13, 0.17] | 0.16 [0.13, 0.17] | 2.00 [2.00, 2.00] | 2.00 [2.00, 2.00] | 0.17 [0.14, 0.18] | 0.17 [0.14, 0.18] | 0.00 [0.00, 0.00] |
| No inventory | Model-Model | Model | 2 | 0.11 [0.02, 0.18] | 0.11 [0.02, 0.18] | 4.67 [4.00, 6.00] | 4.67 [4.00, 6.00] | 0.05 [0.01, 0.07] | 0.05 [0.01, 0.07] | 0.00 [0.00, 0.00] |
| Inventory | Q-Q | Q | 2 | 5.43 [5.05, 6.00] | −1.39 [−2.19, −0.90] | 3.96 [3.77, 4.18] | 2.79 [2.65, 2.89] | 4.40 [3.94, 4.81] | 1.36 [1.22, 1.64] | 0.25 [0.19, 0.34] |
| Inventory | Model-Q | Q | 1 | 8.13 [5.86, 10.57] | 1.69 [−1.66, 4.07] | 3.96 [3.94, 4.01] | 2.96 [2.80, 3.15] | 4.96 [4.38, 5.62] | 1.29 [1.06, 1.50] | 0.21 [0.16, 0.27] |
| Inventory | Model-Q | Model | 1 | 6.00 [5.51, 6.38] | 2.52 [1.71, 3.20] | 3.96 [3.96, 3.96] | 3.36 [3.34, 3.40] | 4.29 [3.88, 4.50] | 0.70 [0.64, 0.76] | 0.07 [0.05, 0.09] |
| Inventory | Model-Model | Model | 2 | 7.33 [6.93, 7.94] | 4.52 [3.43, 5.57] | 3.95 [3.93, 3.96] | 3.23 [3.21, 3.26] | 5.15 [4.94, 5.56] | 0.56 [0.47, 0.74] | 0.05 [0.02, 0.08] |

\* Mean over episodes with a fill, and over the seats of a seed that filled
at least once. In the no-inventory market the horizon is one period and
inventory starts at 0, so mean q² equals fills there and boundary occupancy
is always 0.

Figures (all labelled "c_rehearsal: provisional pilot interpretation, frozen
evaluation"; one point or line per seed, the two seats of a seed averaged in
Q-Q and Model-Model, exactly the rows of `pilot_seed_level.csv`):

- `results/pilots/interpretation/c_rehearsal/pilot_returns.svg`: raw profit
  (top) and penalized return (bottom) by pairing and learner;
- `pilot_quotes_executions.svg`: quoted spread, executed spread, fills;
- `pilot_inventory.svg`: inventory occupancy −2…2, one line per seed;
- `pilot_mechanism_checks.svg`: Model−Q penalized return against Model−Q
  mean q², executed spread and fills, one point per mixed run and seed.

## 4. Model minus Q in the mixed runs

Paired by frozen episode inside each run (standard error over episodes in
brackets).

| Market | Seed | Swap | Episodes | Raw profit | Penalized return | Executed spread | Mean q² | Boundary occupancy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Inventory | 0 | | 8 | −1.83 (2.65) | +0.01 (2.58) | +0.41 (0.31) | −0.37 (0.28) | −0.10 (0.08) |
| Inventory | 1 | | 8 | +0.52 (1.57) | +4.86 (3.19) | +0.25 (0.36) | −0.87 (0.48) | −0.22 (0.13) |
| Inventory | 2 | | 8 | −5.06 (2.52) | −2.36 (2.67) | +0.54 (0.25) | −0.54 (0.37) | −0.12 (0.11) |
| No inventory | 0 | | 50 | +0.11 (0.06) | +0.11 (0.06) | n/a | +0.12 (0.06) | 0 |
| No inventory | 0 | yes | 50 | +0.01 (0.10) | +0.01 (0.10) | n/a | +0.10 (0.06) | 0 |
| No inventory | 1 | | 50 | +0.11 (0.08) | +0.11 (0.08) | n/a | +0.12 (0.08) | 0 |
| No inventory | 1 | yes | 50 | +0.04 (0.08) | +0.04 (0.08) | n/a | +0.04 (0.08) | 0 |
| No inventory | 2 | | 50 | −0.02 (0.08) | −0.02 (0.08) | n/a | −0.02 (0.08) | 0 |
| No inventory | 2 | yes | 50 | +0.02 (0.08) | +0.02 (0.08) | n/a | +0.02 (0.08) | 0 |

No-inventory executed spreads cannot be paired: with one period, at most one
dealer fills per episode.

Pooled over the three streams, with the first seed set alongside
(`pilot_pooled_comparisons.csv` in each folder):

| Market | Model − Q | Main set: per stream | Mean [95% t interval] | Streams > 0 | First set: per stream | Mean [95% t interval] | Streams > 0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Inventory | Penalized return | +0.01, +4.86, −2.36 | 0.83 [−8.31, 9.97] | 2/3 | +8.64, +1.03, +7.94 | 5.87 [−4.57, 16.31] | 3/3 |
| Inventory | Raw profit | −1.83, +0.52, −5.06 | −2.125 [−9.09, 4.84] | 1/3 | +3.49, −0.92, +3.95 | 2.17 [−4.50, 8.85] | 2/3 |
| Inventory | Executed spread | +0.41, +0.25, +0.54 | 0.40 [0.04, 0.76] | 3/3 | +0.44, +0.39, +0.52 | 0.45 [0.28, 0.62] | 3/3 |
| Inventory | Mean q² | −0.37, −0.87, −0.54 | −0.59 [−1.22, 0.04] | 0/3 | −1.03, −0.39, −0.80 | −0.74 [−1.54, 0.07] | 0/3 |
| Inventory | Boundary occupancy | −0.10, −0.22, −0.12 | −0.145 [−0.30, 0.01] | 0/3 | −0.20, −0.07, −0.19 | −0.15 [−0.33, 0.02] | 0/3 |
| No inventory | Profit (= penalized) | +0.06, +0.08, 0.00 | 0.05 [−0.05, 0.15] | 2/3 | −0.04, +0.10, +0.01 | 0.03 [−0.15, 0.20] | 2/3 |

What this supports, and what it does not:

- **Returns do not rank the learners.** The first seed set alone would have
  suggested a model advantage in the inventory market (penalized return
  positive in 3 of 3 seeds, +5.87 on average). The main set, same plan, new
  seeds, gives 2 of 3 and +0.83, and raw profit favours Q in 2 of 3 seeds.
  Every pooled return interval contains zero. This is the expected behaviour
  of 3 seeds × 8 frozen episodes, not a finding.
- **The inventory-control pattern repeats in all six inventory seeds:** the
  model learner holds less inventory (mean q² lower in 6 of 6), reaches its
  limit less often (boundary occupancy lower in 6 of 6) and earns a wider
  executed spread (6 of 6; the only pooled interval that excludes zero, in
  both seed sets). Quoted spreads are almost the same (pooled difference
  0.000 in the main set), so the executed-spread gap is about **which** quotes
  fill, not how wide the learner quotes on average.
- **No-inventory differences are within noise** in both seed sets.

## 5. Mechanisms: observation → diagnostic → status

Every explanation below points to a diagnostic column, not to a return
ranking. Columns are in `pilot_summary.csv` unless noted.

| Observation | Candidate mechanism | Diagnostic | Evidence (main set; first set agrees unless noted) | Status |
| --- | --- | --- | --- | --- |
| Inventory market: Model holds less inventory and hits the limit less | Q has not yet learned inventory control: its table is thinly visited, and it spends much of training at its limit | `state_action_pairs_seen`, `states_visited_10_plus_share`, `training_steps_at_own_limit_share`, `inventory_share_*` | Q saw 1,979–2,355 of 11,250 state-action pairs and visited only 2.1–5.6% of the 1,250 states 10+ times; it spent 21.4–28.9% of training steps at ±2 (Model 5.6–9.4%). Q's frozen inventory is spread out (share at 0 per seat: 0.30–0.51; Model 0.49–0.67) | **Consistent, not established.** Prediction for the main runs: if coverage is the cause, the Q–Model gap in mean q² and boundary occupancy shrinks as training grows (B's length probe in PR #116 reaches 7,764 state-action pairs after 50,000 training periods) |
| Model seats in the inventory market | Model planning works as designed there | `fill_abs_error_mean`, `fit_fallback_share`, `decision_agreement_share`, `known_model_loss_*`, `bellman_max_residual` | Own-fill prediction error 0.0003–0.0070 (absolute, held out); fallbacks 0–0.6% of fits (first set 0–3.75%); the estimated plan agrees with the known-fill-law plan at 97.6–100% of visited states, with mean loss ≤ 0.00014 and worst single loss 0.0116 per decision; Bellman residual ≤ 1.1e-15 | **Supported.** Fill-estimation error and planning approximation are too small to explain any inventory-market gap in either direction |
| Inventory market: Model earns a wider executed spread at the same quoted spread | Quotes that fill are those the learner sets when its inventory allows: a learner near its limit must quote to unload | `executed_spread_*`, `mean_q2_*`, `inventory_share_*`; `pilot_mechanism_checks.svg` | Executed spread +0.40 [0.04, 0.76] and +0.45 [0.28, 0.62] in the two sets, together with lower mean q² in every seed | **Candidate.** Needs the quote-by-inventory table listed in section 8 |
| No-inventory market: 6 of 12 model seats quote wide (spread 4 or 6) | The fill law is poorly identified from few fills, so the **estimated** payoffs are flat or even rise with the spread | `decision_agreement_share`, `known_model_loss_mean`, `training_fills`, worst decisions in `pilot_transition_checks.csv` | Every wide-quoting model seat disagrees with the plan under the known fill law (agreement 0, expected loss 0.020 per period at spread 4 and 0.089 at spread 6); every tight-quoting seat agrees (agreement 1, loss 0). Same 6-of-12 split in the first set. The fit uses 4–15 own fills (first set 4–18) from 100 one-period episodes, and 23–36% of fits fall back (first set 21–26%). The fallback share does not separate wide from tight seats well: 25–36% against 23–26% in the main set, 21–25% against 21–26% in the first | **Supported as a fill-estimation effect**, with the same opponent belief in both plans. Expected losses of 0.02–0.09 per period are below what 50 frozen episodes can show in profits (per-run SE 0.06–0.10), which is why the diagnostic and not the profit ranking shows it |
| Main set, no inventory: Model-Model quotes wider (4.67) than Model in Model-Q (2.00) | **Not** strategic coordination: see the row above | same | Each wide seat's own known-law plan, with its own belief about the rival, prefers the tight quote (example in section 6). In the first set the pattern reverses (Model-Model 2.67, Model in Model-Q 3.33) | **Rejected as evidence of coordination** in this rehearsal |
| Believed start value vs realized discounted return | The opponent belief is built from training, when the rival still explored; in frozen evaluation the rival is greedy | `value_prediction_gap` with `discounted_return_se` | Gaps larger than 2 standard errors in 3 of 21 model seats (first set 3 of 21; one main-set seat never filled and has no standard error); no consistent sign (inventory mean +0.17, no inventory +0.03) | **Open.** Check listed in section 8 |

## 6. Transitions, masks and one known-versus-estimated decision

**Transition rows and masks.** For every model seat the plan's transition rows
were rebuilt at every time step from the learner's own fill estimate and
opponent belief (`transition_check`; 11,250 rows per inventory seat, 225 per
no-inventory seat). The largest deviation of a row sum from 1 is 5.6e-16,
and no masked outcome (own buy at +2, own sell at −2, and the same for the
rival) has positive probability, in all 42 model seats of both sets.

**Worst-predicted transitions.** The three held-out transitions with the
largest total-variation distance between the learner's predicted and the
simulator's true outcome distribution are saved per model seat
(`worst_predicted_transition`; exact ties, which are common, are broken by
episode and time step so the choice does not depend on float noise). In the inventory market the largest is
0.018 (main set; 0.023 first set). In the no-inventory market it is up to
0.090 (0.127 first set), with the own-fill probability itself close
(main set 0.176 predicted against 0.189 true): most of the distance is in the
other outcomes (arrival, side, rival fill), which 100 one-period episodes pin
down loosely.

**A known-model-versus-estimated decision, reproduced.** Run
`crehearsal-1-no_inventory_diagnostic-Model-Model`, seat `dealer_0`, state
(q_self 0, q_rival 0, h 1). Both plans use the learner's own belief about
the rival; only the fill law differs. Actions are (bid offset, ask offset)
with offsets 1, 2, 3, so action 0 is spread 2 and action 8 is spread 6.

| Action (spread) | 0 (2) | 4 (4) | 8 (6) |
| --- | --- | --- | --- |
| Value under the known fill law | 0.1932 | 0.1739 | 0.1042 |
| Value under the estimated fill law | 0.0639 | 0.0962 | 0.1060 |

The estimated plan picks action 8 (spread 6); the known-law plan picks
action 0 (spread 2). The expected loss of the logged action is 0.089 per
period (`largest_known_model_decision_loss` in
`pilot_transition_checks.csv`). In the inventory market the worst case in the
main set is 0.012 (`crehearsal-0-inventory_smoke-Model-Model`, `dealer_1`,
state (0, −1, 1)).

## 7. Unsuccessful and null cases, kept

- Inventory, main set: penalized return Model − Q is +0.01, +4.86, −2.36;
  raw profit −1.83, +0.52, −5.06 (Q ahead in 2 of 3 seeds).
- Inventory, first set, seed 1: raw profit −0.92.
- No inventory: every per-run Model − Q difference is within two standard
  errors of zero in both sets.
- Main set, seed 0, Model-Model, no inventory: `dealer_0` never filled in 50
  frozen episodes (profit 0, no executed spread).
- Half of all no-inventory model seats choose a different quote from the
  plan under the known fill law (section 5).

## 8. What this memo does not show

- **No strategic punishment, collusion or equilibrium claim.** A higher
  average spread, or one reaction path, is not evidence of either. In this
  rehearsal the one striking spread difference (Model-Model quoting wider)
  is explained by each learner's own fill estimate, and it reverses between
  seed sets.
- **No learner ranking and no novelty claim.** Three seeds and 8 frozen
  inventory episodes cannot rank the learners; the main runs decide that.
- **No claim about B's pilot.** These are C's rehearsal runs.

## 9. Checks for B's pilot batch and the main runs

1. Rerun this analysis on B's batch (`--label pilot_batch_0`); it must pass
   P4-C1's integrity checks including replay, and A's P4-A2 audit must pass
   without the planned-ID flag.
2. Inventory control versus coverage: Model − Q mean q², boundary occupancy
   and executed spread for every training length in P4-B2's matrix, with
   Q's `state_action_pairs_seen` and `training_steps_at_own_limit_share`. If
   coverage is the cause, the gaps shrink as training grows.
3. Executed spread: tabulate quotes and fills by own inventory for each
   learner, to test the "quotes that fill" mechanism directly.
4. Fill identification: decision agreement and known-model loss against
   `training_fills` for K_fit 25 and 50 and both exploration levels. Expected:
   agreement rises with own fills.
5. Opponent belief: compare each model learner's belief with its rival's
   actual frozen quote frequencies, and relate the distance to
   `value_prediction_gap`.
6. Seat swaps: keep pooling a run and its swap as one stream, and report the
   number of streams favouring each learner next to every pooled interval.
7. Before any spread is interpreted strategically: the known-law decision
   comparison for the seats involved, and more than one reaction path.

## 10. Reproduce

```
python scripts/rehearse_pilots.py                                        # ~45 s, 240 MB, ignored by git
python scripts/rehearse_pilots.py --seed0 2027010100 --attempt crehearsal0
python analysis/pilot_interpretation.py --pilot results/pilots/crehearsal1 --label c_rehearsal
python analysis/pilot_interpretation.py --pilot results/pilots/crehearsal0 --label c_rehearsal_first_seeds
python -m pytest tests/test_pilot_interpretation.py
```

The analysis prints a fingerprint of each CSV with the unrounded Bellman
residuals and transition row-sum errors left out (those differ by about
1e-16 between machines; both are far below 1e-12):

| File | `c_rehearsal` | `c_rehearsal_first_seeds` |
| --- | --- | --- |
| `pilot_comparisons.csv` | db9252993eed4995 | cf1e0527f7f33fd4 |
| `pilot_pooled_comparisons.csv` | f6e54c9e23317b56 | ccf055d764d7744e |
| `pilot_seed_level.csv` | d669fd296a88c1b9 | 943cf66a6e3b94d3 |
| `pilot_summary.csv` | 6ba57efb34f936a2 | bfd631223f786bff |
| `pilot_transition_checks.csv` | ffcbc8f06ca4e049 | 9e0a3f914eb9a6d9 |

The tests rebuild a three-run slice of the main set (one inventory Model-Q
run, one no-inventory Model-Q run and its swap) and compare it with the saved
rows; they also check that corrupted summaries, missing rows, failed runs
and a batch loaded twice stop the analysis before it writes anything.

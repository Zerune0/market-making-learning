# Pilot accounting audit and bottlenecks (P4-A2)

Issue: [P4-A2 / #34](https://github.com/Zerune0/market-making-learning/issues/34).
Files: [audit_pilots.py](../../scripts/audit_pilots.py),
[profile_pilots.py](../../scripts/profile_pilots.py),
[pilot_audit.csv](../../results/validation/pilot_audit.csv),
[pilot_profile.csv](../../results/performance/pilot_profile.csv) and
[test_pilot_audit.py](../../tests/test_pilot_audit.py).

**Accounting: no discrepancies in the logs available so far.** All 364 checks pass, with no
unexplained reward mismatch. No data needs correcting.

**The formal pilots have not been audited, because none has been delivered yet.** All 24 P4-B1 rows
are still `pending_entry`, and there are no results from the 60 P4-B2 runs. Audit each batch as it
arrives with the [command below](#for-each-new-batch).

**Speed: the simulator is not the bottleneck.** It takes 5–16% of a run. The largest cost that
grows with run length is saving a full restart copy after every episode.

## What was audited

| Source | Runs | Joint steps | Result |
| --- | ---: | ---: | --- |
| B's published P4-B1 preflight, made on B's computer | 8 | 424 | Pass |
| Rehearsal of all 24 planned pilot settings, with separate IDs and seeds | 24 | 3,600 | Pass |
| P3-B3's saved three-step trace | – | 252 rows | Pass |
| Saved static and dynamic benchmark tables | – | – | Pass |

The rehearsal exists because the preflight is too short to reach every difficult state. Its model
pairings never reach +2, for example. It is not pilot data: do not use it to compare learners.

Every step is checked, not only a sample. The results are recomputed from the action IDs, market
events and seeds, without the simulator's or runner's reward, ledger, choice or summary code.

| Check | What is compared |
| --- | --- |
| Actions and masks | IDs 0–8, quotes, disabled sides at ±2, state before the joint action |
| Wealth and rewards | Trade edge, price change, fee, penalty and liquidation for each step, then closing wealth against summed rewards |
| Market events | Arrival, side, winner and price move redrawn from the seeds, using both quotes at once |
| Decision order | Each dealer's explore-or-not choice comes from its own random stream |
| Dealer swaps | Exchanging the two dealers exchanges their rewards, and B's matched seat swaps share one market |
| Benchmarks | The market is unchanged, logged rewards match the exact transitions, and all 81 static payoffs and the 50-step dynamic values are rebuilt |
| Logs | No missing or repeated step, summaries add up, and restart journals match the exported steps |
| Frozen evaluation | No exploration or learning |

The average no-inventory payoff is 0.98 standard errors from its table in the rehearsal and −0.68
in the preflight. More than 4 would fail.

### Difficult steps in the inventory rehearsal

| Pairing | At +2 | At −2 | Last step with inventory | Customer declined | No arrival | Fill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q–Q | 15 | 86 | 8 | 269 | 105 | 76 |
| Model–Q, both seat orders | 207 | 66 | 17 | 519 | 190 | 191 |
| Model–Model | 24 | 48 | 8 | 284 | 80 | 86 |

`pilot_audit.csv` lists the first step of each kind, with its numbers, as `sampled_step` rows. Three
of them by hand, with inventories before the step given as (dealer 0, dealer 1):

| Pairing | Event | Dealer 0 reward | Dealer 1 reward |
| --- | --- | --- | --- |
| Model–Model, (2, 1) | Dealer 1 buys at offset 3, price −1 | −2 − 0.4 = **−2.40** | 3 − 0.05 − 2 − 0.4 = **0.55** |
| Q–Q, (−2, −1) | Customer declines, price +1 | −2 − 0.4 = **−2.40** | −1 − 0.1 = **−1.10** |
| Model–Q, (1, −2) | Last step, customer declines, price −1 | −1 − 0.1 − 0.2 = **−1.30** | 2 − 0.4 − 0.4 = **1.20** |

## Where the time goes

Training time per 50-step episode in milliseconds, with high exploration and a refit every 25 steps.
The 10- and 80-episode columns are medians of three runs, and the 240-episode column is one run.
Measured on an Apple M4 with Python 3.13.5.

| Part | Owner | Q–Q 10 | Q–Q 80 | Q–Q 240 | Model–Model 10 | Model–Model 80 | Model–Model 240 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Simulator | A | 2.0 | 2.0 | 2.0 | 2.1 | 2.1 | 2.1 |
| Runner checks, copying and step log | B | 6.3 | 6.2 | 6.2 | 6.9 | 6.8 | 6.9 |
| Journal writing | B | 3.0 | 7.0 | **11.6** | 6.2 | 9.2 | **14.3** |
| Q-learner | B | 1.3 | 1.8 | 2.0 | – | – | – |
| Model fit | C | – | – | – | 0.9 | 1.0 | 1.0 |
| Model planning | C | – | – | – | 5.9 | 5.7 | 5.6 |
| Model act and update | C | – | – | – | 2.2 | 2.3 | 2.3 |
| Model restart copy | C | – | – | – | 3.5 | 5.9 | **10.9** |
| **Total** | | **12.7** | **17.0** | **21.8** | **27.8** | **33.0** | **43.1** |

Model–Q lies between the two and is in the CSV. "Simulator" and "Q-learner" include their own
restart copies. Timing the parts adds a little overhead, so use P4-B2's timings for the budget.

Most of the growth with run length is in the bold cells. After every episode the journal rewrites the
whole restart state: the visit counts, the Q table and the model's full list of past fits.

## Suggested fixes

No code under `src/` is changed here. A change to the runner, journal, simulator or learners also
changes the interface that [P4-A1](pilot_entry_audit.md) checked, so its audit would have to be rerun
before more runs start.

| # | Fix | Owner | Tried here | What must stay the same |
| --- | --- | --- | --- | --- |
| 1 | Save the restart copy every 20 episodes, not every one | B | A 240-episode Model–Model run takes **49%** of the time | All 12,000 logged steps and both final policies. They are identical, also after a stop at episode 30 and a restart |
| 2 | Append past fits to the journal and keep them out of each restart copy | C with B | Not tried | Fit history after a restart, and every later refit |
| 3 | Check the market settings once for exact transitions | A | Saves about 5% of that calculation | All 113,562 branches in 6,156 reference cases. They are identical |

- **Fix 1 is worth doing before the main runs.** `open_journal` already has an `every` setting, but
  `Journal.append` also saves at the end of each episode, so the setting has no effect above one
  episode. The cost is repeating up to 20 episodes after a crash.
- **Fix 3 is not worth a change.** The simulator's own speed is fine as it is.
- **The P4-B1 pilots do not need any fix.** They train for at most two inventory episodes.
- Do not speed up runs by changing the order flow or leaving out states at ±2.

## For each new batch

```sh
python scripts/audit_pilots.py --pilot-logs results/pilots/b0a1
```

This also reads P4-B2 batch folders. It was tried on 60 short P4-B2 rehearsal runs, where every
accounting check passed. Those runs were correctly flagged because their IDs are not in a plan on
main. The planned P4-B2 IDs arrive with [#116](https://github.com/Zerune0/market-making-learning/pull/116).

The table goes to `results/local/p4_a2/`, and the command exits with 1 if anything does not pass. Each
failure lists the run, step, reason and who looks first. An unexplained reward mismatch blocks the
main runs. Failed or missing runs in B's ledger are reported too.

To repeat the saved results:

```sh
python scripts/audit_pilots.py --output results/validation/pilot_audit.csv
python scripts/profile_pilots.py --output results/performance/pilot_profile.csv
```

The audit takes about 10 seconds and gives the same table each time. Timing takes about a minute
and varies between computers.

## Limits

- The audit shows that logs follow the rules. It does not show that a learner learned well.
- Shared code: the audit uses the project's seed function to redraw events, the simulator's exact
  transitions for the benchmark and swap checks, and B's runner for the rehearsal. P4-A1 and P3-A2
  check the learners' own updates.
- The timings come from one computer and do not cover runs longer than 240 episodes, memory use or
  runs in parallel. P4-B2 measures memory and parallel runs.

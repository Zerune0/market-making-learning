# Pilot entry audit (P4-A1)

Issue: [P4-A1 / #8](https://github.com/Zerune0/market-making-learning/issues/8).
Files: [audit_pilot_entry.py](../../scripts/audit_pilot_entry.py),
[pilot_entry_cases.json](../../fixtures/pilot_entry_cases.json),
[pilot_entry_smoke.csv](../../results/validation/pilot_entry_smoke.csv) and
[test_pilot_entry.py](../../tests/test_pilot_entry.py).

**Overall decision:** PASS

**B can start the pilots.** Every check passes on main `76a9760`, and all the
[release conditions](#release-conditions) are met. The decision was recorded on 31 December 2026.

It covers B's 24 P4-B1 pilots and 60 P4-B2 cost runs ([PR #116](https://github.com/Zerune0/market-making-learning/pull/116)) while the interface
is `ba647e09` and the market is unchanged. If either changes, rerun this audit first. The new
measurement scripts in #116 still need their own review.

These are smoke tests: short checks that the parts work together. They are not pilot data or main
experiments, and they do not show convergence, relative performance or collusion.

## Results

The checked code is main [`76a9760`](https://github.com/Zerune0/market-making-learning/commit/76a9760c9684cb252c315b86426bbfb804b254d6), which
contains every input. All 183 checks passed, and the table is identical to the one saved before the
merges. B reran the same checks separately with the same results.

| Area | What ran | Result |
| --- | --- | --- |
| Q–Q | Four starts, one training and one frozen episode each | Pass |
| Model–Q | The same, with the model in each seat | Pass |
| Model–Model | The same | Pass |
| No-inventory setup | Identity, refusal as a normal run, and B's 24 planned rows | Pass |
| B's preflight | Eight runs with both learners, logs recomputed separately | Pass |
| P3-C3 model evidence | Results regenerated before the merges, and its tests rerun on main | Pass |
| P3-A3 sign-off | 14 checks, rerun on main | Pass |
| P3-A2 audit | 516 rows, rerun on main | Pass, 0 failed |

The saved smoke runs refit the model every 25 steps with high exploration. P4-B2 also refits every 50
steps and uses low exploration, so the same runs were repeated with new seeds for both intervals and
both exploration levels. All 672 of those checks passed. They are not in the saved table.

The four starts are inventories (0, 0), (2, 2), (−2, −2) and (2, −2), with a different seed for
each. All pairings use the 50-step `configs/base.json` market. `configs/debug.json` was not used
because it forces both dealers' actions, so the learners could not choose their own.

### What each pairing was checked for

- **Information:** both learners receive the same allowed fields and identical feedback, and
  neither holds simulator data.
- **Accounting:** quotes, masks, cash, inventory and rewards are recomputed from the submitted IDs
  and market events. Closing cash minus starting wealth equals the logged profit.
- **Learning:** the Q table, fill counts, rival counts and planned rewards are rebuilt separately.
- **Frozen evaluation:** no exploration and no change to either learner.
- **Stop and resume:** both learners stop after step 1, 13 or 37 and resume from B's journal. Every
  logged row matches a run without a stop.

### Steps exercised

| Pairing (seat 0, seat 1) | Fills | Customer declined | No arrival | At a limit | Ended with inventory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q–Q | 15 | 144 | 41 | 116 | 4 |
| Model–Q | 31 | 127 | 42 | 115 | 4 |
| Q–Model | 29 | 132 | 39 | 142 | 4 |
| Model–Model | 34 | 132 | 34 | 95 | 4 |

Counts cover 200 training steps per pairing. Do not compare the pairings by these numbers.

### Steps checked by hand

| Pairing, start, step | Event | Dealer 0 reward | Dealer 1 reward |
| --- | --- | --- | --- |
| Q–Q, (0, 0), 1 | No arrival, price +1, inventories 0 and 1 | 0 | 1 − 0.1 = **0.90** |
| Q–Q, (0, 0), 2 | Customer declines, inventories 0 and 1 | 0 | **−0.10** |
| Model–Q, (2, 2), 21 | Dealer 0 sells at offset 1, price +1 | 1 − 0.05 + 1 − 0.1 = **1.85** | 2 − 0.4 = **1.60** |
| Model–Model, (−2, −2), 13 | Dealer 1 buys at offset 1 | **−0.40** | 1 − 0.05 − 0.1 = **0.85** |
| Q–Model, (2, −2), 49 | Last step, price −1, inventories −1 and −2 | 1 − 0.1 − 0.2 = **0.70** | 2 − 0.4 − 0.4 = **1.20** |
| Model–Model, (−2, −2), 49 | Last step, inventories −1 and −1 | −0.1 − 0.2 = **−0.30** | **−0.30** |

Steps count from 0, so step 49 is the last. The logged rewards match all twelve values.

### No-inventory setup

The no-inventory diagnostic is a separate, unapproved configuration named
`p1-a3-base-v2-static-no-inventory`, with one step and no holding or closing cost. The normal
runner refuses it for every pairing. In B's plan all 12 no-inventory rows use this configuration
and all 12 inventory rows use the approved base market.

### P3-C3 model evidence

P3-C3 tests what this audit does not: failed fits, fallbacks and model run time.

- **Reproduced:** the gap table, the log of all 14,318 refits and the fallback table are identical
  byte for byte. The summary has the same content and differs only in line endings.
- **Fallbacks:** all ten cases pass, and no refit breaks the reviewed fallback order.
- **Optimal values:** a separate solver gives the same six values to six decimals.
- **Solver fix:** P3-C3 also corrects when the fill estimator stops. The new regression test fails on
  the old code. On the saved case and 300 simulated data sets, every fit converged, with a
  separately calculated gradient below 1e-8.

## Release conditions

All three are met.

| # | Condition | Owner | Status |
| --- | --- | --- | --- |
| 1 | Review P3-A3 ([PR #111](https://github.com/Zerune0/market-making-learning/pull/111)) | C | Done, approved |
| 2 | Review and merge [#112](https://github.com/Zerune0/market-making-learning/pull/112), [#109](https://github.com/Zerune0/market-making-learning/pull/109), [#111](https://github.com/Zerune0/market-making-learning/pull/111), [#110](https://github.com/Zerune0/market-making-learning/pull/110) and B's pilot runner ([#114](https://github.com/Zerune0/market-making-learning/pull/114)) | A, B and C | Done, all merged |
| 3 | Rerun the commands below on main and refresh the saved tables | A | Done on `76a9760`. The smoke and P3-A2 tables did not change. The sign-off table has a new interface identity. |

## Watch during the pilots

These do not stop the pilots.

- **Model fallbacks.** In the smoke runs, 11 of 32 model refits used the prior: ten had too few
  observations, all at step 25 of the first episode, and one fit was out of bounds. In B's
  no-inventory preflight all 16 did, because four periods are fewer than the 20 observations a fit
  needs. The P4-B1 pilots have 100 training periods, so check that accepted fits appear.
- **Accepted fits can still be wrong.** P3-C3 found that against a rival that always quotes offset 1
  in the three-step market, accepted fits still left a mean loss of 0.011–0.027, because wide quotes
  were rarely tried. Report how often each offset was used, not only whether the fit was accepted.
- **Q-learning strength.** In three-step tests, Q at learning rate 0.1 was only slightly better
  than random quotes. Compare learning rates, with equal tuning effort for both learners, before
  freezing main settings.
- **Log field names.** B and C still need one set of names for the model's update record. Agree
  before analysis code reads it.
- **Size of the pilots.** P4-B1 pilots have only 100 training and 50 evaluation steps, and P4-B2
  runs have three seeds per setting. Use them to find faults and measure cost, not to rank learners.

## Commands

```sh
python scripts/sign_off_integration.py
python scripts/audit_integration.py
python scripts/run_pilots.py --check
python scripts/run_pilots.py --preflight --with-model --attempt auditA
python scripts/audit_pilot_entry.py --pilot-logs results/preflight/auditA
```

`audit_pilot_entry.py` takes about 10 seconds, writes to `results/local/p4_a1/` and exits with 1 if
a check fails.

In this audit pandas was not installed, so the preflight ran with that one version label replaced
in its metadata. The pilots do not use pandas for any calculation.

## Limits

- One short episode per start cannot show that learning works over thousands of episodes.
- The four starts and seeds do not cover every state or every pair of actions.
- The packet check catches accidental leaks. It is not a security sandbox.

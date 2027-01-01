# P4-C1: Held-out execution-prediction diagnostics and planner checks

Issue: [P4-C1 / #23](https://github.com/Zerune0/market-making-learning/issues/23).
Inputs: B's P4-B1 runner and bundle (#114), the P3-C2/P3-C3 learner and saved estimates (#108, #112), and the P2-C3 oracle.

```
python analysis/prediction_diagnostics.py                     # default sources, about 50 s
python analysis/prediction_diagnostics.py --pilot results/pilots/<attempt> --label pilot_batch_0
```

Outputs in `results/pilots/`:
- [prediction_metrics.csv](../../results/pilots/prediction_metrics.csv): one metric per row, with `source`, `cohort`, `record_set`, `group`, `group_value`, `metric`, `estimate`, `n`, a clustered 95% interval with its `clusters`, `cluster_unit` and `design_effect` (§2.1), and a `sparse` flag (fewer than 20 records or fewer than 2 clusters);
- four labelled plots: [calibration](../../results/pilots/prediction_calibration.svg), [error by quote](../../results/pilots/prediction_error_by_quote.svg), [error by inventory](../../results/pilots/prediction_error_by_inventory.svg) and [fit fallbacks](../../results/pilots/fit_fallbacks.svg).

Tests: `tests/test_prediction_diagnostics.py`. Assertions about saved values are scoped to the two reference sources below, and counts are derived from the runs, so adding a pilot batch does not break them; regression tests add a second batch and check that the reference results are unchanged.

## Status: B's pilot batch is not available yet

The issue reports values on B's first pilot batch. That batch has not run, because A's P4-A1 entry decision is still **HOLD** and B's runner refuses to start a batch until it changes. The script reads B's attempt folders unchanged. When the first batch exists, rerun with `--pilot results/pilots/<attempt>` and the batch is added as its own source. Until then the values below come from two clearly labelled sources:

| Source | What it is | Use |
| --- | --- | --- |
| `fixed_opponent` | Generated here: the learner trains for 80 episodes (base config, H = 50, ε 0.30 → 0.05) against each P3-A1 fixed opponent with 3 seeds, through B's runner | Reported diagnostics |
| `p4b1_preflight` | B's committed eight-run preflight bundle: 1 training episode per inventory run, 4 one-period episodes per static run | Pipeline check only, not the pilot batch |

Issue #23 stays open until the first approved pilot batch has been analyzed with this script. Preflight values are a pipeline check and are never reported as pilot results.

## 1. The split: held-out records never enter the fit

- **Fit data** is the training rows of a run, the only rows the learner observes while learning.
- **Held-out sets** come from different run IDs, so they have their own random streams:
  - `frozen_evaluation`: the frozen learner plays 100 episodes (B's runs: B's own frozen evaluation phase);
  - `probe` (fixed-opponent source only): a uniformly random legal quoter plays the learner's seat for 100 episodes against the same opponent. The frozen fill model is scored on quotes, sides and inventories the learner itself rarely chooses. For example, the probe set has 740–887 fill-relevant records (an arrival on a side the dealer quoted) at each inventory limit, against 121–184 when the learner plays.
- **Leak check, per model seat.** The estimator's saved counts (periods, arrivals, buys, forced arrivals and every choice cell) are rebuilt from the training rows alone and must match exactly. They are rebuilt again with the held-out rows added and must then not match. No episode ID may appear in both sets. **All 17 model seats pass all three conditions** (9 fixed-opponent and 8 preflight seats). A test inserts held-out rows into a fit and confirms that the check catches it.

### 1.1 Integrity checks: nothing is published from unusable records

Before any metric is computed, every run must pass all of these. If any check fails, the script lists the problems, writes no metrics or plots, and exits with status 1.

| Check | Catches |
| --- | --- |
| Run status `complete`, in `metadata.json` and the manifest, and the runner's `frozen_verified` flag | Failed or interrupted runs |
| Every learner run in the manifest has its folder | Missing runs |
| Each (source, run ID) is loaded once | The same batch loaded twice, which would double-count records or let one run hide another's problems |
| Each phase has exactly episodes × horizon rows, unique and contiguous (episode, step) keys, and a terminal flag only on each episode's last step | Incomplete logs and duplicate records |
| Every row's `run_id` and phase match the run | Rows from another run or phase |
| In frozen evaluation, learners have ε = 0, no exploration and no update; non-learning baselines (A's fixed opponents) never update | Evaluation rows with exploration, or training rows relabelled as evaluation |
| **Replay:** the held-out rows are re-simulated from the saved policies, environment and seeds, and must match (floats within 1e-9 relative, for cross-machine differences) | Any altered or substituted evaluation record, even training rows scrubbed of every training trace |

All 17 reference runs pass, including the replay of B's preflight evaluation, recorded on macOS and replayed on Linux. Tests corrupt a run in ten ways (failed status, unverified freeze, a missing row, a duplicate row, exploration, an update, a foreign row, relabelled training rows with and without scrubbing, and one altered reward). Each must produce its specific problem, and a corrupted bundle must make the script exit with status 1 and write nothing.

## 2. Predictions versus evaluator-only truth

- **Predictions** come from the learner's frozen checkpoint, restored exactly as frozen evaluation restores it. Its fill estimator gives the outcome distribution for the realized quotes and masks.
- **True probabilities** come from the simulator's own event law (`qd2.env._events`) with the run's private settings. They are computed only inside the evaluator. A test changes those private settings and confirms that the predictions do not change while the truth does, and the learner's checkpoint contains no simulator setting.
- **Is the truth right?** In every large set, the observed own-fill rate agrees with the mean true probability within sampling error (|z| ≤ 1.8). Given the realized quotes, each period's arrival, side and fill are fresh draws, so this check uses the binomial variance.

**The common mistake.** About 90% of held-out periods have no own fill, so "always predict no fill" scores 89–91% accuracy. The learner's model never gives a period more than a 29% chance of an own fill (recall 0 at a 0.5 threshold), so accuracy says nothing here. The CSV reports it only next to log loss, Brier score and calibration. Fill errors are also measured **conditional on an arrival on a side the dealer quoted**, so no-arrival periods cannot dilute them.

### 2.1 Uncertainty: clustered by random stream

Held-out periods are not independent, for two reasons:
- periods in one episode share an inventory path, which shapes the quotes;
- every held-out record of a run is scored against the **same fitted model**, so a run's prediction error for a given quote is the same in all of its episodes.

A third source of dependence applies to B's runs. A seat swap replays its original run's random streams (`stream_id` in `settings.json`), so the two are one observation, not two. Clusters are therefore random streams: a training run together with its seat swap. The effective sample size is the number of streams, not the number of periods. For example, the mean total variation between predicted and true outcome probabilities has a design effect of about 6,000–7,100 relative to treating periods as independent: it is a property of each fitted model and barely varies within a run.

| Rows | Clustered by | Interval |
| --- | --- | --- |
| Pooled over a cohort | Random stream (3 per fixed-opponent cohort; 2 per preflight market) | Cluster-robust standard error, t-critical value with G − 1 degrees of freedom (4.30 for 3 streams, 12.7 for 2) |
| `per_run` (one stream) | Episode (100 per fixed-opponent run) | The same, with G − 1 degrees of freedom |
| Observed rates | As above | Wilson interval on the effective sample size n / design effect, with the same critical value |

No interval is narrower than the one that treats periods as independent. A cell with a single cluster gets no interval and is flagged `sparse`. Tests check the estimator on known cases (perfectly correlated clusters give a design effect equal to the cluster size; independent data give about 1), and each of these rules is mutation-tested.

### 2.2 Results (`fixed_opponent`, 15,000 held-out periods and 3 training runs per row)

| Opponent | Held-out set | Excess log loss per period (95% CI) | Mean predicted − true P(own fill \| arrival) (95% CI) | Same, per run (%) | P(own fill \| arrival): observed / predicted / true |
| --- | --- | --- | --- | --- | --- |
| fixed narrow | frozen evaluation | 0.0011 (0.0003, 0.0020) | −0.0028 (−0.0130, 0.0074) | −0.73, −0.18, +0.06 | 0.116 / 0.111 / 0.113 |
| fixed narrow | probe | 0.0012 (−0.0000, 0.0024) | −0.0025 (−0.0089, 0.0038) | −0.55, −0.11, −0.10 | 0.124 / 0.116 / 0.118 |
| fixed wide | frozen evaluation | 0.0001 (−0.0007, 0.0010) | +0.0046 (0.0006, 0.0086) | +0.55, +0.55, +0.27 | 0.138 / 0.139 / 0.135 |
| fixed wide | probe | 0.0006 (−0.0020, 0.0033) | +0.0042 (0.0003, 0.0082) | +0.48, +0.54, +0.24 | 0.136 / 0.146 / 0.142 |
| random legal | frozen evaluation | 0.0004 (−0.0008, 0.0016) | −0.0005 (−0.0158, 0.0148) | +0.66, −0.41, −0.40 | 0.119 / 0.124 / 0.124 |
| random legal | probe | 0.0007 (−0.0008, 0.0022) | −0.0002 (−0.0137, 0.0133) | +0.60, −0.28, −0.39 | 0.130 / 0.130 / 0.130 |

Excess log loss is the learner's log loss minus that of the true probabilities on the same periods. The true law's own log loss is 1.44–1.66 per period, so the learner adds at most about 0.07%. The mean absolute error of P(own fill | arrival) is 0.42–0.63 percentage points.

**What the clustered intervals support:**
- **Every fitted model is close to the truth, and each has its own small bias.** Within a run the bias is estimated precisely (per-run intervals at most 0.08 points wide), but its size, and sometimes its sign, differs between seeds.
- **Against the wide rival the bias has one sign:** every run's mean error is positive at every quote offset, in both held-out sets. Over all quotes the pooled interval excludes zero (0.06 to 0.86 points on the learner's own quotes). Per offset it excludes zero for offsets 2 and bid 3, but with only 3 runs not for offset 1.
- **Against the narrow and random rivals it does not.** Seeds disagree in sign, and the pooled intervals include zero. An earlier draft of this report, which treated periods as independent, called the narrow-rival under-prediction consistent; that claim did not survive clustering by run.
- **The learner's log loss is measurably worse than the truth's** only against the narrow rival on its own quotes (0.0003 to 0.0020 per period). Elsewhere the difference is within seed-to-seed noise.
- **The probe set gives the same picture as the learner's own quotes,** so the bias is carried by the fitted law, not by which quotes the learner chooses.

The error plots show the pooled value as bars and each run as a dot, so a pooled bar cannot hide seeds that disagree.

**Preflight bundle.** After one training episode the learner over-predicts fills: P(own fill | arrival) is predicted 0.142 against a true 0.108. Each market has only 2 independent streams once the seat swap joins its original, so the intervals are very wide and all include zero. For example, excess log loss in the inventory market is −0.32 to 0.39; counting the swap as independent had given −0.053 to 0.128. 19 of its 20 quote-pair cells are sparse (fewer than 20 records or a single stream) and are drawn pale. These values only show that the pipeline runs on B's format.

## 3. Fit fallback frequency

| Source | Cohort | Refits | Accepted | Too few observations | Out of bounds |
| --- | --- | ---: | ---: | ---: | ---: |
| fixed_opponent | fixed narrow | 480 | 99.8% | 0.2% | 0 |
| fixed_opponent | fixed wide | 480 | 99.6% | 0.2% | 0.2% |
| fixed_opponent | random legal | 480 | 99.6% | 0.2% | 0.2% |
| p4b1_preflight | inventory | 8 | 75% | 25% | 0 |
| p4b1_preflight | no inventory | 16 | 0 | 100% | 0 |

Each refit is counted once (`refit = true` rows of the update record). Every static preflight refit fell back to the prior, because each run saw only four periods.

## 4. Planner decisions: recursion versus estimation

For up to 6 held-out states per model seat (81 states in total: 20 at an inventory limit and 24 at the last step), the learner's action values are recomputed by a **direct one-step Bellman calculation**:
- it uses the simulator's own quote and event code (`qd2.env._quotes`, `_events`), fed the learner's **estimated** fill law and its predicted rival distribution;
- it adds the reward from the public settings (spread minus fee, inventory penalty, and liquidation only at h = 1) and the learner's own continuation values;
- it shares none of the learner's transition or reward code. Like the planner, it takes the expected price change as zero (P1-C3 §8.1).

| Check | Result |
| --- | --- |
| Recursion: max \|Q_learner − Q_direct\| over all 81 states and 9 actions | 2.4e-15 (saved unrounded; all 81 within 1e-12) |
| The action the frozen learner took is greedy under the direct calculation | 81 of 81 |
| Fixed opponents: loss of that action under the true law (oracle Q*) | 0 at 52 of 53 states, 8.7e-5 at one |
| Fixed opponents: learner's value of that action minus Q* | −0.12 to +0.15 |

So the recursion has no bug: the planner does exactly what its estimates imply. What remains is estimation error, which shows up far more in the learner's **values** (up to 0.15) than in its **decisions** (at most 8.7e-5). Residuals are saved at full precision, with a pass flag computed from the unrounded value, because six-decimal rounding would record a 1e-8 recursion error as 0. Tests recompute the residuals directly rather than reading them from the CSV, add 1e-8 to the learner's values and confirm the flag fails, and add 0.01 to one continuation value and confirm the mismatch is found.

## 5. Limits

- No pilot-batch values yet (status above). The fixed-opponent source uses stationary rivals, while in the pilot pairings the rival learns.
- Truth is the simulator's per-period event law. Price moves are not scored, because the fill model does not predict them.
- `probe` quotes come from a random quoter, so they test the fill model away from the learner's own policy, not the policy's own outcomes. That is what `frozen_evaluation` does.
- Three seeds per opponent, pooled in the table; the CSV keeps the per-group counts and intervals.

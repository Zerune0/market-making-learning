# P3-B2 · Q learning against fixed opponents

[Issue #48](https://github.com/Zerune0/market-making-learning/issues/48) ·
[Per-seed curves](../../results/pilots/q_fixed_opponent.csv) ·
[Coverage](../../results/pilots/q_coverage.csv) ·
[All state and action counts](../../results/pilots/q_visits.csv.gz) ·
[Run settings and hashes](../../results/pilots/q_pilot.json)

After 512 training episodes the mean exact value of the frozen policy rose
in **13 of 15** start/opponent combinations. All 12 combinations with 50
steps improved on average. Both declines occurred in one-step scenarios.
Four seeds per combination support a diagnostic comparison only. The
policies still fall short of the matched best responses.

![Mean training block, sampled evaluation, exact frozen and optimal discounted returns](../../results/pilots/q_learning_curves.svg)

## Read the evidence

The table reports the final minus initial **exact policy value**, the
number of seeds improving out of four and the mean fraction of reachable
state/action IDs visited during training. Inventories are learner / rival.
Positive change means a higher discounted risk-penalized return.

| Starting state | Narrow, ID 0 | Wide, ID 8 | Uniform legal |
| --- | ---: | ---: | ---: |
| Flat 0 / 0 | +0.0072 · 2/4 · 59.5% | +0.0851 · 4/4 · 50.2% | +0.0693 · 4/4 · 58.0% |
| Both long +2 / +2 | +0.2183 · 4/4 · 46.3% | +0.4484 · 4/4 · 33.5% | +0.0440 · 2/4 · 42.4% |
| Both short −2 / −2 | +0.1986 · 3/4 · 46.6% | +0.4235 · 4/4 · 32.7% | +0.2635 · 4/4 · 43.0% |
| Opposite +2 / −2 | +0.2422 · 3/4 · 49.3% | +0.1501 · 3/4 · 34.6% | +0.4010 · 4/4 · 45.3% |
| One step +1 / −1 | +0.0098 · 3/4 · 100% | −0.0012 · 2/4 · 100% | −0.0043 · 2/4 · 100% |

- **Improvement with a remaining gap.** Both long against wide moved
  from −3.1588 to −2.7104. Its oracle value was −0.8779. Each seed improved,
  but only 33.5% of reachable submitted IDs were visited on average.
- **Sparse or noisy estimates.** Flat against narrow improved by just 0.0072.
  An average 5,108 of 10,710 reachable pairs had only one to four visits.
  The last training block still changed the selected Q entry by 0.0659
  on average. Uneven coverage remains a plausible limitation.
- **Coverage alone cannot explain the one-step failures.** All nine IDs had
  at least five visits in every seed. The optimal ID 3 received 41 to 161
  visits against wide, yet none of the four final greedy policies selected
  it. There is no bootstrap here. With constant α = 0.1 the most recent
  ten updates to an ID carry about 65% of its weight. Sampling noise and
  sensitivity to recent outcomes remain plausible. A single learning rate
  cannot identify the cause.
- **Profit and return differ.** Against uniform play in the one-step
  scenario, final sampled profit averaged +0.0914 while the risk-penalized
  return was −0.0133. The exact frozen value was −0.1680 and the optimal
  value was −0.1206. Sampling variation can make a sampled gap negative.

The update audit independently reconstructed every target, selected entry
and count, then compared the entire sparse table at each checkpoint.
There were **zero illegal actions** and no detected replay or freezing
errors. This does not establish convergence. As a limited follow-up, first
double the common 50-step budget with α fixed and check the coverage gain.
Separately compare α = 0.05 with 0.1 on the one-step pilot using fresh
paired seeds and equal budgets. Neither change was used to select these results.

## Reproduce

Run from the project root with the pinned environment and an unused output
directory. The command writes the five summary files and a local logs
directory containing gzipped step records and policy snapshots for every run.

```sh
python analysis/q_learning_curves.py --workers 5 --output results/local/p3_b2
python -m pytest -q tests/test_q_learning_curves.py
python scripts/check_agent_integration.py --agent qd2.agents.q_learning:QLearningAgent --agent-kwargs '{"alpha":0.1,"start":0.30,"end":0.05,"decay_decisions":40}' --output results/local/p3_b2_audit
```

One worker gives the same experiment. Use `--plot-only --output results/local/p3_b2`
to redraw an existing run. The archived [pilot plan](../../configs/q_fixed_pilot.json)
and run metadata record every experimental setting. The 60 uncompressed
step-log hashes and all five published artifacts matched across two local
runs. The second run is a reproducibility check and adds no independent seeds.

## Design and denominators

- **One run per start, policy and seed.** The [A1 fixtures](../../fixtures/fixed_opponents.json)
  give five distinct starting states or horizons. The no-arrival and
  outside-rejection cases share the flat start and differ through their
  prescribed first-event seeds. We tested those events separately in the
  42-case A1 audit across both seats. Training uses ordinary sampled orders
  in seat 0. Conditioning training on the first event would change the law.
- **Training and evaluation.** All trials used α = 0.1, γ = 0.95 and the
  high exploration schedule from 0.30 to 0.05 over the first 80% of training
  decisions. The five checkpoints are 0, 32, 128, 256 and 512 episodes.
  Every checkpoint uses a fresh, separately seeded set of 32 evaluation
  episodes with epsilon zero and uniform exact tie breaks. Training RNGs,
  values, visits and schedule position are checked before and after evaluation.
  Each point reports the preceding non-overlapping training block and a
  separate evaluation mean. The initial point has no training block.
  Totals are 1,234,944 training and 385,920 evaluation interactions. All
  four seed results carry equal weight. Checkpoints on a run are dependent.
- **Oracle and frozen values.** Only the offline analysis uses the true
  law. It checks the [C3 oracle](../design/oracle_api.md) configuration and
  fixed rival, starts at the actual inventories and horizon, and evaluates
  the saved greedy policy by backward induction over all its tied IDs.
  Unseen rows have nine zeros. Each comparison uses the same reward,
  discount and single terminal liquidation. The exact and sampled gaps
  subtract the corresponding frozen value or sampled return from the
  optimum. Profit is the undiscounted sum before inventory penalties.
- **Coverage.** At each time layer, propagate every positive-probability
  successor under any of the nine submissions from the actual start.
  Exclude time zero. The dense table retains all inventory pairs, a
  reachability flag and 18 counts per state, one per ID for training and
  one per ID pooled over evaluation checkpoints. The summary partitions
  reachable IDs into zero, 1–4 and 5+ visits. Conditional coverage uses
  only visited states. Effective coverage merges disabled-side aliases
  into three distinct quotes at each boundary. Evaluation visits never
  count toward training coverage.

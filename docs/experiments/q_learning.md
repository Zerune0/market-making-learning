# P3-B1 · train and check one Q learner

[Issue #14](https://github.com/Zerune0/market-making-learning/issues/14) ·
[Agent](../../src/qd2/agents/q_learning.py) · [Demo](../../scripts/demo_q_learning.py) ·
[Tests](../../tests/test_q_learning.py) · [P1-B1 equations](../design/q_learning.md)

Run these commands from the repository root with the project Python environment.

```sh
python scripts/demo_q_learning.py
python -m pytest -q tests/test_q_learning.py
```

The default command trains dealer 0 against a fixed wide quote (ID 8)
for eight sampled 50-step episodes on the accepted base market. It then
evaluates the saved table for two episodes with fresh evaluation streams.
This is a diagnostic for update and restart behavior. Production episode
counts remain open.

## What to inspect

The default output directory is `results/local/p3_b1/fixed_wide`. For
another attempt, pass a new path with `--output`. Keep these files local.

- `raw.jsonl` has 400 training and 100 evaluation steps. For each
  decision inspect the state, action ID, reward, next legal IDs, visit
  counts, epsilon, exploration flag and Q update under `dealers.dealer_0`.
  Episode and step indices start at zero.
- `summary.jsonl` contains the ten episode summaries.
- `training.db` is the [P2-B2 journal](checkpoint.md). The demo stops
  after 175 training steps, reopens this database and resumes in fresh
  objects. The database includes private environment state. Only the
  learner's own snapshot goes to its restore method.
- `checkpoint.json` contains metadata, the Q policy and three agent RNG
  states. Each policy row stores the state key, nine Q values and nine
  training visit counts. Load only `checkpoint.policy` for frozen evaluation.
- `checks.json` reports the seed, settings, source and config hashes, training
  and evaluation counts, restart comparison and frozen policy check. The
  revision is null outside a Git checkout. The source hash still records
  the exact implementation.

## Trace one update

The key is (own inventory, rival inventory, steps remaining). Unseen rows
read as nine zeros. On a training transition only the submitted ID in the
current row changes. The target uses the dealer's reward plus the shared
discount times the maximum over the **next legal IDs**. On the final
decision the target is the reward itself. It already includes liquidation.
No time-zero row is allocated.

| Example | Old Q | Reward | Next legal maximum | Target | New Q |
| --- | ---: | ---: | ---: | ---: | ---: |
| P1-B1 nonterminal, α = 0.5 and γ = 0.9 | 2 | 1 | 3 | 3.7 | 2.85 |
| P1-B1 terminal, α = 0.5 | 2 | 1 | — | 1 | 1.5 |
| Default episode 3, step 2, state (0, 0, 48), ID 6 | 0.017575 | 0 | 0.1665 | 0.158175 | 0.031635 |
| Default episode 0, step 49, state (0, 1, 1), ID 1 | 0 | 0.65 | — | 0.65 | 0.065 |

The last two rows are rounded for display. The sampled nonterminal update
adds 0.1 × (0.158175 − 0.017575) to the old entry. The terminal example
already includes a −0.20 liquidation adjustment. The tests independently
reconstruct the complete table and counts from the logged transitions.

## Selection and freezing

The diagnostic uses the [draft](../../configs/learner_draft.json) learning
rate 0.1 and high exploration schedule. The accepted public discount is
0.95. For global completed training decisions n, epsilon is
0.30 − 0.25 × min(n / 320, 1) in the default run. The gate, uniform
exploratory draw and uniform exact greedy tie draw use separate streams.
All nine IDs remain distinct at inventory limits. The market disables
bids at +2 and asks at −2. No terminal action is legal.

The restart comparison covers every step, summary, both agent snapshots
and their RNG states. The frozen phase uses epsilon zero, independent
tie breaks and separate runner visit counts. The Q table, training visits
and schedule index must remain unchanged. The agent sees public settings
and its own observation before acting. It uses its own observed reward
and next observation after both actions have been submitted.

## Fixed-opponent checks

```sh
python scripts/demo_q_learning.py --opponent fixed_narrow
python scripts/demo_q_learning.py --opponent random_legal
python scripts/demo_q_learning.py --fixture
```

The fixture option runs the separate three-step forced tape. The sampled
checks below used CPython 3.13.18 and master seed 20261221. Each opponent
has its own run ID. Counts cover training only.

| Opponent | Training states | Distinct state and ID pairs | Exploratory decisions | Restart and freeze |
| --- | ---: | ---: | ---: | --- |
| Narrow, ID 0 | 323 | 380 | 68 | Pass |
| Wide, ID 8 | 286 | 362 | 58 | Pass |
| Uniform legal | 296 | 363 | 53 | Pass |

Identical epsilon schedules can yield different visit counts. These samples
do not establish policy quality or convergence.

The separate [P3-A1 audit](https://github.com/Zerune0/market-making-learning/pull/101)
at [699727e](https://github.com/Zerune0/market-making-learning/commit/699727e196e3710f9e48a6a553282d13bd88d0c1)
passed all 42 cases with this learner. Seven scenarios, three opponents and
two seats produced 1,806 transitions, including six one-step cases. The
audit checks the fields received by the agent and generates its oracle
reference after all rollouts. With A's audit files available, reproduce it
using the command below. The demo and unit tests work independently of A's PR.

```sh
python scripts/check_agent_integration.py --agent qd2.agents.q_learning:QLearningAgent --agent-kwargs '{"alpha":0.1,"start":0.30,"end":0.05,"decay_decisions":40}'
```

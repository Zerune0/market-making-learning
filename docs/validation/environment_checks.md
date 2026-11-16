# Minimal simulator validation — issue #5

Status: local debug implementation validated on 2026-11-15; B/C review pending.
Source: the commit containing this report on feature/5-minimal-simulator, based
on main at 39440c9be7bf4e926a7cc53835a306297cffa783. No production approval is implied.

## Executed checks

Commands were run from the repository root using an isolated Python 3.13.5
environment on macOS/Apple Silicon. Installed test dependencies: pytest 9.2.0,
Ruff 0.17.4, NumPy 2.5.4 and pandas 3.1.1, plus their dependencies. The simulator
itself uses only the standard library. The full ten-package team environment
was not installed or certified by this check.

| Command | Observed result |
| --- | --- |
| python -m pytest -q | 17 passed, 21 subtests passed (15 new simulator tests plus 2 existing tests) |
| python -m ruff check . | All checks passed |
| python -m ruff format --check . | 10 files already formatted |
| python -m pip check | No broken requirements found in this isolated environment |
| python scripts/demo_environment.py --worked | Two forced trades; dealer 0 final cash/wealth 2 and inventory 0 |
| python scripts/demo_environment.py --seed 42 | Three stochastic steps, separate learner/audit packets, terminal liquidation |
| python scripts/demo_environment.py --enumerate | 21 initial outcome rows; probability sum 1.0 |

The standalone new-suite command also passed under Python 3.13.5:

```sh
python -m unittest discover -s tests -p test_market_environment.py -v
```

## Evidence and coverage

- Ten hand-calculated fixtures cover buy, sell, no-arrival, outside rejection,
  held-inventory price exposure, both boundaries, terminal long/short and
  terminal no-trade at both bounds. Expected values are literal independent
  arithmetic, not computed by the simulator. Ledger tolerance is 1e-10 currency.
- All 25 inventory pairs and 81 joint-action pairs have normalized transition
  mass (absolute tolerance 1e-12), bounded inventories and at most one execution.
- A zero-slope one-sided arrival gives independently expected probabilities
  1/3 each for dealer 0, dealer 1 and outside. Removing one or both disabled
  dealers gives (1/2,1/2) or outside probability 1, respectively.
- Separate exponential-weight arithmetic checks the nonzero slope, arrival and
  side probabilities. A 10,000-trial check against the uniform-choice case uses
  six binomial standard deviations as a broad debugging threshold. This is not
  evidence of statistical performance or a general Monte Carlo study.
- Dealer swapping reverses rewards/cash while preserving the enumerated
  distribution. Independently seeded swapped trajectories need not match.
- Invalid actions preserve state and RNG sequence; reset replays seeded runs;
  oracle enumeration consumes no random numbers; steps after terminal fail.
- Learner packet field checks exclude hidden fill parameters, probabilities and
  audit data. Current joint actions are revealed only in post-step feedback.

## Limits and next review

These are simulator/unit/smoke checks, not integrated learner experiments,
full-training reruns, performance measurements or formal verification. No actual
Q learner or estimated planner was available in inspected upstream main or the
local checkout. The demo uses two fixed-quote stubs supplied with this change.

The configuration, fill family, API and side-mask alias convention are debug
proposals. Issues #28/#29 require B/C review and approved values before they can
be called frozen. No approved base configuration is supplied. Issue #44's stubs
and C's transitions must be compared when available. No static Nash, joint-profit
benchmark or dynamic fixed-opponent oracle has been implemented or certified here.

Sampling and enumeration share the ledger implementation; their agreement is
not independent proof. Fixture arithmetic is the independent accounting check.
Validation on Windows and on the complete team dependency environment remains
pending. Keep this branch/PR in draft until the prerequisite reviews are resolved.

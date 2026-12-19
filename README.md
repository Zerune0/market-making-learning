# Fill-Model Learning versus Tabular Q-Learning in Competing Market Makers

This project compares two ways of learning to quote in a competitive market: explicitly estimating how quotes affect execution, and directly learning action values with tabular Q-learning.

**Status:** research planning and implementation setup. The environment, algorithms and experiments below describe the agreed study design, not completed experimental results.

## Research question

Under the same observable information, dynamic objective and comparable exploration opportunities, do explicit fill-model learning and tabular Q-learning produce different competitive outcomes?

We compare:

1. Q-learning vs. Q-learning.
2. A fill-model learner vs. Q-learning.
3. A fill-model learner vs. a fill-model learner.

The main outcomes are **spreads, trading volume, profits and inventory risk**. We also examine prediction errors, state–action coverage and opportunities for improvement against fixed opponents. We do not assume either algorithm performs better or that high spreads establish collusion.

## Planned market and algorithms

- Two market makers, one asset, discrete time and simultaneous quoting.
- A small discrete quote grid: three offsets per side, giving nine bid–ask combinations before inventory restrictions.
- At most one unit customer order per period, with an outside option allowing no trade.
- Five inventory levels per dealer: {-2, -1, 0, 1, 2}. Actions that would breach inventory limits are prohibited.
- An exogenous reference-price process and identical fees. Public inventories are a simplifying assumption.
- No latency, queue priority, adverse selection, deep RL or full limit order book in the main experiment.

The **Q-learning agent** learns a table of state–action values. The **fill-model agent** estimates execution probabilities and the opponent's action distribution, then plans over estimated state transitions. Once inventory is included, both agents optimize the same dynamic objective; the model-based agent is not restricted to one-period profit maximization.

For marked-to-market wealth W = cash + inventory × reference price, the per-period reward is the change in W minus a quadratic inventory penalty. Both agents use the same discount, horizon, inventory constraints and terminal-liquidation rules. Fees enter cash once. The final transition reward includes the nonpositive net liquidation adjustment once, relative to marked wealth; Q-learning has zero terminal bootstrap and the planner has boundary value V_0=0. No separate terminal value charges liquidation again. The specification fixes the exact parameters and event order before main experiments.

## Fair comparison and validation

Both agents receive the same permitted observations and cannot see the opponent's current quote before choosing their own. We align action sets, objectives, interaction budgets, tuning budgets and external exploration schedules, while measuring actual coverage. Different policies need not produce identical execution histories.

The fill-model agent uses a structural model assumption; this prior is disclosed as part of the comparison. Opponent-action estimates condition on the shared state, including inventories and time remaining, with explicit sparse-state fallbacks.

Validation uses the discrete no-inventory Nash and joint-profit benchmarks, accounting/probability checks, and dynamic best responses against fixed opponents. This is benchmark validation, not a claim to replicate a paper with incompatible assumptions. Joint-profit maximization need not benefit both dealers. Report distributions and uncertainty across independent seeds, including multimodal outcomes.

## Team

| Role | Member | Responsibilities | Cross-reviewer |
|---|---|---|---|
| A | @anirudhdusi08-ui | Environment, accounting, inventory rules, benchmarks and performance | C |
| B | @Zerune0 — Yingxuan Huang | Q-learning, exploration, experiment runner, coverage and saved runs | A |
| C | @sgp131-eng — Shriya Parvatikar | Fill estimation, opponent model, dynamic planning, diagnostics and analysis | B |

All three members read the core literature, write their module methods, review conclusions and contribute to the presentation.

## Deliveries and schedule

The [GitHub Project task table](https://github.com/users/Zerune0/projects/4/views/2) is the source of truth for assignments, dependencies and dates. Each row is a small usable delivery, with its deadline, assignee, reviewer and status visible in the table. The four-week work period runs from **December 21, 2026 through January 17, 2027**. All 72 task records, assignments, reviews and acceptance criteria remain in place. Completed work keeps its original dates. The Project README lists the handoffs and the issue descriptions identify what can start independently.

| Delivery window (ET) | Work and handoffs |
|---|---|
| Dec 21–26 | Check the shared parameters and three-machine setup. Build the simulator, runner and planner in parallel from the existing interface, then compare real fixtures and measure costs. |
| Dec 27–Jan 2 | Integrate the Q learner and estimated-transition planner. Run inventory and no-inventory pilots and verify accounting, coverage, restart behavior and timing. |
| Jan 3–5 | Recheck the saved baseline and run all three integrated pairings. C freezes the model on the tested configuration, A verifies compatibility and B records all three approvals by Jan 5 at 18:00. |
| Jan 5–10 | Launch only after admission. B releases batches, A audits each and C analyzes approved runs. Target completion by Jan 9 at 18:00. Reserve Jan 10 morning for retries and reconciliation, then issue the validated results. |
| Jan 11–13 | Deliver diagnostics, the reproducibility candidate on Jan 12 and the full report draft on Jan 13. Prepare scripts and draft methods during earlier runs. |
| Jan 14–17 | Complete independent reproduction and reconcile corrections. Circulate the report and slides Jan 15. B releases the package and A signs off Jan 16. C integrates the approved outputs by **Jan 17 at 18:00 ET**. |

Start with available specifications, fixtures or versioned drafts. Share the first usable output immediately. A pending review does not block independent work. Final checks require the actual validated inputs. There are no delivery deadlines on December 25 or January 1.

All dates and times use **America/New_York**. Wednesday meetings are planned for December 23 and 30 and January 6 and 13, **16:00–17:30 at Busch Student Center**. Confirm holiday venue and availability with the team. This schedule creates no room reservation.

## Delivery and risk controls

A delivery must include a usable artifact, commit or result, an exact example or reproduction command, and known limitations. A progress-only update is not completion. Reviewers provide initial feedback within 24 hours; blocking findings must be resolved before marking Done. Report likely delays before the deadline, with the current partial artifact and downstream impact.

Before launching the main matrix, measure actual training, evaluation, estimation/planning and I/O time, peak memory and effective concurrency on available hardware. Forecast the initial three-pairing, two-exploration-level matrix of approximately 30 seeds per setting, including **at least 30% additional compute reserve** for failures/reruns. Thirty seeds is an initial budget, not a precision guarantee. Save checkpoints and failed/retried seed records; audit and analyze batches while runs continue.

If the forecast does not fit, optimize execution and remeasure on available machines. Report any remaining schedule conflict before launch. Preserve the full task list, learning budgets, inventory, required pairings and fairness controls. Keep optional extensions outside the main study. Protect January 17 for final corrections, export and delivery.

## Reproducibility and final outputs

Each experiment should record its code version, configuration, seeds, training/evaluation modes, runtime and outputs. P1-B2 establishes the shared Python version, pinned initial dependencies and setup/fixture command on all three computers. P2-B1 checks deterministic real-simulator cases across machines; P5-B2 repeats integrated checks and measures machine-specific runtime. Record actual validation outcomes and declared floating-point tolerances. Each computer runs the complete environment and agents locally. Assign unique run IDs/seeds through a shared manifest and balance experiment conditions across machines before merging results. These are planned deliverables, not checks already performed.

Final outputs are an 8–12-page report plus appendices, an 8–10-slide presentation, and reproducible code/configurations/results. Clearly separate supported findings, null results, assumptions and unresolved questions. No publication or novelty claim is made by this README.

## Repository history

This repository previously described Z3-based matching-engine verification. Its current research direction is the market-making learning comparison above. The repository was renamed from `Zerune0/QD` to [`Zerune0/market-making-learning`](https://github.com/Zerune0/market-making-learning). Use the new URL for future links and clones. Existing issue and pull-request numbers are retained. For an existing local clone, update the remote with `git remote set-url origin https://github.com/Zerune0/market-making-learning.git`.

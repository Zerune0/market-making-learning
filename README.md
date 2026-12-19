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

The [GitHub Project task table](https://github.com/users/Zerune0/projects/4/views/2) is the source of truth for assignments, dependencies and dates. Each row is a small usable delivery, with its deadline, assignee, reviewer and status visible in the table. The four-week work period runs from **December 21, 2026 through January 17, 2027**. All 72 task records, owners and acceptance criteria remain in place. Completed work keeps its historical dates.

**Read deadlines in the owner’s time zone.** A and C use Eastern time (America/New_York, UTC−5). B (Zerune0) uses Beijing time (Asia/Shanghai, UTC+8). Beijing is 13 hours ahead during these four weeks. Each open issue gives both clocks, the suggested start date and the times its inputs are expected in the owner’s zone. A file arriving overnight can be picked up the next workday. No deadlines fall on Dec 25 or Jan 1 in the owner’s zone.

| Dates | Deliveries and handoffs |
|---|---|
| Dec 21–27 | A confirms parameter decisions and releases simulator fixtures. B shares the stub and runner commands before collecting machine reports. C checks the papers, likelihood and oracle. Compare actual outputs on all three computers and combine measured costs. |
| Dec 27–Jan 3 | Integrate the Q learner and estimated planner. Check both inventory modes, coverage, recovery and timing. Stage the restart from the validated P4 environment and model while B completes the forecast. |
| Jan 3–6 | Run integrated pilots on all three pairings. On Jan 5 ET, C freezes the model by 10:00 and A verifies compatibility by 15:00. B checks approvals and capacity by **Jan 6, 12:00 Beijing (Jan 5, 23:00 ET)**. |
| Jan 6–10 | Launch after approval. B releases completed batches, A audits each and C uses approved runs only. B hands off the complete manifest by **Jan 10, 12:00 Beijing (Jan 9, 23:00 ET)**. Report any retry changes by 20:00 Beijing on Jan 10. A locks the audit by 11:00 ET and C finishes primary estimates by 16:00 ET. |
| Jan 10–13 | Prepare protocols and methods during earlier runs. Deliver diagnostics, B’s reproducibility candidate on Jan 12 Beijing and the complete report draft on Jan 13 ET. |
| Jan 14–17 | A reproduces from the early candidate. C circulates the report and slides Jan 15 ET. B delivers the package by Jan 16, 20:00 Beijing, and A verifies it by Jan 16, 17:00 ET. C delivers by **Jan 17, 10:00 ET (23:00 Beijing)**. |

Share usable drafts immediately. For same-day handoffs, review preliminary artifacts in advance and recheck changes at delivery. Approval and final claims require actual evidence.

Wednesday check-ins fall on Dec 23 and 30 and Jan 6 and 13. The original 16:00–17:30 ET Busch Student Center slot is 05:00–06:30 the next day in Beijing. A and C can keep that slot and use B’s written update. For live discussion, a suggested alternative is 08:00–08:30 ET / 21:00–21:30 Beijing on the same Wednesday, subject to team availability. No meeting or room has been booked.

## Delivery and risk controls

A delivery must include a usable artifact, commit or result, an exact example or reproduction command, and known limitations. A progress-only update is not completion. Reviewers provide initial feedback within 24 hours; blocking findings must be resolved before marking Done. Report likely delays before the deadline, with the current partial artifact and downstream impact.

Before launching the main matrix, measure actual training, evaluation, estimation/planning and I/O time, peak memory and effective concurrency on available hardware. Forecast the initial three-pairing, two-exploration-level matrix of approximately 30 seeds per setting, including **at least 30% additional compute reserve** for failures/reruns. Thirty seeds is an initial budget, not a precision guarantee. Save checkpoints and failed/retried seed records; audit and analyze batches while runs continue.

If the forecast does not fit, optimize execution and remeasure on available machines. Report any remaining schedule conflict before launch. Preserve the full task list, learning budgets, inventory, required pairings and fairness controls. Keep optional extensions outside the main study. Reserve the end of January 16 and the morning of January 17 ET for corrections, export and delivery.

## Reproducibility and final outputs

Each experiment should record its code version, configuration, seeds, training/evaluation modes, runtime and outputs. P1-B2 establishes the shared Python version, pinned initial dependencies and setup/fixture command on all three computers. P2-B1 checks deterministic real-simulator cases across machines; P5-B2 repeats integrated checks and measures machine-specific runtime. Record actual validation outcomes and declared floating-point tolerances. Each computer runs the complete environment and agents locally. Assign unique run IDs/seeds through a shared manifest and balance experiment conditions across machines before merging results. These are planned deliverables, not checks already performed.

Final outputs are an 8–12-page report plus appendices, an 8–10-slide presentation, and reproducible code/configurations/results. Clearly separate supported findings, null results, assumptions and unresolved questions. No publication or novelty claim is made by this README.

## Repository history

This repository previously described Z3-based matching-engine verification. Its current research direction is the market-making learning comparison above. The repository was renamed from `Zerune0/QD` to [`Zerune0/market-making-learning`](https://github.com/Zerune0/market-making-learning). Use the new URL for future links and clones. Existing issue and pull-request numbers are retained. For an existing local clone, update the remote with `git remote set-url origin https://github.com/Zerune0/market-making-learning.git`.

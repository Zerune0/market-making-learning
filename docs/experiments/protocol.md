# Experiment protocol for B, A and C

**P1-B3 · v1 · 20 December 2026 · draft for review**

Related issues [#45](https://github.com/Zerune0/market-making-learning/issues/45), [#29](https://github.com/Zerune0/market-making-learning/issues/29) and [#13](https://github.com/Zerune0/market-making-learning/issues/13).

The proposed primary outcome is the mean executable market quoted spread in frozen evaluation. Compare Model–Model with Q–Q separately at each exploration intensity. Report the mixed pairing alongside both, with the model and Q dealer identified separately. A high spread alone does not establish collusion.

## Review the plan and sample logs

From the repository root with Python 3.13, check the [180 planned rows](../../configs/experiment_manifest_draft.csv) and compare the [fixed example](../design/log_schema.md) with the hand-calculated A3 replay.

```sh
python scripts/build_experiment_manifest.py --check
python -m pytest -q tests/test_experiment_protocol.py
```

The first command compares the CSV to the current configuration. The second checks the design, stream separation and saved example. To regenerate the CSV, omit `--check` after reviewing the [plan](../../configs/experiment_draft.json), [base proposal](../../configs/base.json) and [learner draft](../../configs/learner_draft.json). Retain previous versions when results exist.

## Shared settings under review

The [A3 proposal](../design/reward_and_limits.md) supplies the candidate horizon, inventory bounds, quote grid, costs and discount. The plan records A3's combined parameter and fixture fingerprint. Regeneration stops if that identity changes. Use the [A2 interface](../design/agent_api.md) with both dealers starting at zero cash and inventory and a reference price of 100. The candidate discount is 0.95 per step, the fee is 0.05 per fill and the final reward includes a single liquidation adjustment of −0.2 times absolute inventory. The terminal Q bootstrap and the planner boundary value are zero.

All nine IDs remain legal at each decision. At +2, disable bids and group submissions by ask index. At −2, disable asks and group by bid index. Each boundary has three active quotes. Retain nine distinct Q entries and report effective-group coverage separately. At the horizon there is no next decision.

## Matrix and comparison rules

| Pairing | Low exploration | High exploration | Dealer assignments |
| --- | ---: | ---: | --- |
| Q–Q | 30 seeds | 30 seeds | Two independent Q tables |
| Model–Q | 30 seeds | 30 seeds | Model in seat 0 for even replicates and seat 1 for odd replicates |
| Model–Model | 30 seeds | 30 seeds | Two independent estimators and planners |

The initial target is 180 independently seeded training runs. Every cell gets the same training and evaluation length. Each episode has 50 periods in the candidate design, including evaluation. The number of episodes in each phase remains open pending inventory pilots. A blank count means **unresolved**. No main run can start from this draft.

- Both agents see only A2 pre-action observations and public settings. Collect both actions before one joint step. Give both agents separate copies of the public result only after execution. Keep the environment RNG, private coefficients, cash audit and oracle outside their inputs.
- Apply the same exploration rule once per decision for each algorithm. Use low ε from 0.10 to 0.01 or high ε from 0.30 to 0.05. With zero-based global training decision `n` and `D = max(1, floor(0.8 × training decisions per dealer))`, use `start + (end − start) × min(n/D, 1)`. No episode reset. Sample uniformly among legal IDs on the random branch. On the greedy branch break exact ties uniformly over sorted maxima. An exploratory draw that happens to be greedy still counts as exploration. Do not apply a second ε inside a wrapped agent.
- Q starts at zero with constant step size 0.1. The model candidate starts from the public grid with intercept 0, slope `log(2)/(max offset − min offset)`, arrival estimate 0.5, initial buy share 0.5 updated with a Beta(1,1) prior and uniform effective opponent groups. The reference refits every 25 decisions and at episode ends. See the [planner design](../design/model_planner.md) for sparse states and failed fits. The structural prior is an explicit informational assumption, independent of the simulator's private inputs. C's final settings are pending.
- Both algorithms get one default configuration each and zero outcome-selected alternatives. The two ε treatments are comparisons, never tuning candidates. Changes require an equal predeclared number of candidates, pilot seeds, interactions and selection criterion per algorithm, with all attempts recorded before main evaluation. Keep tuning and pilot run IDs separate from main IDs.
- Evaluate the last complete checkpoint at the common budget. Set ε to zero and disable learning, fit, forgetting, training visit increments and schedule changes. Use fresh evaluation streams for market draws and exact ties. Record evaluation visits separately. Verify both saved learning states are unchanged. Do not select the most profitable checkpoint.
- For the mixed-pairing check, first swap all labels, initial accounts, action owners and winners on the deterministic trace. Require identical market metrics and exchanged dealer records. On stochastic pilots, also swap the algorithms, carry policy streams with the algorithm and hold market inputs fixed for matched diagnostics. Verify identity handling and compare role-level summaries. Allocation draw order may change paths. Keep paired diagnostics out of the independent main seed count.

## Measurement

Use the pre-action price `S` and post-execution inventory `q′` before liquidation. All monetary amounts use the common currency. One order has size one. The [schema](../design/log_schema.md) gives the raw and summary fields.

| Measure | Computation and denominator |
| --- | --- |
| Market quoted spread, primary | Lowest active ask minus highest active bid, in currency per unit. Average over periods with both sides available, even with no arrival. Report eligible and total periods. Different dealers may supply the best prices. |
| Dealer quoted spread | Own ask minus own bid, averaged only over that dealer's two-sided periods. |
| Executed spread | Full effective spread `2 × abs(execution price − S)` per filled unit. Divide by market fills or that dealer's fills, respectively. No fills means missing. |
| Volume and no-trade | Count each trade once. Volume per period is total units divided by all periods. No-trade rate counts no arrival plus outside choices divided by all periods. Outside rate uses arrivals only, including forced rejection when both dealers are disabled. |
| Economic profit | Per dealer, sum marked wealth changes plus the terminal adjustment. Equivalently, final liquidated cash minus initial marked wealth. This includes the execution fee once. No inventory penalty or discount enters profit. |
| Learning reward and return | Period reward equals economic profit increment minus `0.1 × q′²`. Report its sum and `Σ γ^t r_t` separately in currency per episode. Step zero has weight one. |
| Inventory risk | Mean `q′²` in squared asset units and fraction of periods with `abs(q′) = 2`, each divided by all periods including the last pre-liquidation observation. |

Pool numerators and eligible denominators within each seed before comparing seeds. For profit and returns take the mean over complete episodes for each seed. Keep missing values null at zero denominator and report how many seeds contribute. Within a cell give each usable seed equal weight. Report sample size, distribution, mean, median and uncertainty across training seeds. Proposed intervals use 10,000 bootstrap resamples of whole training runs within each cell, retaining both dealers together and stratifying mixed runs by seat. Report 2.5% and 97.5% quantiles and save the analysis RNG seed. Show each exploration contrast separately. Report joint profit as the sum of both profits. Never multiply market volume by two.

## Pilot decisions, retries and admission

1. Before looking at main outcomes, use inventory pilots to inspect legal-state visits by time, action gaps, frozen performance stability, failure rates, memory and measured elapsed time. Compare successive budget checkpoints in every cell. Where important visited states still lack explored actions or estimates drift beyond pilot uncertainty, test a longer common budget across all cells. Agree numeric thresholds and a common stopping budget before launch. Keep the fixed-budget interpretation if stability remains uncertain.
2. Use pilot variance and a pre-agreed precision target to decide whether 30 seeds per cell suffice. If the forecast misses the target, add equal, consecutively numbered blocks across cells before main launch or report limited precision. Never stop or add runs based on the direction of an effect.
3. Cost all phases with measured concurrency, I/O and at least 30% extra rerun capacity. Fix episode counts, decay length, settings, versions, seeds, code revision and output locations in the separately approved P5 manifest. Require A/B/C decisions and real-environment checks. Save the config and actual executed revision for each run.
4. Retain every failed, interrupted or retried attempt with cause, files, status and original run ID. Give retries distinct attempt paths, keep the original seed and document changed code. Include at most one validated completion per planned run. Report exclusions and open failures by cell. Mark changes after observing main results as exploratory and retain the original analysis.

## Review status

A and C should confirm the metric denominators, initialization, seed streams and evaluation rules. A3 v2 environment parameters were accepted. Inventory pilots and the final compute budget remain open. See the [preliminary measurements](compute_budget.md). This draft authorizes no main runs.

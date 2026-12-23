# P1-C3: Overlap with the five nearest papers

Issue: [P1-C3 / #61](https://github.com/Zerune0/market-making-learning/issues/61).
Status: **revised after B review**, 2026-12-24. The row-level record, with links and
reading depth for every paper, is [nearest_papers.csv](nearest_papers.csv).

This memo states what each paper shares with our study and what it leaves open.
It is not a literature survey. No paper here was used as a source of parameter
values, and no claim of novelty is made.

## 1. What our study compares

Two dealers quote on a 3×3 offset grid with public inventories in {-2..2} and a
finite horizon. A tabular Q-learner (B) is compared with a learner that fits a
masked multinomial-logit fill model plus a state-conditioned opponent model and
plans by backward induction (C). Both use the same reward, discount, masks and
exploration schedule (see [protocol](../experiments/protocol.md)).

## 2. The five papers

| # | Paper | Read | Shares with us | Differs from us |
| --- | --- | --- | --- | --- |
| 1 | Han (2022), *Cooperation between Independent Market Makers*, Quantitative Finance 22(11) | arXiv full text, Secs. 2-5 | Independent tabular Q market makers on a discrete spread grid; quadratic inventory penalty; Nash vs joint-profit benchmarks | Dealers tied for the best quote split the order equally. Boltzmann exploration, stateless or one-lag memory, no model-based learner |
| 2 | Cartea, Chang & Penalva (2022), *Algorithmic Collusion in Electronic Markets: The Impact of Tick Size*, SSRN working paper | Full text via third-party copy, Secs. 1-6 | Two market makers, discrete price grid, Q-learning compared with learners that use more information | No inventory or MNL fill model. The baseline is stateless with private noisy payoffs. §6.4 tests memory of the previous joint action. |
| 3 | Cont & Xiong (2024), *Dynamics of Market Making Algorithms in Dealer Markets*, Mathematical Finance 34(2) | Full text (team, aedeaef) | Competing dealers with bounded inventory; Nash vs Pareto benchmarks | Continuous time, intensity control, deep actor-critic learners; rival inventory not public |
| 4 | Asker, Fershtman & Pakes (2022), *Artificial Intelligence, Algorithm Design, and Pricing*, AEA P&P 112 | Full text (team, aedeaef) | Shows the information and update rule given to a learner changes prices | Bertrand duopoly, one state, myopic payoffs |
| 5 | Sliwinski, Treetanthiploet, Siska & Szpruch (2025), *Competitive Pricing Using Model-Based Bandits*, Computational Economics 66(6) | Full text (team, aedeaef) | Explicit structural response model versus model-free learning in competition | One-stage game, Bayesian bandits, no inventory or horizon |

P1-C3 added papers 1 and 2 and rechecked the bibliographic records for papers
3–5. [Han’s preprint bibliography](https://arxiv.org/pdf/2206.05410#page=17)
lists Calvano et al. (2020). The [October 2022 Cartea et al. bibliography](https://www.smallake.kr/wp-content/uploads/2022/12/SSRN-id4105954.pdf#page=38)
cites Asker, Fershtman and Pakes’ [2021 NBER working paper 28535](https://www.nber.org/papers/w28535).
Row 4 covers their separate [2022 AEA article](https://doi.org/10.1257/pandp.20221059).

## 3. Direct overlap

- **Tabular Q-learning can hold spreads above the competitive level in market
  making** (Han §§4.1–4.3 and Cartea et al., October 2022, §5.1, Figs. 3–4).
  Neither paper uses a public inventory state, an MNL fill rule with an outside
  option, or a finite horizon. These differences limit direct comparison with our Q-Q cell.
- **Information and update rules change what learners converge to, but the two papers show different things.** Asker et al. (§III, Fig. 1) compare *prices*:
  myopic learners that update all prices using counterfactual information price
  closer to the static Bertrand level than learners that update only the chosen
  price. Cartea et al. (October 2022 version) prove *convergence*, not selection:
  Proposition 1 covers Cross learning and EXP3, and Proposition 2 covers
  frequency-adjusted and synchronous Q-learning under assumptions that include a
  partnership game and a sufficiently large τ. Convergence to a pure Nash
  equilibrium does not mean the most competitive equilibrium is selected. Our
  model-based learner gains counterfactual reasoning from a structural assumption
  (the fitted MNL), not from extra feedback: it sees the same post-action
  `StepResult` as the Q-learner. That structural prior is disclosed as part of the
  comparison.
- **A structural response model changes learning in competition** (Sliwinski et al.
  Secs. 3, 5). It is the nearest model-based-vs-model-free comparison, but in a
  one-stage game. Ours adds inventory dynamics, so the planner's advantage or
  disadvantage can come from valuing future inventory, not only from sample
  efficiency.
- **Inventory changes competitive outcomes** (Han Table 4; Cont & Xiong Secs. 2-4).
  This motivates keeping inventory in the main design rather than in an extension.

## 4. What none of the five does

No paper found compares a fitted fill-model planner with tabular Q-learning
between competing market makers under the same observations, objective and
exploration budget. This is a statement about these five papers and their
reference lists as read for P1-C3, not a claim of novelty.

## 5. Unresolved uncertainty

1. Han's and Cartea et al.'s fill rules (best quote wins; latency shuffling) differ
   from our MNL. Whether their supra-competitive results depend on that rule is open.
2. All Cartea et al. section numbers refer to the October 2022 copy linked above.
   The [SSRN record](https://doi.org/10.2139/ssrn.4105954) lists a retitled revision
   dated 20 January 2026. Verify its text and numbering before citing that revision.
3. Han's published version was not compared with the arXiv preprint.
4. The longer Asker, Fershtman & Pakes (2024) article in the Journal of Economics &
   Management Strategy and Calvano et al. (2020, AER), the common root of this
   literature, were identified from reference lists but not read for P1-C3. They are
   background, not part of the five.
5. All five papers use learners whose state excludes rival inventory, or use no
   state at all. Our public-inventory assumption is ours and is disclosed in the
   README.

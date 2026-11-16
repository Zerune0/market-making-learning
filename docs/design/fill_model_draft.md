# P1-C1: Fill-Model Parameterization, Identifiability, and Data Contract Draft

## 1. Plain-English Customer Choice Model with Inventory Constraints
At each discrete time step $t$, at most one unit customer order (buy or sell) arrives. The environment enforces strict inventory bounds $-2 \le q_{i,t} \le 2$ for each dealer $i \in \{1, 2\}$. Consequently, a dealer at an inventory boundary is prohibited from quoting on the side that would breach its limit:
- **Customer BUY order (`order_side == "buy"`):** Customer seeks to buy 1 unit from a dealer's **ask** ($\delta_{i,t}^{\text{ask}}$). Dealer $i$ is available on the ask side if and only if $q_{i,t} > -2$ (indicated by ask action mask $m_{i,t}^{\text{ask}} = 1$; if $q_{i,t} = -2$, $m_{i,t}^{\text{ask}} = 0$ and Dealer $i$ cannot sell).
- **Customer SELL order (`order_side == "sell"`):** Customer seeks to sell 1 unit to a dealer's **bid** ($\delta_{i,t}^{\text{bid}}$). Dealer $i$ is available on the bid side if and only if $q_{i,t} < +2$ (indicated by bid action mask $m_{i,t}^{\text{bid}} = 1$; if $q_{i,t} = +2$, $m_{i,t}^{\text{bid}} = 0$ and Dealer $i$ cannot buy).

Let $m_{i,t} \in \{0, 1\}$ denote whether Dealer $i$ is **available** (unmasked) on the active customer order side at step $t$, and let $\mathcal{C}_t = \{i \in \{1, 2\} : m_{i,t} = 1\}$ be the active dealer choice set. The customer chooses among the available dealers in $\mathcal{C}_t$ and the **outside option (`no_trade`)**, which always remains available.

We model this discrete decision via an **inventory-constrained multinomial logit (MNL)** choice model. Conditional on a customer arrival opportunity, an available dealer $i \in \mathcal{C}_t$ with active-side quote offset $\delta_{i,t}$ yields latent utility $U_{i,t} = \alpha - \beta \delta_{i,t} + \varepsilon_{i,t}$, while the outside option yields $U_{0,t} = \varepsilon_{0,t}$ (normalized to zero mean):

$$P(y_t = i \mid \delta_{1,t}, \delta_{2,t}, m_{1,t}, m_{2,t}) = \frac{m_{i,t} \exp(\alpha - \beta \delta_{i,t})}{1 + \sum_{j \in \{1, 2\}} m_{j,t} \exp(\alpha - \beta \delta_{j,t})}, \quad i \in \{1, 2\}$$

$$P(y_t = 0 \mid \delta_{1,t}, \delta_{2,t}, m_{1,t}, m_{2,t}) = \frac{1}{1 + \sum_{j \in \{1, 2\}} m_{j,t} \exp(\alpha - \beta \delta_{j,t})}$$

- **Boundary behavior:** When Dealer $i$ hits an inventory limit on the active side ($m_{i,t} = 0$), it is excluded from the customer choice set $\mathcal{C}_t$, receives **zero execution probability** ($P(y_t = i) = 0$), and drops out of the denominator. For example, if Dealer 2 is masked ($m_{2,t} = 0$) while Dealer 1 is available ($m_{1,t} = 1$), the choice reduces to a binary logit between Dealer 1 and `no_trade`: $P(y_t = 1) = \frac{\exp(\alpha - \beta \delta_{1,t})}{1 + \exp(\alpha - \beta \delta_{1,t})}$. If both dealers are masked ($m_{1,t} = m_{2,t} = 0$), $P(y_t = 0) = 1$ deterministically.
- **$\alpha$ (baseline attractiveness):** Measures customer willingness to trade at zero offset relative to walking away.
- **$\beta > 0$ (price sensitivity):** Measures how sharply execution probability drops as an available dealer widens its spread $\delta_{i,t}$.

### No Arrival vs. Rejected Trading Opportunity
It is critical to separate two events that both result in zero inventory change:
- **No arrival (`no_arrival`):** No customer entered the market during step $t$. No choice occurred, so this observation carries zero information about $(\alpha, \beta)$ and is excluded from the conditional fill likelihood.
- **Rejected trading opportunity (`no_trade`):** A customer arrived, observed the unmasked quotes in $\mathcal{C}_t$, and chose the outside option. This is an informative observation ($y_t = 0$) included in estimation whenever $|\mathcal{C}_t| \ge 1$.

*(Note: $P(y_t = i \mid \cdot)$ is a discrete-step conditional fill probability given an opportunity, not a continuous-time Poisson arrival intensity.)*

---

## 2. Parameter Identifiability and Required Exploration
- **Identifiable parameters:** When unmasked quotes $\delta_{1,t}, \delta_{2,t}$ vary across the 3 discrete quote offsets per side and arrival opportunities are separated from `no_arrival`, both $\alpha$ (pinned down by the overall `no_trade` share) and $\beta$ (pinned down by how fill shares shift across spread levels and between single-dealer vs. two-dealer choice sets) are jointly identifiable.
- **Confounded regimes:**
  1. *Zero / near-zero quote variation:* If available dealers play nearly constant quotes (e.g., $\delta_{1,t} \approx \delta_{2,t} \approx \bar{\delta}$), the data only identifies the single composite scalar $\alpha - \beta \bar{\delta}$; $\alpha$ and $\beta$ cannot be separated.
  2. *Unobserved rival quotes or missing action masks:* Estimating fills without knowing $\delta_{2,t}$ or without knowing when $m_{2,t} = 0$ mis-specifies the denominator and causes omitted-variable / choice-set bias whenever inventory boundaries are reached.
  3. *Conflating `no_arrival` with `no_trade`:* Treating `no_arrival` periods as `no_trade` biases $\alpha$ downward.
- **Exploration requirement:** To recover $(\alpha, \beta)$ online without true simulator parameters, the agent must execute exploratory quote variation across all feasible unmasked offsets (aligned with Team B's external exploration schedule) so the estimation buffer covers diverse $(\delta_1, \delta_2)$ pairs.

---

## 3. Shared Environment Consistency & Post-Action Data Schema (Teams A & B)
In coordination with Teams A and B, our estimation pipeline relies on four shared environment invariants:
1. **Post-action quote observability:** Both dealers submit quotes simultaneously, and both dealers' realized bid/ask offsets $(\delta_{1,t}, \delta_{2,t})$ are revealed and logged after each step $t$.
2. **Explicit separation of `no_arrival` vs. `no_trade`:** The environment logs `opportunity_occurred` separately from `outcome` so `no_arrival` steps are cleanly filtered out of the conditional fill likelihood.
3. **Consistent inventory bounds & action masks:** Inventory limits $-2 \le q_{i,t} \le 2$ and side-specific action masks $(m_{i,t}^{\text{bid}}, m_{i,t}^{\text{ask}})$ are defined identically across Team A's environment, Team B's runner, and Team C's planner.
4. **Strict no-leakage estimation:** The estimator uses **only** post-action observable records—never hidden simulator parameters $(\alpha_{\text{true}}, \beta_{\text{true}}, p_{\text{arr, true}})$ or unrevealed pre-step rival quotes.

| Field Name | Description |
| :--- | :--- |
| `step_t` / `timestamp` | Discrete period index $t$ and horizon time remaining $T - t$. |
| `opportunity_occurred` | Boolean indicating whether a customer order arrived (`True`) or `no_arrival` (`False`). |
| `order_side` | Customer order direction (`buy` or `sell`, or `none` if `no_arrival`). |
| `shared_state` | Public inventories $(q_{1,t}, q_{2,t}) \in \{-2, -1, 0, 1, 2\}^2$ and reference price $S_t$. |
| `action_masks` | Boolean masks $(m_{1,t}^{\text{bid}}, m_{1,t}^{\text{ask}}, m_{2,t}^{\text{bid}}, m_{2,t}^{\text{ask}})$ enforcing $-2 \le q_{i,t} \le 2$. |
| `realized_quotes` | Both dealers' chosen bid and ask offsets $(\delta_{1,t}, \delta_{2,t})$, revealed **after** simultaneous actions. |
| `outcome` | Observed execution result: `dealer_1`, `dealer_2`, or `no_trade` (defined when `opportunity_occurred == True`). |

### A/B Interface Coordination
- **Team A alignment (PR #81 / `docs/design/environment.md`):** Confirmed that Team A's environment design exposes both dealers' realized quotes/offsets after simultaneous actions, logs `no_arrival` separately from `no_trade`, enforces inventory limits $-2 \le q \le 2$ by disabling infeasible quote sides, and uses a deterministic 9-action ID space.
- **Team B compatibility:** The post-action transition record (`shared_state`, `action_masks`, `realized_quotes`, `outcome`) uses the exact observable state/action fields consumed by Team B's Q-learning runner without requiring any hidden simulator parameters.
- **Remaining open interface detail:** Confirming whether the simulator emits an explicit boolean `action_mask` alongside the 9 action IDs at boundary states ($q = \pm 2$) or derives it deterministically from $q$ (tracked as a pending item for P1-A2 in PR #81).

---

## 4. Proposed Estimable Fill Model, Masking in MLE, and Limitations
Let $\mathcal{T}_{\text{est}} = \{t \le T : \text{opportunity\_occurred}_t = \text{True} \text{ and } (m_{1,t} + m_{2,t}) \ge 1\}$ denote the set of customer arrival opportunities where at least one dealer is unmasked on the active side. Using **only** revealed post-action data, we estimate $\theta = (\alpha, \beta)$ via **Maximum Likelihood Estimation (MLE)**:

$$\ell(\alpha, \beta) = \sum_{t \in \mathcal{T}_{\text{est}}} \log P(y_t \mid \delta_t, m_t; \alpha, \beta)$$

where $\delta_t = (\delta_{1,t}, \delta_{2,t})$, $m_t = (m_{1,t}, m_{2,t})$, and $y_t \in \mathcal{C}_t \cup \{0\}$ is the realized outcome under the valid choice set. Evaluating $\log P(y_t \mid \delta_t, m_t; \alpha, \beta)$ solely on the observed outcome $y_t$ avoids undefined $0 \cdot \log(0)$ terms from masked dealers ($m_{i,t} = 0$).

### How Action Masks Affect the MLE Likelihood
1. **Dynamic denominator adjustment:** At each step $t \in \mathcal{T}_{\text{est}}$, the log-sum-exp normalizer $\log\left(1 + m_{1,t} e^{\alpha - \beta \delta_{1,t}} + m_{2,t} e^{\alpha - \beta \delta_{2,t}}\right)$ includes **only** the unmasked dealer(s), preventing masked boundary states from artificially depressing estimated fill probabilities.
2. **Zero-information degenerate steps excluded:** If both dealers are simultaneously at opposing boundaries such that $m_{1,t} = m_{2,t} = 0$ on the arriving order side, then $P_0 = 1$ regardless of $(\alpha, \beta)$ ($\log P_0 = 0$), contributing zero gradient to the likelihood and cleanly excluding degenerate steps from $\mathcal{T}_{\text{est}}$.
3. **Single-dealer boundary identification:** Steps where one dealer is masked ($m_{2,t} = 0, m_{1,t} = 1$) remain in $\mathcal{T}_{\text{est}}$ as valid binary-logit observations that directly help identify $(\alpha, \beta)$ without rival quote confounding.

*(Online updates recompute $\hat{\theta}_t$ from observed interaction histories; they do not perform synchronous counterfactual updates across unvisited states.)*

### Known Limitations
1. **Parametric specification:** Assumes linear utility in spread offsets and symmetric $\beta$ across both dealers and order sides; if the true simulator uses non-linear fill curves or side-asymmetric sensitivities, MLE estimates represent a best parametric projection.
2. **Cold-start variance:** Early in an episode before sufficient exploratory quote variation accumulates, $\hat{\theta}_t$ may have high variance or weak identifiability, requiring a regularized prior or fallback rule (specified in P1-C2 / P1-C3).
3. **Separate arrival estimation:** Because the conditional MNL model conditions on `opportunity_occurred == True`, estimating unconditional transition probabilities for dynamic planning requires separately tracking the empirical arrival rate $\hat{p}_{\text{arr}}$.
4. **No novelty claim:** Standard MNL discrete-choice MLE combined with dynamic programming is an established structural benchmark used here solely for a controlled comparison against tabular Q-learning.

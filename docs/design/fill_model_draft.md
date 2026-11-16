# P1-C1: Fill-Model Parameterization, Identifiability, and Data Contract Draft

## 1. Plain-English Customer Choice Model
At each discrete time step $t$, at most one unit customer order (buy or sell) arrives. When a customer trading opportunity occurs on a given side, the customer observes the active quote offsets posted simultaneously by **Dealer 1** ($\delta_{1,t}$) and **Dealer 2** ($\delta_{2,t}$), and chooses among three mutually exclusive outcomes:

1. **Trade with Dealer 1 (`dealer_1`):** Customer accepts Dealer 1's quote offset $\delta_{1,t}$.
2. **Trade with Dealer 2 (`dealer_2`):** Customer accepts Dealer 2's quote offset $\delta_{2,t}$.
3. **No Trade (`no_trade`):** Customer rejects both quotes and takes the outside option.

We model this discrete decision via a **multinomial logit (MNL)** choice framework. Conditional on a customer arrival opportunity, the customer assigns latent utility $U_{i,t} = \alpha - \beta \delta_{i,t} + \varepsilon_{i,t}$ to dealer $i \in \{1, 2\}$ and $U_{0,t} = \varepsilon_{0,t}$ to the outside option (normalized to zero mean), where $\varepsilon$ are i.i.d. Type-I Extreme Value shocks:

$$P(y_t = 1 \mid \delta_{1,t}, \delta_{2,t}) = \frac{\exp(\alpha - \beta \delta_{1,t})}{1 + \exp(\alpha - \beta \delta_{1,t}) + \exp(\alpha - \beta \delta_{2,t})}$$

$$P(y_t = 2 \mid \delta_{1,t}, \delta_{2,t}) = \frac{\exp(\alpha - \beta \delta_{2,t})}{1 + \exp(\alpha - \beta \delta_{1,t}) + \exp(\alpha - \beta \delta_{2,t})}$$

$$P(y_t = 0 \mid \delta_{1,t}, \delta_{2,t}) = \frac{1}{1 + \exp(\alpha - \beta \delta_{1,t}) + \exp(\alpha - \beta \delta_{2,t})}$$

- **$\alpha$ (baseline attractiveness):** Measures customer willingness to trade at zero offset relative to walking away.
- **$\beta > 0$ (price sensitivity):** Measures how sharply execution probability drops as a dealer widens its spread $\delta_{i,t}$.

### No Arrival vs. Rejected Trading Opportunity
It is critical to separate two events that both result in zero inventory change:
- **No arrival:** No customer entered the market during step $t$. No choice occurred, so this observation carries zero information about $(\alpha, \beta)$ and is excluded from the conditional fill likelihood.
- **Rejected trading opportunity (`no_trade`):** A customer arrived, observed $(\delta_{1,t}, \delta_{2,t})$, and chose the outside option because both spreads were unattractive. This is an informative observation ($y_t = 0$) included in estimation.

*(Note: $P(y_t = i \mid \delta_{1,t}, \delta_{2,t})$ is a discrete-step conditional fill probability given an opportunity, not a continuous-time Poisson arrival intensity.)*

---

## 2. Parameter Identifiability and Required Exploration
- **Identifiable parameters:** When both $\delta_{1,t}$ and $\delta_{2,t}$ vary independently across the 3 discrete quote offsets per side and arrival opportunities are separated from non-arrivals, both $\alpha$ (pinned down by the overall `no_trade` share) and $\beta$ (pinned down by how market share shifts across different spread levels) are jointly identifiable.
- **Confounded regimes:**
  1. *Zero / near-zero quote variation:* If both dealers play nearly constant quotes (e.g., $\delta_{1,t} \approx \delta_{2,t} \approx \bar{\delta}$), the data only identifies the single composite scalar $\alpha - \beta \bar{\delta}$; $\alpha$ and $\beta$ cannot be separated.
  2. *Unobserved rival quotes:* Estimating fills using only $\delta_{1,t}$ without $\delta_{2,t}$ causes omitted-variable bias whenever rival quotes correlate with shared inventory states.
  3. *Conflating non-arrivals with `no_trade`:* Treating non-arrival periods as `no_trade` biases $\alpha$ downward.
- **Exploration requirement:** To recover $(\alpha, \beta)$ online without true simulator parameters, the agent must execute exploratory quote variation across all feasible discrete offsets (aligned with Team B's external exploration schedule) so the estimation buffer covers off-equilibrium $(\delta_1, \delta_2)$ pairs.

---

## 3. Required Post-Action Data Schema (Request to Teams A & B)
To estimate the fill model online using strictly observable post-action logs, Team A's environment and Team B's runner must provide the following fields after each step $t$:

| Field Name | Description |
| :--- | :--- |
| `step_t` / `timestamp` | Discrete period index $t$ and horizon time remaining $T - t$. |
| `opportunity_occurred` | Boolean indicating whether a customer order arrived at step $t$. |
| `order_side` | Customer order direction (`buy` or `sell`, or `none` if no arrival). |
| `shared_state` | Public inventories $(q_{1,t}, q_{2,t}) \in \{-2, -1, 0, 1, 2\}^2$ and reference price $S_t$. |
| `action_masks` | Boolean masks indicating feasible bid/ask quote offsets for each dealer given inventory bounds. |
| `realized_quotes` | Both dealers' chosen bid and ask offsets $(\delta_{1,t}, \delta_{2,t})$, revealed **after** simultaneous actions are submitted. |
| `outcome` | Observed execution result: `dealer_1`, `dealer_2`, or `no_trade` (when `opportunity_occurred == True`). |

---

## 4. Proposed Estimable Fill Model and Known Limitations
Using only the post-action revealed opportunities $\mathcal{T}_{\text{opp}} = \{t \le T : \text{opportunity\_occurred}_t = \text{True}\}$ (and never accessing true simulator parameters), we estimate $\theta = (\alpha, \beta)$ via **Maximum Likelihood Estimation (MLE)**:

$$\hat{\theta}_t = \arg\max_{\alpha, \beta} \sum_{\tau \in \mathcal{T}_{\text{opp}},\, \tau < t} \sum_{k \in \{0, 1, 2\}} \mathbb{I}(y_\tau = k) \log P(y_\tau = k \mid \delta_{1,\tau}, \delta_{2,\tau}; \alpha, \beta)$$

*(Online updates recompute $\hat{\theta}_t$ from observed interaction histories; they do not perform synchronous counterfactual updates across unvisited states.)*

### Known Limitations
1. **Parametric specification:** Assumes linear utility in spread offsets and symmetric $\beta$ across both dealers and order sides; if the true simulator uses non-linear fill curves or side-asymmetric sensitivities, MLE estimates represent a best parametric projection.
2. **Cold-start variance:** Early in an episode before sufficient exploratory quote variation accumulates, $\hat{\theta}_t$ may have high variance or weak identifiability, requiring a regularized prior or fallback rule (to be specified in P1-C3).
3. **Separate arrival estimation:** Because the conditional MNL model conditions on `opportunity_occurred == True`, estimating unconditional transition probabilities for dynamic planning requires separately tracking the empirical arrival rate $\hat{p}_{\text{arr}}$.
4. **No novelty claim:** Standard MNL discrete-choice MLE combined with dynamic programming is an established structural benchmark used here solely for a controlled comparison against tabular Q-learning.

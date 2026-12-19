# P1-C1: Fill-Model Parameterization, Identifiability, and Data Contract Draft

## 1. Plain-English Customer Choice Model with Inventory Constraints
At each discrete time step $t$, at most one unit customer order (buy or sell) arrives. The environment enforces strict inventory bounds $-2 \le q_{i,t} \le 2$ for each dealer $i \in \{1, 2\}$. Consequently, a dealer at an inventory boundary is prohibited from quoting on the side that would breach its limit:
- **Customer BUY order (`order_side == "buy"`):** Customer seeks to buy 1 unit from a dealer's **ask** ($\delta_{i,t}^{\text{ask}}$). Dealer $i$ is available on the ask side if and only if $q_{i,t} > -2$ (indicated by ask action mask $m_{i,t}^{\text{ask}} = 1$; if $q_{i,t} = -2$, $m_{i,t}^{\text{ask}} = 0$ and Dealer $i$ cannot sell).
- **Customer SELL order (`order_side == "sell"`):** Customer seeks to sell 1 unit to a dealer's **bid** ($\delta_{i,t}^{\text{bid}}$). Dealer $i$ is available on the bid side if and only if $q_{i,t} < +2$ (indicated by bid action mask $m_{i,t}^{\text{bid}} = 1$; if $q_{i,t} = +2$, $m_{i,t}^{\text{bid}} = 0$ and Dealer $i$ cannot buy).

Let $m_{i,t} \in \{0, 1\}$ denote whether Dealer $i$ is **available** (unmasked) on the active customer order side at step $t$, and let $\mathcal{C}_t = \{i \in \{1, 2\} : m_{i,t} = 1\}$ be the active dealer choice set. The customer chooses among the available dealers in $\mathcal{C}_t$ and the **outside option (`no_trade`)**, which always remains available.

We model this discrete decision via an **inventory-constrained multinomial logit (MNL)** choice model. Conditional on a customer arrival opportunity, an available dealer $i \in \mathcal{C}_t$ with active-side quote offset $\delta_{i,t}$ yields latent utility $U_{i,t} = \alpha - \beta \delta_{i,t} + \varepsilon_{i,t}$, while the outside option yields $U_{0,t} = \varepsilon_{0,t}$ (outside deterministic utility normalized to zero):

$$P(y_t = i \mid \delta_{1,t}, \delta_{2,t}, m_{1,t}, m_{2,t}) = \frac{m_{i,t} \exp(\alpha - \beta \delta_{i,t})}{1 + \sum_{j \in \{1, 2\}} m_{j,t} \exp(\alpha - \beta \delta_{j,t})}, \quad i \in \{1, 2\}$$

$$P(y_t = 0 \mid \delta_{1,t}, \delta_{2,t}, m_{1,t}, m_{2,t}) = \frac{1}{1 + \sum_{j \in \{1, 2\}} m_{j,t} \exp(\alpha - \beta \delta_{j,t})}$$

- **Boundary behavior:** When Dealer $i$ hits an inventory limit on the active side ($m_{i,t} = 0$), it is excluded from the customer choice set $\mathcal{C}_t$, receives **zero execution probability** ($P(y_t = i) = 0$), and drops out of the denominator. For example, if Dealer 2 is masked ($m_{2,t} = 0$) while Dealer 1 is available ($m_{1,t} = 1$), the choice reduces to a binary logit between Dealer 1 and `no_trade`: $P(y_t = 1) = \frac{\exp(\alpha - \beta \delta_{1,t})}{1 + \exp(\alpha - \beta \delta_{1,t})}$. If both dealers are masked ($m_{1,t} = m_{2,t} = 0$), $P(y_t = 0) = 1$ deterministically.
- **$\alpha$ (baseline attractiveness):** Measures customer willingness to trade at zero offset relative to walking away.
- **$\beta > 0$ (price sensitivity):** Measures how sharply execution probability drops as an available dealer widens its spread $\delta_{i,t}$.

### No Arrival vs. Rejected Trading Opportunity
It is critical to separate two events that both result in zero inventory change:
- **No arrival (`opportunity_occurred = false`):** No customer entered the market during step $t$. No choice occurred, so this observation carries zero information about $(\alpha, \beta)$ and is excluded from the conditional fill likelihood.
- **Rejected trading opportunity (`no_trade`):** A customer arrived, observed the unmasked quotes in $\mathcal{C}_t$, and chose the outside option. This is an informative observation ($y_t = 0$) included in estimation whenever $|\mathcal{C}_t| \ge 1$.

*(Note: $P(y_t = i \mid \cdot)$ is a discrete-step conditional fill probability given an opportunity, not a continuous-time Poisson arrival intensity.)*

---

## 2. Parameter Identifiability and Required Exploration
- **Identifiable parameters:** With informative choices against the outside option, the log odds against the outside option at offset $d$ are $\alpha-\beta d$. Separating intercept and slope requires distinct active offsets. Finite samples can still lack variation in outcomes.
- **Confounded regimes:**
  1. *Zero / near-zero quote variation:* If available dealers play nearly constant quotes (e.g., $\delta_{1,t} \approx \delta_{2,t} \approx \bar{\delta}$), with exactly one offset the data identify only the composite scalar $\alpha - \beta \bar{\delta}$; $\alpha$ and $\beta$ cannot be separated. Nearly equal offsets make separation imprecise.
  2. *Unobserved rival quotes or missing action masks:* Estimating fills without knowing $\delta_{2,t}$ or without knowing when $m_{2,t} = 0$ mis-specifies the denominator and causes omitted-variable / choice-set bias whenever inventory boundaries are reached.
  3. *Conflating missing opportunities with `no_trade`:* Treating no-arrival periods as `no_trade` adds spurious rejections and can distort both coefficients.
- **Exploration requirement:** Use the shared exploration schedule to cover the feasible active offsets. Record their distribution and flag insufficient variation before interpreting a fit.

---

## 3. Shared environment and feedback fields

The [A2 contract](agent_api.md) defines the JSON representation. Unit tests cover the shared examples and the B2 stub. The real simulator is still pending.

1. **Quote observability:** Submit both actions before revealing any current quotes. Both realized quotes become visible after execution.
2. **Arrival and rejection:** With no arrival, `opportunity_occurred` is false and both `order_side` and `outcome` are null. When a customer arrives and rejects all quotes, `outcome` is `no_trade`.
3. **Inventory limits:** Each dealer supplies two public side flags. All nine IDs stay legal before the horizon. A disabled side has a null executable price.
4. **Strict no-leakage estimation:** The estimator uses **only** post-action observable records—never hidden simulator parameters $(\alpha_{\text{true}}, \beta_{\text{true}}, p_{\text{arr, true}})$ or unrevealed pre-step rival quotes.

| Field Name | Description |
| :--- | :--- |
| `step_t` | Zero-based period before execution. Remaining decisions are in `shared_state.time_remaining`. |
| `opportunity_occurred` | Boolean, true when a customer arrives and false otherwise. |
| `order_side` | Customer direction `buy` or `sell`, or null on no arrival. |
| `shared_state` | Pre-trade `inventories`, `time_remaining` and `reference_price`. |
| `action_masks` | Boolean masks $(m_{1,t}^{\text{bid}}, m_{1,t}^{\text{ask}}, m_{2,t}^{\text{bid}}, m_{2,t}^{\text{ask}})$ enforcing $-2 \le q_{i,t} \le 2$. |
| `realized_quotes` | Both dealers' chosen bid and ask offsets $(\delta_{1,t}, \delta_{2,t})$, revealed **after** simultaneous actions. |
| `joint_action` | Both submitted IDs, revealed only after both dealers have acted. |
| `outcome` | Mathematical dealer 1 maps to `dealer_0`, dealer 2 to `dealer_1`, and outside option 0 to `no_trade`. No arrival has a null outcome. |

### A/B Interface Coordination
- A2 records the pre-trade side flags in `action_masks`. Apply them before the MNL normalization. Do not infer availability from the submitted ID or from the next state.
- Agent input is the shared `StepResult` after execution. `audit_only` and the simulator configuration remain outside the agent. The B2 stub compatibility test covers both seats.
- The opponent estimator counts the rival’s submitted ID at every completed training step. The conditional fill fit uses the narrower sample defined below.

---

## 4. Proposed Estimable Fill Model, Masking in MLE, and Limitations
Let $\mathcal{T}_{\text{est}} = \{t \le T : \text{opportunity\_occurred}_t = \text{True} \text{ and } (m_{1,t} + m_{2,t}) \ge 1\}$ denote the set of customer arrival opportunities where at least one dealer is unmasked on the active side. Using **only** revealed post-action data, we estimate $\theta = (\alpha, \beta)$ via **Maximum Likelihood Estimation (MLE)**:

$$\ell(\alpha, \beta) = \sum_{t \in \mathcal{T}_{\text{est}}} \log P(y_t \mid \delta_t, m_t; \alpha, \beta)$$

where $\delta_t = (\delta_{1,t}, \delta_{2,t})$, $m_t = (m_{1,t}, m_{2,t})$, and $y_t \in \mathcal{C}_t \cup \{0\}$ is the realized outcome under the valid choice set. Evaluating $\log P(y_t \mid \delta_t, m_t; \alpha, \beta)$ solely on the observed outcome $y_t$ avoids undefined $0 \cdot \log(0)$ terms from masked dealers ($m_{i,t} = 0$).

### How Action Masks Affect the MLE Likelihood
1. **Dynamic denominator adjustment:** At each step $t \in \mathcal{T}_{\text{est}}$, the log-sum-exp normalizer $\log\left(1 + m_{1,t} e^{\alpha - \beta \delta_{1,t}} + m_{2,t} e^{\alpha - \beta \delta_{2,t}}\right)$ includes **only** the unmasked dealer(s), preventing masked boundary states from artificially depressing estimated fill probabilities.
2. **Same and opposite limits:** A customer buy cannot execute at inventories (−2, −2), where both asks are disabled. A customer sell cannot execute at (+2, +2), where both bids are disabled. In these cases the outside option has probability one. Count the arrival but skip it in the conditional fit. At (−2, +2) or (+2, −2), exactly one dealer is available for each direction. Keep that observation, including any rejection.
3. **One active dealer:** A single available quote gives a binary choice against the outside option. Separating intercept and slope still requires variation in active offsets across observations.

The expression above is the data likelihood. The [reference estimator](model_planner.md) adds a quadratic penalty and uses counts of observed outcomes. No unchosen actions receive counterfactual observations.

### Known Limitations
1. **Parametric specification:** Assumes linear utility in spread offsets and symmetric $\beta$ across both dealers and order sides; if the true simulator uses non-linear fill curves or side-asymmetric sensitivities, MLE estimates represent a best parametric projection.
2. **Cold start:** Early in training, limited variation can make estimation unreliable. Retain history across episodes and use the documented prior or last accepted fit until the next usable fit.
3. **Separate arrival estimation:** Because the conditional MNL model conditions on `opportunity_occurred == True`, estimating unconditional transition probabilities for dynamic planning requires separately tracking the empirical arrival rate $\hat{p}_{\text{arr}}$.
4. **No novelty claim:** Standard MNL discrete-choice MLE combined with dynamic programming is an established structural benchmark used here solely for a controlled comparison against tabular Q-learning.

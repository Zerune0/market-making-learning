# P1-C2: Opponent-State Model and Dynamic-Planning Design

**Purpose.** Specify how the fill model (P1-C1) and a state-conditioned opponent policy produce a *dynamic* inventory transition model and a quotation decision that values future inventory consequences, rather than maximizing immediate expected spread.

**Companion code.** `docs/design/planner_reference.py` is a self-testing reference implementation (a scalar loop version and the vectorized tensor version). Running it asserts that the two agree and reproduces every number quoted in Sections 3–5.

---

## 0. Scope, Conventions, and Assumptions to Reconcile

| Symbol | Meaning |
|---|---|
| $s=(q_1,q_2,h)$ | Public planning state. $q_i\in\{-2,\dots,2\}$; $h\in\{1,\dots,H\}$ is **time-to-go including the current step** ($h=1$ is the last decision). |
| $a_i$ | Canonical action id $\in\{0..8\}$, $a_i = 3\,b_i + k_i$ with $b_i,k_i\in\{0,1,2\}$ the bid / ask offset indices; offset $\delta=\text{idx}+1\in\{1,2,3\}$. |
| $\hat\psi=(\hat p,\hat\rho,\hat\alpha,\hat\beta)$ | Arrival probability, customer-buy share, MNL intercept and price slope. |
| $f,\lambda,c,\gamma$ | Fill fee, inventory penalty, liquidation cost, discount factor. All come from `environment.md` / P1-B1; the planner never re-derives them. |
| $V_h,Q_h$ | Finite-horizon value / action-value with $V_0\equiv 0$. |

Terminology: a customer **BUY** is executed by a dealer **selling at its ask**; a customer **SELL** is executed by a dealer **buying at its bid**.

**Assumptions (each is a contract with other design docs).**

- **A1 State/time.** The Q-learner and the planner share the state $(q_1,q_2,h)$ and the step timing "reward $r_h$ for the action taken at time-to-go $h$; next state has $h-1$; `done` iff $h-1=0$". `obs` must expose both inventories and `time_remaining`.
- **A2 Action encoding.** $a=3b+k$, with the disabled side's index set to $0$: at $q=+2$ the legal ids are $\{0,1,2\}$ (decode to `(None, d_k)`); at $q=-2$ they are $\{0,3,6\}$ (decode to `(d_b, None)`); otherwise all 9. **This id layout must be reconciled with `environment.md`.** The planner depends on it only through `decode(q, id)` and the supplied `legal_mask`.
- **A3 Rewards.** $r_h=(X_1'+q_1'S_{\text{next}})-(X_1+q_1S)-\lambda (q_1')^2+\mathbb I(h{=}1)\,L(q_1')$ with $L(q)=-c|q|$, fee $f$ per fill, quotes as offsets from $S$.
- **A4 Reference price.** $\Delta S\in\{-1,0,+1\}$ with probabilities $\{.25,.5,.25\}$ ($\mathbb E[\Delta S]=0$), independent of actions and arrivals.
- **A5 Customer.** Arrival probability $p$; customer buys with probability $\rho$ (default $0.5$ per the environment); choice is MNL over {dealer 1, dealer 2, outside option} on the relevant side. Quotes are chosen *before* the customer's draw (simultaneous quoting).
- **A6 Observability.** What `observe` receives about the rival's quote is specified in §2.3 (two modes). **This must be confirmed against the transition record emitted by the environment.**
- **A7 Symmetry.** For ego dealer $2$, the planner swaps $(q_1,q_2)\to(q_2,q_1)$ internally so the ego is always "dealer 1"; the environment treats the dealers symmetrically.

---

## 1. Fill-Model Parameterization, Online Estimation, Regularization, and Fallback

The planner learns customer behavior strictly from post-action observable history and never reads true simulator parameters.

### 1.1 Inputs, outcomes, parameters

- **Observable step data at step $t$:** $z_t\in\{0,1\}$ (`opportunity_occurred`); side $s_t\in\{\text{buy},\text{sell}\}$ if $z_t=1$; pre-step inventories $(q_{1,t},q_{2,t})$; availability masks on the customer's side, $m_{i,t}=\mathbb I(q_{i,t}>-2)$ for a customer buy (ask side) and $m_{i,t}=\mathbb I(q_{i,t}<+2)$ for a customer sell (bid side); realized active-side offsets $\delta_{i,t}\in\{1,2,3\}$ of both dealers, revealed after quoting.
- **Outcome** (when $z_t=1$): $y_t\in\{0,1,2\}$ — $1$ = ego/dealer 1 filled, $2$ = rival filled, $0$ = `no_trade` (outside option).
- **Parameters:** $\hat\psi=(\hat p,\hat\rho,\hat\theta)$ with $\hat\theta=(\hat\alpha,\hat\beta)$ in $u_{i}=\alpha-\beta\,\delta_i$ against outside-option utility $0$.

### 1.2 Likelihood (fully specified)

For an arrival observation $\tau$ with weights $w_{i,\tau}=m_{i,\tau}\,e^{\alpha-\beta\delta_{i,\tau}}$:

$$P(y_\tau=i\mid\delta_\tau,m_\tau;\alpha,\beta)=\frac{w_{i,\tau}}{1+w_{1,\tau}+w_{2,\tau}}\;(i=1,2),\qquad P(y_\tau=0\mid\cdot)=\frac{1}{1+w_{1,\tau}+w_{2,\tau}}.$$

The estimation set is $\mathcal T_{\text{est}}=\{\tau: z_\tau=1,\ m_{1,\tau}+m_{2,\tau}\ge1\}$ (an arrival nobody can serve carries no information about $\theta$). The regularized (MAP) objective is

$$\ell_{\text{reg}}(\alpha,\beta)=\sum_{\tau\in\mathcal T_{\text{est}}}\log P(y_\tau\mid\delta_\tau,m_\tau;\alpha,\beta)-\frac{\lambda_{\text{reg}}}{2}\Big[(\alpha-\alpha_0)^2+(\beta-\beta_0)^2\Big],$$

with $(\alpha_0,\beta_0)=(0,0.5)$ and $\lambda_{\text{reg}}=10^{-2}$.

**Analytic gradient.** With $P_i=P(y=i)$ at the current $\theta$, per observation $\partial_\alpha\log P(y)=\mathbb I(y\neq0)-(P_1+P_2)$ and $\partial_\beta\log P(y)=-\mathbb I(y\neq0)\,\delta_y+P_1\delta_1+P_2\delta_2$; the prior adds $-\lambda_{\text{reg}}(\alpha-\alpha_0)$ and $-\lambda_{\text{reg}}(\beta-\beta_0)$.

**Properties that justify the solver.**

- The MNL log-likelihood is concave in $(\alpha,\beta)$; the Gaussian prior makes $\ell_{\text{reg}}$ strictly concave, so the maximizer is unique and L-BFGS-B / Newton cannot get trapped.
- Quotes are strategic, but they are fixed *before* the customer's idiosyncratic draw, so the likelihood conditional on $(\delta,m)$ is valid (no selection bias from the dealers' own quote choices).
- **Sufficient statistics.** The likelihood depends only on counts $S[\text{pattern},\delta_1,\delta_2,y]$, where pattern $\in$ {both dealers active, only dealer 1, only dealer 2}. The agent stores these counts (a few dozen cells), so each refit costs $O(1)$ in history length. The customer model is stationary, so default decay is $1$ (full history); a rolling window is optional.

### 1.3 Update cadence and arrival rate

- Refit $\hat\theta$ every $K_{\text{fit}}$ steps (default $25$) and at every episode boundary.
- $\hat p=\dfrac{n_{\text{arr}}+1}{n_{\text{steps}}+2}$ (Beta(1,1) smoothing; every step counts toward $n_{\text{steps}}$, including arrivals nobody can serve).
- $\hat\rho=0.5$ by default (environment-specified). Optional: $\hat\rho=\dfrac{n_{\text{buy}}+1}{n_{\text{arr}}+2}$.

### 1.4 Sparse-data and solver-failure fallback (deterministic ladder)

A new fit is **accepted** only if all of the following hold: $|\mathcal T_{\text{est}}|\ge N_{\min}$ (default $20$); realized active offsets are not all equal (otherwise $\alpha$ and $\beta$ are not separately identified); the solver reports success; and $\hat\beta\in[\beta_{\min},\beta_{\max}]=[0.05,10]$, $|\hat\alpha|\le 5$ (demand must be decreasing in the offset, and bounds keep planning numerically sane).

1. Fit accepted → use it; `fallback_active = False`.
2. Fit rejected and a previously accepted fit exists → **keep the last accepted $\hat\theta$**; `fallback_active = True`.
3. Fit rejected and none exists (cold start) → **prior** $(\hat\alpha,\hat\beta)=(0,0.5)$, $\hat p=0.5$ until the first accepted fit; `fallback_active = True`.

Consequence: the planner emits finite, valid probabilities from step $t=0$ onward. Every outcome not structurally disabled by an inventory mask has strictly positive probability (see §3.2), and no simulator ground truth is ever used.

---

## 2. State-Conditioned Opponent Policy Estimator $\hat\pi_{\text{opp}}(a_{-i}\mid q_1,q_2,h)$

When the ego quotes at time-to-go $h$, **the rival's current action $a_{-i,t}$ is unknown** (simultaneous move). The planner therefore never conditions on a realized rival action; it averages over a *predictive* distribution conditioned only on the public state $(q_1,q_2,h)$.

### 2.1 Estimator with hierarchical smoothing

Let $\mathcal A=\mathcal A_{\text{legal}}(q_{-i})$, $N(\cdot)$ be recency-weighted counts (§2.4), and $\tau=\kappa\,|\mathcal A|$ with $\kappa=0.5$. Smooth through a back-off chain, each level using the next-coarser level as its prior:

$$\hat\pi^{(0)}(a)=\tfrac1{|\mathcal A|},\qquad
\hat\pi^{(1)}(a\mid q_2)=\frac{N(q_2,a)+\tau\,\hat\pi^{(0)}(a)}{n(q_2)+\tau},$$
$$\hat\pi^{(2)}(a\mid q_1,q_2)=\frac{N(q_1,q_2,a)+\tau\,\hat\pi^{(1)}(a)}{n(q_1,q_2)+\tau},\qquad
\hat\pi_{\text{opp}}(a\mid q_1,q_2,h)=\frac{N(q_1,q_2,h,a)+\tau\,\hat\pi^{(2)}(a)}{n(q_1,q_2,h)+\tau},$$

where $n(\cdot)=\sum_{a\in\mathcal A}N(\cdot,a)$ and the coarser counts pool over $h$ and over $q_1$. $\hat\pi_{\text{opp}}(a)=0$ for every illegal $a\notin\mathcal A$.

- **Full support.** $\hat\pi^{(0)}>0$ on $\mathcal A$ and $\tau>0$ imply $\hat\pi_{\text{opp}}>0$ on every legal rival action in every state, including never-visited states.
- **Cold start.** With all counts zero, $\hat\pi_{\text{opp}}$ is uniform over $\mathcal A$.
- **Reduces to plain Laplace/Dirichlet.** With back-off disabled, $\hat\pi_{\text{opp}}=\dfrac{N+\kappa}{n+\kappa|\mathcal A|}$.
- **Why back-off.** The full table has $25\cdot H\cdot 9$ cells; rare joint states (e.g. $(2,2)$) and late time layers would otherwise be dominated by the prior. Pooling over $h$ then over $q_1$ shares strength while the finest level takes over once data accumulates.

### 2.2 Legal rival action sets

From `environment.md` (see A2): interior $q_{-i}\in\{-1,0,1\}$ → 9 actions; $q_{-i}=+2$ → bid disabled, 3 ask-only actions; $q_{-i}=-2$ → ask disabled, 3 bid-only actions.

### 2.3 What is counted (observability, assumption A6)

Counts are indexed by the **pre-step** state in which the rival chose.

- **Mode F (full revelation):** the transition record carries the rival's chosen id every step. Update $N(q_1,q_2,h,a_{-i})\mathrel{+}=1$ directly.
- **Mode P (partial revelation):** only the rival's *active-side* offset on arrival steps is revealed. Keep separate bid and ask counts $N^{\text{bid}}(\cdot,b)$, $N^{\text{ask}}(\cdot,k)$, updated only when the customer's side reveals that side (a customer sell reveals the bid, a customer buy the ask). Which side is revealed depends on the customer's coin flip, which is independent of the rival's quotes, so each marginal is unbiased. Predict with the product form $\hat\pi(a=(b,k))\propto\hat\pi^{\text{bid}}(b)\,\hat\pi^{\text{ask}}(k)$, restricted to legal ids (a boundary rival has only one factor). The product form assumes the rival's bid and ask offsets are independent, which is an additional approximation.

### 2.4 Non-stationarity and the non-exactness caveat

Smoothed empirical frequencies treat the rival as a **stationary Markov policy** over $(q_1,q_2,h)$. Against an adaptive rival (e.g. a Q-agent whose policy drifts across episodes, or another planner), the result is a **local stationary best-response approximation, not an exact equilibrium forecast**, and the doc makes no exactness claim. To track drift, apply exponential forgetting at each episode boundary, $N\leftarrow\zeta N$ with $\zeta\in(0,1]$ (default $0.99$; the tables have only $\approx 25\cdot 9\cdot H$ entries, so this is cheap), or use a sliding window.

---

## 3. Joint-Inventory Transition Model and Expected One-Step Reward

Fix ego $i=1$ (A7) at $s=(q_1,q_2,h)$ with a legal ego action $a_1$ and a legal rival action $a_2$. Their offsets give $\delta_i^{\text{ask}},\delta_i^{\text{bid}}$; masks give $m_i^{\text{ask}}=\mathbb I(q_i>-2)$, $m_i^{\text{bid}}=\mathbb I(q_i<+2)$. Define

$$W^{a}_i=m_i^{\text{ask}}e^{\hat\alpha-\hat\beta\delta_i^{\text{ask}}},\qquad W^{b}_i=m_i^{\text{bid}}e^{\hat\alpha-\hat\beta\delta_i^{\text{bid}}}.$$

### 3.1 Five mutually exclusive outcomes given $(a_1,a_2)$

| # | Event | Probability | Next joint inventory $(q_1',q_2')$ | $\bar r_h(q_1,a_1,q_1')$ |
|---|---|---|---|---|
| 1 | Customer BUY, **ego sells** at $S+\delta_1^{\text{ask}}$ | $P_{\text{sell},1}=\hat p\hat\rho\,\dfrac{W^a_1}{1+W^a_1+W^a_2}$ | $(q_1-1,\;q_2)$ | $\delta_1^{\text{ask}}-f-\lambda(q_1-1)^2+\mathbb I(h{=}1)L(q_1-1)$ |
| 2 | Customer BUY, **rival sells** at $S+\delta_2^{\text{ask}}$ | $P_{\text{sell},2}=\hat p\hat\rho\,\dfrac{W^a_2}{1+W^a_1+W^a_2}$ | $(q_1,\;q_2-1)$ | $-\lambda q_1^2+\mathbb I(h{=}1)L(q_1)$ |
| 3 | Customer SELL, **ego buys** at $S-\delta_1^{\text{bid}}$ | $P_{\text{buy},1}=\hat p(1-\hat\rho)\,\dfrac{W^b_1}{1+W^b_1+W^b_2}$ | $(q_1+1,\;q_2)$ | $\delta_1^{\text{bid}}-f-\lambda(q_1+1)^2+\mathbb I(h{=}1)L(q_1+1)$ |
| 4 | Customer SELL, **rival buys** at $S-\delta_2^{\text{bid}}$ | $P_{\text{buy},2}=\hat p(1-\hat\rho)\,\dfrac{W^b_2}{1+W^b_1+W^b_2}$ | $(q_1,\;q_2+1)$ | $-\lambda q_1^2+\mathbb I(h{=}1)L(q_1)$ |
| 5 | No trade (`no_arrival`, or arrival chose the outside option) | $P_{\text{none}}=1-\sum_{k=1}^{4}P_k$ | $(q_1,\;q_2)$ | $-\lambda q_1^2+\mathbb I(h{=}1)L(q_1)$ |

**Customer side and winner change both inventories.** A customer BUY lowers the *winner's* inventory by one; a customer SELL raises it by one. The loser's inventory is unchanged. Consequently, when the ego does not trade, the rival's execution still moves $q_2\to q_2\pm1$, which changes the rival's masks and quoting incentives at $h-1$ (this is visible numerically in §4: $V_1(0,\pm2)=0.0921>V_1(0,0)=0.0841$).

### 3.2 Properties (what A/B can verify)

- **Normalization.** Let $\Pi^a=\frac{W^a_1+W^a_2}{1+W^a_1+W^a_2}\in[0,1)$ and $\Pi^b$ likewise. Then $\sum_{k=1}^4P_k=\hat p[\hat\rho\Pi^a+(1-\hat\rho)\Pi^b]<\hat p<1$, so
  $$P_{\text{none}}=(1-\hat p)+\hat p\big[\hat\rho(1-\Pi^a)+(1-\hat\rho)(1-\Pi^b)\big]\ \ge\ 1-\hat p>0.$$
  So all five probabilities are non-negative and sum to one. Test: build the five from this decomposition independently and assert equality with $1-\sum$.
- **Masks.** A disabled side has $W=0$: that dealer's fill probability is exactly $0$ and the next state stays inside the $5\times5$ grid. All other outcomes are strictly positive.
- **Reward invariance.** Given $a_1$, the reward depends on the outcome only through $q_1'\in\{q_1-1,q_1,q_1+1\}$, so rival fills and no-trade share the same $\bar r$; $\bar r_h(q_1,a_1,q_1')$ is well defined.

### 3.3 Marginalizing the unknown rival action

$$P(q_1',q_2'\mid q_1,q_2,h,a_1)=\sum_{a_2\in\mathcal A_{\text{legal}}(q_2)}\hat\pi_{\text{opp}}(a_2\mid q_1,q_2,h)\;P(q_1',q_2'\mid q_1,q_2,a_1,a_2).$$

Since $\hat\pi_{\text{opp}}$ is a probability vector on legal $a_2$ and each conditional row sums to one, the marginal row sums to one.

### 3.4 Numerical trace (illustrative parameters)

All worked numbers use $\hat\alpha=1.0,\ \hat\beta=1.5,\ \hat p=0.8,\ \hat\rho=0.5,\ f=0.05,\ \lambda=0.5,\ c=0.4,\ \gamma=0.95$, chosen so the myopic and dynamic choices differ. The weights are $e^{\alpha-\beta\delta}=0.606531,\ 0.135335,\ 0.030197$ for $\delta=1,2,3$.

**(a) One $(a_1,a_2)$ pair, interior state.** $(q_1,q_2)=(0,0)$; ego quotes $\delta^{\text{bid}}=\delta^{\text{ask}}=1$; rival quotes $2/2$. Ask side: $W^a_1=0.606531$, $W^a_2=0.135335$, denominator $1.741866$.

| Outcome | Probability | Next $(q_1',q_2')$ |
|---|---|---|
| ego sells | $0.4\times0.348207=0.139283$ | $(-1,0)$ |
| rival sells | $0.4\times0.077696=0.031078$ | $(0,-1)$ |
| ego buys | $0.139283$ (symmetric bid side) | $(1,0)$ |
| rival buys | $0.031078$ | $(0,1)$ |
| none | $1-0.340722=0.659278$ | $(0,0)$ |
| **Sum** | **1.000000** | |

**(b) Boundary case.** $q_1=+2$ (bid disabled), ego quotes ask $\delta=1$ only; rival interior at $2/2$: ego sells $0.139283$, rival sells $0.031078$, **ego buys $0$**, rival buys $0.4\times0.119203=0.047681$, none $0.781958$; sum $=1.000000$.

**(c) Marginalization over the rival** (uniform $\hat\pi_{\text{opp}}$ at cold start, $q_2=0$ so 9 rival actions; the ask side depends only on the rival's ask offset, uniform on $\{1,2,3\}$):

| Rival ask offset | $P_{\text{sell},1}$ | $P_{\text{sell},2}$ |
|---|---|---|
| 1 | 0.109627 | 0.109627 |
| 2 | 0.139283 | 0.031078 |
| 3 | 0.148230 | 0.007380 |
| **average** | **0.132380** | **0.049362** |

Marginal next-state distribution for the tight ego quote: $(-1,0)$: $0.132380$; $(1,0)$: $0.132380$; $(0,-1)$: $0.049362$; $(0,1)$: $0.049362$; $(0,0)$: $0.636516$; **sum $=1.000000$**.

### 3.5 Reference-price assumptions and terminal liquidation

Taking $\mathbb E_{\Delta S}$ in the step reward (A3, A4), the $S$-terms cancel: a sale gives $X_1'-X_1=S+\delta-f$ and $q_1'S_{\text{next}}-q_1S=-S+(q_1-1)\Delta S$, whose expectation is $\delta-f$; a no-trade step contributes $q_1\Delta S$, with mean $0$. Hence the expected rewards in the table above are **exact**, and expected rewards and the optimal policy are invariant to the level of $S$. (The planner is risk-neutral; Q-learning's TD targets are noisy samples of the same expectation.)

At $h=1$ the linear liquidation $L(q_1')=-c|q_1'|$ is included **once** inside $r_1$, and $V_0\equiv0$, so no separate terminal charge is applied afterward.

---

## 4. Finite-Horizon Backward Induction and Worked Examples

Using the same $\gamma$, legal masks, step reward, and boundary $V_0\equiv 0$ as Team B's Q-learning specification:

$$V_0(q_1,q_2)=0\quad\forall (q_1,q_2),$$
$$Q_h(q_1,q_2,a_1)=\sum_{(q_1',q_2')}P(q_1',q_2'\mid q_1,q_2,h,a_1)\Big[\bar r_h(q_1,a_1,q_1')+\gamma V_{h-1}(q_1',q_2')\Big],\quad a_1\in\mathcal A_{\text{legal}}(q_1),$$
$$V_h(q_1,q_2)=\max_{a_1\in\mathcal A_{\text{legal}}(q_1)}Q_h(q_1,q_2,a_1),\qquad \pi^*_h(q_1,q_2)\in\arg\max_{a_1}Q_h(q_1,q_2,a_1).$$

**Timing / discount alignment with Q-learning.**

| | Q-learner (Team B) | Planner |
|---|---|---|
| Step $h>1$ | target $y=r+\gamma\max_{a'\in\text{legal}(s')}Q(s',a')$, $s'$ has $h-1$ | $\sum P\,[\bar r_h+\gamma V_{h-1}]$, $V_{h-1}=\max_{a'}Q_{h-1}$ |
| Step $h=1$ (`done`) | $y=r$ (liquidation inside $r$) | $V_0\equiv0$, so $Q_1=\sum P\,\bar r_1$ (liquidation inside $\bar r_1$) |
| Discount | $\gamma$ once per step | $\gamma$ once per step |

For a stationary rival, Q-learning's TD target is an unbiased sample of the planner's Bellman backup, so the two share a fixed point; the planner simply computes the expectation exactly under its estimated model.

### Worked Example A: one-step terminal layer ($h=1$)

State $(q_1,q_2)=(1,0)$, $h=1$. Ego quotes $\delta^{\text{bid}}=2,\ \delta^{\text{ask}}=1$ (id 3), rival marginalized as in §3.4(c). Rewards use $L(q')=-0.4|q'|$:

| Next $(q_1',q_2')$ | Event | Prob. | $\bar r_1$ | Prob. × $\bar r_1$ |
|---|---|---|---|---|
| $(0,0)$ | ego sells | 0.1324 | $1-0.05-0.5(0)^2-0.4(0)=0.95$ | $+0.1258$ |
| $(1,-1)$ | rival sells | 0.0494 | $-0.5(1)^2-0.4(1)=-0.90$ | $-0.0445$ |
| $(1,0)$ | none | 0.7141 | $-0.90$ | $-0.6427$ |
| $(1,1)$ | rival buys | 0.0641 | $-0.90$ | $-0.0577$ |
| $(2,0)$ | ego buys | 0.0400 | $2-0.05-0.5(2)^2-0.4(2)=-0.85$ | $-0.0340$ |

Probabilities sum to $1$. Since $V_0\equiv0$: $\;Q_1(1,0,a_1)=-0.6531$. No separate terminal charge is subtracted, matching Team B's target $y=r$ when `done`. Note that rival-fill and no-trade share the reward but land in *different* joint states, which only matters once $h\ge2$.

Over all 9 actions at $(1,0)$, $h=1$ ($Q_1$ by [bid offset × ask offset]):

| bid \ ask | 1 | 2 | 3 |
|---|---|---|---|
| 1 | −0.7809 | −0.9116 | −0.9884 |
| 2 | −0.6531 | −0.7839 | −0.8606 |
| **3** | **−0.6449** | −0.7757 | −0.8524 |

The optimum (widest bid to avoid buying while already long, tightest ask to sell) gives $V_1(1,0)=-0.6449$.

The full terminal layer $V_1(q_1,q_2)$ (rows $q_1=-2..2$, columns $q_2=-2..2$) is the continuation input for Example B:

| $q_1\backslash q_2$ | −2 | −1 | 0 | 1 | 2 |
|---|---|---|---|---|---|
| −2 | −2.4227 | −2.4227 | −2.4227 | −2.4227 | −2.3696 |
| −1 | −0.6428 | −0.6449 | −0.6449 | −0.6449 | −0.6104 |
| 0 | 0.0921 | 0.0841 | 0.0841 | 0.0841 | 0.0921 |
| 1 | −0.6104 | −0.6449 | −0.6449 | −0.6449 | −0.6428 |
| 2 | −2.3696 | −2.4227 | −2.4227 | −2.4227 | −2.4227 |

Carrying $|q_1'|=1$ into the last step costs about $0.73$ in value relative to being flat ($0.0841-(-0.6449)$), because of the holding penalty $\lambda$ and liquidation cost $c$. The effect of $q_2$ appears at the boundary: when the rival is at $\pm2$ it can quote only one side, so $V_1(0,\pm2)=0.0921$.

### Worked Example B: two-step inventory trade-off ($h=2\to h=1$)

State $(q_1,q_2)=(0,0)$, $h=2$, $\gamma=0.95$, rival uniform. Marginal next-state distributions:

| Ego quote (bid/ask) | $(-1,0)$ | $(1,0)$ | $(0,-1)$ | $(0,1)$ | $(0,0)$ |
|---|---|---|---|---|---|
| **tight** 1/1 | 0.1324 | 0.1324 | 0.0494 | 0.0494 | 0.6365 |
| **balanced** 2/2 | 0.0400 | 0.0400 | 0.0641 | 0.0641 | 0.7917 |

(Arithmetic below uses unrounded probabilities; the 4-decimal displays can differ from a hand calculation in the last digit.) Immediate expected reward at $h=2$ (no liquidation; a fill at offset $\delta$ earns $\delta-0.05-0.5\cdot1^2$, i.e. $0.45$ for $\delta=1$, $1.45$ for $\delta=2$):

- tight: $\mathbb E[\bar r_2]=(0.1324+0.1324)(0.45)=\mathbf{0.1191}$
- balanced: $\mathbb E[\bar r_2]=(0.0400+0.0400)(1.45)=\mathbf{0.1161}$

Continuation $\sum P\,V_1$ using the table above ($V_1(\pm1,0)=-0.6449$; $V_1(0,0)=V_1(0,\pm1)=0.0841$):

- tight: $0.2648(-0.6449)+0.7352(0.0841)=-0.1089$
- balanced: $0.0800(-0.6449)+0.9200(0.0841)=+0.0257$

$$Q_2(0,0,\text{tight})=0.1191+0.95(-0.1089)=\mathbf{0.0157},\qquad Q_2(0,0,\text{balanced})=0.1161+0.95(0.0257)=\mathbf{0.1405}.$$

**Myopic and dynamic choices differ.** The tight quote has the higher *immediate* expected reward ($0.1191>0.1161$), so a myopic spread-maximizer picks it; the dynamic planner picks the balanced quote because tight quoting leaves the ego carrying $\pm1$ inventory into the final period with probability $0.265$ versus $0.080$. Decomposition: immediate gap $-0.0030$ against continuation gap $+0.95\times0.1346=+0.1279$.

Full grids at $(0,0)$, $h=2$ (rows: bid offset, columns: ask offset):

| Immediate $\mathbb E[\bar r_2]$ | 1 | 2 | 3 | | $Q_2$ (dynamic) | 1 | 2 | 3 |
|---|---|---|---|---|---|---|---|---|
| **1** | **0.1191** | 0.1176 | 0.0834 | | **1** | 0.0157 | 0.0781 | 0.0648 |
| **2** | 0.1176 | 0.1161 | 0.0819 | | **2** | 0.0781 | **0.1405** | 0.1273 |
| **3** | 0.0834 | 0.0819 | 0.0476 | | **3** | 0.0648 | 0.1273 | 0.1140 |

Myopic argmax = offsets $(1,1)$; dynamic argmax = offsets $(2,2)$.

---

## 5. Computational Size, Caching, Risks, and Planner Interface

### 5.1 Size

- Joint inventory grid $5\times5=25$; $25H$ states over $H$ layers ($75$ for $H=3$, $1{,}250$ for $H=50$).
- Legal actions: $9$ for $q\in\{-1,0,1\}$, $3$ for $q\in\{\pm2\}$, so $\sum_q|\mathcal A_{\text{legal}}(q)|=33$.
- Base tensor $P(\cdot\mid q_1,q_2,a_1,a_2)$: dense $5\times5\times9\times9\times5=10{,}125$ entries ($\approx81$ KB); only $33\times33\times5=5{,}445$ are legal-reachable.
- Per backward layer: marginalization over $a_2$ is $10{,}125$ multiply-adds (dense) and the Bellman backup $25\times9\times5=1{,}125$; total $\approx1.1\times10^4\,H$ operations.
- **Measured** (vectorized NumPy, base tensor cached, development sandbox): about $1$ ms for $H=3$ and about $3$ ms for $H=50$ per full plan.

### 5.2 Caching and recomputation

1. **Static tensors:** the reward tensor $R[\text{terminal},q_1,a_1,o]$ depends only on $(f,\lambda,c)$; build once.
2. **Fill tensor cache:** the base tensor depends only on $\hat\psi=(\hat p,\hat\rho,\hat\alpha,\hat\beta)$; rebuild (about $0.1$ ms) only when $\hat\psi$ changes.
3. **Plan cache:** re-run backward induction only when $\hat\psi$ or $\hat\pi_{\text{opp}}$ is refreshed (every $K_{\text{fit}}$ steps and at episode boundaries; version-stamped dirty flag). Decision lookup is $O(1)$: $\arg\max_{a}Q[h,q_1,q_2,a]$ over legal ids (ties → lowest id).
4. Opponent tensors are $[H,5,5,9]$; recomputing them from counts is negligible against fitting.

### 5.3 Approximation risks

1. **Non-stationary / adaptive rival.** Counts lag policy shifts; mitigated by forgetting $\zeta$, but a learning rival remains a moving target. If both sides plan, strategies can cycle; the planner is a best response to a *forecast*, not an equilibrium.
2. **Sparse joint states.** Boundary states such as $(2,2)$ and late layers are rarely visited; back-off (§2.1) reduces but does not eliminate dependence on the prior.
3. **Partial revelation (Mode P).** The product-form rival estimator ignores correlation between a rival's bid and ask offsets.
4. **Model misspecification.** If true customer choice deviates from linear-offset MNL (e.g. a different price sensitivity per side, heterogeneity), the planner optimizes a projected parametric model.
5. **Estimation uncertainty is ignored.** The plan uses point estimates $\hat\psi$ (no posterior averaging); with few observations the prior dominates by design.
6. **Horizon mismatch.** The plan assumes the episode ends exactly at $h=0$; if the environment truncates differently, the terminal behavior no longer matches.

### 5.4 Proposed shared planner interface (for Team B's runner)

```python
class ModelBasedPlannerAgent:
    def __init__(self, agent_id: int, config: dict) -> None:
        """config: H, gamma, f, lam, c (from environment), K_fit=25, N_min=20,
        lambda_reg=1e-2, prior=(0.0, 0.5), kappa=0.5, zeta=0.99, opp_mode='F'|'P',
        estimate_side_share=False."""

    def reset(self, seed: int | None = None) -> None:
        """Start of experiment: clear statistics, counts, plan; prior fallback active."""

    def select_action(self, obs: dict, legal_mask: np.ndarray) -> int:
        """obs needs: both inventories and time_remaining (h). Returns an id in {0..8}
        with legal_mask[id] == True. Rebuilds the plan first if the dirty flag is set."""

    def observe(self, transition: dict) -> None:
        """transition: pre-step obs, action, reward, next_obs, done, and info with
        opportunity_occurred, order_side, winner (0/1/2), active-side offsets of both
        dealers, and (Mode F) rival action id or (Mode P) revealed rival offset.
        Only post-action observables; no simulator parameters."""

    def get_diagnostics(self) -> dict:
        """p_arr_hat, rho_hat, alpha_hat, beta_hat, fallback_active, n_fit_obs,
        last_fit_step, opp_mass (min n(q1,q2,h)), plan_version, V (array [H+1,5,5])."""
```

---

## 6. Pseudocode

The reference file implements `outcome_probs`, `marginal_transitions`, `backward_loop` (scalar) and `build_base`, `build_rewards`, `plan` (vectorized).

```text
state: S[pattern, d1, d2, y] (MNL counts); n_steps, n_arr, n_buy
       N_opp[...]  (counts indexed by PRE-step state), last_good_theta, theta_hat, p_hat, rho_hat
       base_tensor, R, Q[h,q1,q2,a], V[h,q1,q2], dirty, t

observe(tr):
    n_steps += 1;  n_arr += tr.z;  n_buy += (tr.z and tr.side == buy)
    if tr.z and any_dealer_active_on(tr.side):           # T_est
        S[pattern(tr), tr.d1, tr.d2, tr.y] += 1
    update_opponent_counts(tr)                           # mode F: full id; mode P: revealed side only
    t += 1
    if t % K_fit == 0 or tr.done:
        if tr.done: N_opp *= zeta                        # forgetting at episode boundary
        refit(); dirty = True

refit():
    p_hat   = (n_arr + 1) / (n_steps + 2)
    rho_hat = 0.5  (or (n_buy + 1) / (n_arr + 2) if estimate_side_share)
    ok = n_obs(S) >= N_min and offsets_vary(S)
    if ok:
        theta, success = LBFGSB(-ell_reg, init = last_good_theta or prior, grad = analytic)
        ok = success and beta_min <= theta.beta <= beta_max and abs(theta.alpha) <= alpha_max
    if ok:                theta_hat = last_good_theta = theta;  fallback_active = False
    elif last_good_theta: theta_hat = last_good_theta;          fallback_active = True
    else:                 theta_hat = prior; p_hat = 0.5;       fallback_active = True

ell_reg(theta):                                          # via sufficient statistics
    total = -(lambda_reg / 2) * ||theta - prior||^2
    for each cell (pattern, d1, d2, y) with count c > 0:
        w_i = mask_i(pattern) * exp(alpha - beta * d_i);  den = 1 + w_1 + w_2
        total += c * log( (w_y if y > 0 else 1) / den )
    return total

opponent_tensor(ego):                                    # pi[h,q1,q2,a2], zero on illegal a2
    for h, q1, q2 in grid:
        A = legal_ids(q2);  tau = kappa * len(A)
        p1 = (N[q2,A]      + tau * uniform(A)) / (n[q2]      + tau)     # pool over q1,h
        p2 = (N[q1,q2,A]   + tau * p1        ) / (n[q1,q2]   + tau)     # pool over h
        pi = (N[q1,q2,h,A] + tau * p2        ) / (n[q1,q2,h] + tau)
        # mode P: build pi_bid and pi_ask this way, then pi[(b,k)] ∝ pi_bid[b] * pi_ask[k] on legal ids

build_base(theta_hat, p_hat, rho_hat):                   # [q1,q2,a1,a2,o]
    W_ask[q,id] = (q > -2) * exp(alpha - beta * delta(ask_idx(id)))
    W_bid[q,id] = (q < +2) * exp(alpha - beta * delta(bid_idx(id)))
    sell_i = p*rho     * W_ask_i / (1 + W_ask_1 + W_ask_2)
    buy_i  = p*(1-rho) * W_bid_i / (1 + W_bid_1 + W_bid_2)
    none   = 1 - (sell_1 + sell_2 + buy_1 + buy_2)

plan(H):
    V[0] = 0
    for h in 1..H:
        pi = opponent_tensor(ego)[h]
        Pm = einsum(pi[q1,q2,a2], base[q1,q2,a1,a2,o]) -> [q1,q2,a1,o]     # average over rival action
        r  = R[1 if h == 1 else 0]                                          # liquidation only at h = 1
        Q[h,q1,q2,a1] = sum_o Pm[q1,q2,a1,o] * ( r[q1,a1,o] + gamma * V[h-1][next(q1,q2,o)] )
        Q[h,q1,q2,a1] = -inf where a1 is illegal at q1
        V[h] = max_a1 Q[h];   policy[h] = argmax_a1 Q[h]

select_action(obs, legal_mask):
    (q1, q2) = ego_first(obs);  h = obs.time_remaining
    if dirty: plan(H); dirty = False
    a = argmax over ids with legal_mask[id] of Q[h,q1,q2,id]               # tie -> lowest id
    return a
```

---

## 7. Reviewer Acceptance Checklist and Test Plan

| Requirement | Where it is met | Test |
|---|---|---|
| A/B can trace one transition and verify probabilities sum to one | §3.4 (a), (b), (c) with 6-decimal sums; §3.2 proof | `planner_reference.py` asserts the traces; unit test: random legal $(q,a_1,a_2)$, sum $=1$, all $\ge0$, $P_{\text{none}}\ge1-\hat p$ |
| Same dynamic objective as Q-learning ($\gamma$, masks, $V_0=0$, $Q_h=\mathbb E[r_h+\gamma V_{h-1}]$, liquidation once in $r_1$) | §3.5, §4 and the alignment table | Parity test: with a known stationary rival, the planner's $Q_h$ matches Q-learning's converged table up to sampling error |
| Defined sparse-data behavior | §1.4 ladder; §2.1 full support / cold-start uniform | Cold start: $\hat\pi_{\text{opp}}$ uniform, $\hat\psi$ = prior; zero-variance offsets and forced solver failure trigger fallback |
| Defined terminal behavior | §3.5, Example A | $h=1$ values use $V_0=0$ and exactly one liquidation term |
| Does not plan with the rival's current action | §2 intro; counts use pre-step state | Static check: planning code never reads the current step's rival action |
| Joint (not own-only) next inventory | §3.1 table; $V_1(0,\pm2)\ne V_1(0,0)$ | Assert $\sum_{q_2'}P(q_1',q_2')$ equals the own-inventory marginal |
| No exactness promise for the opponent approximation | §2.4, §5.3 | Doc review |
| Dynamic ≠ myopic | Example B | Reference script asserts myopic id $\ne$ dynamic id |

**Items to confirm with the other design docs before merge:** action-id layout (A2) and the rival-quote revelation mode (A6).

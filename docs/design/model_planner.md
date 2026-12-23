# P1-C2: Opponent-State Model and Dynamic-Planning Design

**Purpose.** Specify how the fill model (P1-C1) and a state-conditioned opponent policy produce a *dynamic* inventory transition model and a quotation decision that values future inventory consequences, rather than maximizing immediate expected spread.

**Status.** The planner uses P1-A2 contract `1.0.0-draft.1` (#28) and the shared objective in P1-B1 (#12). [PR #92](https://github.com/Zerune0/market-making-learning/pull/92) records acceptance of the A3 v2 environment parameters. The planner settings remain a draft. §§8–12 document the model, examples, B’s review and outstanding work for #61.

**Companion code.** `docs/design/planner_reference.py` is a self-testing reference implementation. Run `python docs/design/planner_reference.py docs/examples/step_example.json` (or `python -m pytest docs/design/planner_reference.py`). It implements the planner twice (a scalar loop and vectorized tensors) and asserts that they agree, that every number quoted in §3–§4 is reproduced, and that its agent ingests both A2 example packets (rewards, next-state keys and the expected C view). The B2 fixture test in `tests/test_agent_stub.py` exercises both seats with this planner. Real-simulator integration and trained-policy evaluation are still pending.

---

## 0. Contract Reconciliation and Assumptions

### 0.1 How this design follows P1-A2 and P1-B1

| Contract item | Source | Treatment in this design |
|---|---|---|
| Global dealer ids `dealer_0`, `dealer_1`; per-agent observation is ego-first | A2 §3 | The planner always plans for the recipient ("ego") against the other dealer ("rival"). No inventory swapping is needed. C's math dealer 1 is `dealer_0`, math dealer 2 is `dealer_1`, and outcome 0 is `no_trade`; the doc's own labels are "ego fills", "rival fills", "no trade". |
| State key `(q_self, q_opponent, time_remaining)`; `time_remaining` before acting is $H - \text{step}_t$; terminal is $0$ | A2 §3, B1 §1 | $h$ is exactly `time_remaining`; $h=1$ is the last decision and the planner's tables are indexed $[h, q_{\text{self}}, q_{\text{opp}}]$. The reference price is **not** part of the key (see A4). |
| Action id $=3\,b+k$ ($b$ bid index, $k$ ask index), offsets from `PublicConfig.offsets` | A2 §4, B1 §2 | Used unchanged. The planner reads offsets from the config; nothing is hard-coded. |
| **All nine ids stay legal at every non-terminal state.** A disabled side ignores its index, so ids that differ only on that side are aliases (at $+2$: $\{0,3,6\},\{1,4,7\},\{2,5,8\}$ are ask groups; at $-2$: $\{0,1,2\},\{3,4,5\},\{6,7,8\}$ are bid groups). | A2 §4 | The planner computes $Q_h$ for all nine ids and gives aliases **bit-identical values**, so any tie-break only chooses among equivalent quotes. The opponent estimator aggregates rival ids into effective groups (A2: "C aggregates opponent action probabilities over equivalent effects"). The earlier draft's 3-id boundary mask is withdrawn. |
| Reward $=W_{\text{pre-liq}}-W_{\text{before}}-\lambda q'^2+L(q')$; execution at the OLD price, then the price moves; $L$ only on the last step; fee and $L$ enter once | A2 §6 | §3.5 shows the expected-reward derivation and checks it against both A2 packets. |
| Terminal: masks empty, bootstrap zero | A2 §6, B1 §3 | $V_0\equiv 0$; liquidation is inside $\bar r_1$; no separate terminal charge. |
| Feedback is pre-trade: `shared_state`, `action_masks`, `realized_quotes`, **`joint_action` (both submitted ids)**, `opportunity_occurred`, `order_side`, `outcome` $\in\{\text{dealer id},\texttt{no\_trade},\texttt{null}\}$ | A2 §5 | The estimators consume exactly these fields (§1, §2). Because `joint_action` reveals the rival's submitted id every step, the opponent estimator counts full actions. The earlier "partial revelation" mode is dropped. |
| Choice likelihood: active set from the **pre-trade** masks; include outside rejections when at least one dealer is active; exclude no-arrival and both-disabled opportunities; all periods count toward the arrival rate | A2 §5 | §1.2–§1.3 follow this exactly. |
| Agent API `reset(*, dealer_id, public_config, seed_bundle, mode, checkpoint)`, `act(observation) -> int`, `update(observation, action_id, result)` | A2 §2 | §5.4. The earlier `select_action/observe/get_diagnostics` interface is replaced. |
| Naming: Q-learning's $\alpha$ is unrelated to the choice-model intercept | A2 §6 | Config and code use **`fill_intercept`** and **`fill_sensitivity`**. In formulas below the intercept is written $\alpha$ and the sensitivity $\beta$; neither is B's learning rate. |
| Agents see only `PublicConfig`; simulator truth, RNG state and oracle values are private | A2 §2 | The planner reads $f,\lambda,c,\gamma,H$ and offsets from `PublicConfig` only. See the prior note in §1.4. |

### 0.2 Planner assumptions and A3 environment rules

- **A1. Customer side split.** Each arrival is a customer buy with probability $\rho$, estimated with a Beta(1,1) prior (starting value 0.5). P1-C3 made the estimate the default because a fixed 0.5 equals A3's private `customer_buy_probability` (§8.2).
- **A2′. One customer per step.** At most one unit-sized customer order arrives per step (consistent with B1 §2).
- **A3. Fill model.** Given a customer on a side, the choice among the active dealers and an outside option is multinomial logit with utility $\alpha-\beta\,\delta$ for a dealer quoting offset $\delta$ on that side and $0$ for the outside option. Dealers quote simultaneously, before the customer draws.
- **A4. Reference price.** In A3 v2 the price moves after execution independently of the order event. The base increments $(-1,0,1)$ have probabilities $(0.25,0.5,0.25)$ and debug uses zero. Both laws give $\mathbb E[\Delta S]=0$. Arrivals are price-independent and choice depends on offsets and active sides. Shifting all prices equally leaves expected rewards and inventory transitions unchanged.
- **A5. Plan refresh.** The plan is recomputed every $K_{\text{fit}}$ steps and at episode boundaries, so `act` may use a plan up to $K_{\text{fit}}$ steps stale.

### 0.3 Decisions and outstanding checks

1. **Aliases.** B keeps all nine ids. C aggregates equivalent actions at the bounds. Compare effective groups when testing learned values (§7).
2. **Price process.** The accepted A3 v2 laws support omitting the price level under A4. Revisit the state with B if those laws change.
3. **Environment.** Base uses $H=50$ and sensitivity 1.0. Debug uses $H=3$ and sensitivity 0.5. Both use $\gamma=0.95$, $f=0.05$, $\lambda=0.1$, $c=0.2$ and offsets $1,2,3$. §11 links the decisions. The arithmetic examples retain their own illustrative inputs.
4. **Planner.** A’s review of the fill-model prior (§1.4) and the $\rho$ default remains open. Confirm the prior before pilots.

---

## 1. Fill-Model Parameterization, Online Estimation, Regularization, and Fallback

The planner learns customer behavior only from post-action feedback delivered through `update(observation, action_id, result)` and never reads simulator truth.

### 1.1 Inputs, outcomes, parameters

- **Per-step inputs (from `result["feedback"]`):** `opportunity_occurred` $z_t$; `order_side` $s_t\in\{\text{buy},\text{sell}\}$ (null iff $z_t=0$); **pre-trade** side masks `action_masks[d][bid|ask]` $=m_{d,t}$ for each dealer $d$; realized offsets `realized_quotes[d].bid_offset / ask_offset`; `outcome`; the pre-trade `shared_state` (both inventories, `time_remaining`).
- **Active set.** A customer buy uses the **ask** side, a customer sell the **bid** side. $m_{d,t}$ is that side's pre-trade mask. A disabled side has $m=0$ and cannot win.
- **Outcome code (planner-internal):** $y_t=1$ if `outcome` is the ego, $y_t=2$ if it is the rival, $y_t=0$ if `no_trade`. No arrival has no outcome (never coded as $0$).
- **Parameters:** $\hat\psi=(\hat p,\hat\rho,\hat\alpha,\hat\beta)$: per-step arrival probability, customer-buy share, and the MNL intercept and sensitivity.

### 1.2 Likelihood (fully specified)

For an observation $\tau$ with active dealers and weights $w_{d,\tau}=m_{d,\tau}\,e^{\alpha-\beta\delta_{d,\tau}}$ ($d\in\{\text{ego},\text{rival}\}$):

$$P(y_\tau=1\mid\delta_\tau,m_\tau)=\frac{w_{\text{ego},\tau}}{1+w_{\text{ego},\tau}+w_{\text{rival},\tau}},\quad P(y_\tau=2\mid\cdot)=\frac{w_{\text{rival},\tau}}{1+w_{\text{ego},\tau}+w_{\text{rival},\tau}},\quad P(y_\tau=0\mid\cdot)=\frac{1}{1+w_{\text{ego},\tau}+w_{\text{rival},\tau}}.$$

The estimation set is $\mathcal T_{\text{est}}=\{\tau: z_\tau=1,\ m_{\text{ego},\tau}+m_{\text{rival},\tau}\ge1\}$. It **includes** outside rejections (`no_trade`) and **excludes** no-arrival periods and opportunities where both dealers are disabled on the customer's side (A2 §5). The regularized (MAP) objective is

$$\ell_{\text{reg}}(\alpha,\beta)=\sum_{\tau\in\mathcal T_{\text{est}}}\log P(y_\tau\mid\delta_\tau,m_\tau;\alpha,\beta)-\frac{\lambda_{\text{reg}}}{2}\Big[(\alpha-\alpha_0)^2+(\beta-\beta_0)^2\Big],\qquad\lambda_{\text{reg}}=10^{-2}.$$

($\lambda_{\text{reg}}$ is the prior strength, unrelated to the inventory penalty $\lambda$ in `PublicConfig`.)

**Gradient and Hessian.** Let $x_d=(1,-\delta_d)$, $P_d$ the choice probability of active dealer $d$, and $\bar x=\sum_d P_dx_d$. Per observation, $\nabla\log P(y)=x_y-\bar x$ (with $x_0:=0$) and $\nabla^2\log P(y)=-\big[\sum_dP_dx_dx_d^\top-\bar x\bar x^\top\big]$; the prior adds $-\lambda_{\text{reg}}(\theta-\theta_0)$ and $-\lambda_{\text{reg}}I$.

**Why the solver is safe.**

- The MNL log-likelihood is concave and the Gaussian prior makes $\ell_{\text{reg}}$ strictly concave, so the maximizer is unique; damped Newton with backtracking is used (the reference code does this).
- Quotes are chosen before the customer's idiosyncratic draw, so conditioning on $(\delta,m)$ introduces no selection bias from the dealers' strategic quote choices.
- **Sufficient statistics.** The likelihood depends only on counts of $(m_{\text{ego}},m_{\text{rival}},\delta_{\text{ego}},\delta_{\text{rival}},y)$, a few dozen cells, so refits cost $O(1)$ in history length. The customer model is stationary, so no decay is applied to these counts.

### 1.3 Update cadence and arrival rate

- Refit $\hat\theta$ every $K_{\text{fit}}$ steps (default $25$) and at every episode end (`terminal = true`).
- $\hat p=\dfrac{n_{\text{arr}}+1}{n_{\text{steps}}+2}$ (Beta(1,1)); **every** period counts in $n_{\text{steps}}$, including both-disabled opportunities and no-arrivals (A2 §5).
- $\hat\rho=\dfrac{n_{\text{buy}}+1}{n_{\text{arr}}+2}$ (default since P1-C3; `estimate_side_share=False` restores a fixed 0.5 for fixture review only).

### 1.4 Prior, sparse data and solver-failure fallback

**Default prior for the reference code.** With public grid endpoints $d_{min}$ and $d_{max}$, set $\alpha_0=0$ and $\beta_0=\log(2)/(d_{max}-d_{min})$. This assumes the odds of choosing that dealer relative to the outside option halve from the narrowest to the widest quote. On [1, 2, 3] the slope is about 0.3466. This scale convention uses only public offsets. It is a modeling assumption subject to review before the pilots. The previous placeholder (0, 1) happened to match both private coefficients in the revised base proposal. The earlier reference examples still use their separate illustrative parameters. Record any explicit override and its rationale before inspecting pilot outcomes. Rebuild model checkpoints if the prior changes.

A new fit is **accepted** only if all of: $|\mathcal T_{\text{est}}|\ge N_{\min}$ (default $20$); at least two distinct active offsets were observed (otherwise $\alpha$ and $\beta$ are not separately identified); the solver converged; $\hat\beta\in[0.05,10]$ and $|\hat\alpha|\le5$.

1. Fit accepted: use it; `fallback_active = False`.
2. Fit rejected and a previously accepted fit exists: **keep the last accepted $\hat\theta$**; `fallback_active = True`.
3. Fit rejected and none exists (cold start): the prior $(\alpha_0,\beta_0)$ until the first accepted fit; `fallback_active = True`. $\hat p$ and $\hat\rho$ keep their Beta(1,1) estimates, which equal 0.5 only before any period is observed (P1-C3 change; earlier drafts reset $\hat p$ to 0.5 here).

Result: finite, valid probabilities from step $0$; every outcome not structurally disabled by a mask has strictly positive probability (§3.2).

---

## 2. State-Conditioned Opponent Policy Estimator $\hat\pi_{\text{opp}}(a_{-i}\mid q_1,q_2,h)$

When the ego quotes, **the rival's current action is unknown** (simultaneous move; `act` sees only the pre-action observation). The planner therefore never conditions on the realized rival action; it averages over a predictive distribution conditioned on the public state $(q_1,q_2,h)=(q_{\text{self}},q_{\text{opp}},\text{time\_remaining})$. In `update`, the rival's *realized* id (from `joint_action`) is used only as a training observation, indexed by the **pre-step** state, so it can never leak into the action chosen in the same period.

### 2.1 Effective actions

By A2 §4, the rival's ids that differ only on a disabled side have the same effect. Let $\mathcal A_{\text{eff}}(q_2)$ be the canonical representatives: all 9 ids for $q_2\in\{-1,0,1\}$; $\{0,1,2\}$ at $q_2=+2$ (bid disabled, ask index $=\text{id}\bmod3$); $\{0,3,6\}$ at $q_2=-2$ (ask disabled, bid index $=\lfloor\text{id}/3\rfloor$). `canon(q, id)` maps any id to its representative. Counts and probabilities live on $\mathcal A_{\text{eff}}$; the planner then spreads each effective action's mass over its alias rows, which have identical transitions, so this is exactly "aggregating over equivalent effects".

### 2.2 Estimator with hierarchical smoothing

Let $\mathcal A=\mathcal A_{\text{eff}}(q_2)$, $N(\cdot)$ be recency-weighted counts, $n(\cdot)=\sum_{a\in\mathcal A}N(\cdot,a)$ and $\tau=\kappa|\mathcal A|$ ($\kappa=0.5$). Back off from fine to coarse, each level using the next coarser as its prior:

$$\hat\pi^{(0)}(a)=\tfrac1{|\mathcal A|},\qquad \hat\pi^{(1)}(a\mid q_2)=\frac{N(q_2,a)+\tau\,\hat\pi^{(0)}(a)}{n(q_2)+\tau},\qquad \hat\pi^{(2)}(a\mid q_1,q_2)=\frac{N(q_1,q_2,a)+\tau\,\hat\pi^{(1)}(a)}{n(q_1,q_2)+\tau},$$
$$\hat\pi_{\text{opp}}(a\mid q_1,q_2,h)=\frac{N(q_1,q_2,h,a)+\tau\,\hat\pi^{(2)}(a)}{n(q_1,q_2,h)+\tau},\qquad\hat\pi_{\text{opp}}(a)=0\ \text{for } a\notin\mathcal A.$$

The coarser counts pool over $h$ and over $q_1$.

- **Full support and cold start.** Every effective action has positive probability in every state, including never-visited ones; with no data it is uniform over $\mathcal A$. (A uniformly exploring rival gives each effective boundary quote $1/3$, matching A2 §4.)
- **Why back-off.** The full table has $25\cdot H\cdot 9$ cells; rare joint states (e.g. $(2,2)$) and late layers would otherwise be dominated by the prior.
- **What is counted.** Every step, because `joint_action` is always revealed, including no-arrival steps. The rival's id is an observation of its policy independent of the customer.

### 2.3 Non-stationarity and non-exactness

Smoothed empirical frequencies treat the rival as a **stationary Markov policy** over $(q_1,q_2,h)$. Against an adaptive rival (e.g. a Q-learner whose policy drifts), this is a **local stationary best-response approximation**, not an equilibrium forecast; no exactness is claimed. To track drift, apply forgetting $N\leftarrow\zeta N$ ($\zeta=0.99$) at each episode boundary. In frozen evaluation the counts are not updated (A2 §6, B1 §5).

---

## 3. Joint-Inventory Transition Model and Expected One-Step Reward

Fix the ego (inventory $q_1$) and rival (inventory $q_2$) at $(q_1,q_2,h)$ with ego id $a_1$ and rival id $a_2$. Offsets give $\delta_i^{\text{ask}},\delta_i^{\text{bid}}$; pre-trade masks give $m_i^{\text{ask}}=\mathbb I(q_i>-2)$ and $m_i^{\text{bid}}=\mathbb I(q_i<+2)$. Define $W^a_i=m_i^{\text{ask}}e^{\hat\alpha-\hat\beta\delta_i^{\text{ask}}}$ and $W^b_i=m_i^{\text{bid}}e^{\hat\alpha-\hat\beta\delta_i^{\text{bid}}}$. A disabled side has weight exactly $0$, which is how aliases come out identical.

### 3.1 Five mutually exclusive outcomes given $(a_1,a_2)$

A customer **buy** is executed by a dealer **selling at its ask**; a customer **sell** by a dealer **buying at its bid**.

| # | Event | Probability | Next $(q_1',q_2')$ | $\bar r_h(q_1,a_1,q_1')$ |
|---|---|---|---|---|
| 1 | Customer BUY, **ego sells** at $S+\delta_1^{\text{ask}}$ | $\hat p\hat\rho\,\dfrac{W^a_1}{1+W^a_1+W^a_2}$ | $(q_1-1,\,q_2)$ | $\delta_1^{\text{ask}}-f-\lambda(q_1-1)^2+\mathbb I(h{=}1)L(q_1-1)$ |
| 2 | Customer BUY, **rival sells** | $\hat p\hat\rho\,\dfrac{W^a_2}{1+W^a_1+W^a_2}$ | $(q_1,\,q_2-1)$ | $-\lambda q_1^2+\mathbb I(h{=}1)L(q_1)$ |
| 3 | Customer SELL, **ego buys** at $S-\delta_1^{\text{bid}}$ | $\hat p(1-\hat\rho)\,\dfrac{W^b_1}{1+W^b_1+W^b_2}$ | $(q_1+1,\,q_2)$ | $\delta_1^{\text{bid}}-f-\lambda(q_1+1)^2+\mathbb I(h{=}1)L(q_1+1)$ |
| 4 | Customer SELL, **rival buys** | $\hat p(1-\hat\rho)\,\dfrac{W^b_2}{1+W^b_1+W^b_2}$ | $(q_1,\,q_2+1)$ | $-\lambda q_1^2+\mathbb I(h{=}1)L(q_1)$ |
| 5 | No trade (no arrival, or outside option) | $1-\sum_{k=1}^4P_k$ | $(q_1,\,q_2)$ | $-\lambda q_1^2+\mathbb I(h{=}1)L(q_1)$ |

**Customer side and winner change both inventories.** A buy lowers the *winner's* inventory by one; a sell raises it by one; the loser is unchanged. When the ego does not trade, the rival's fill still moves $q_2\to q_2\pm1$, which changes the rival's masks and quoting incentives at $h-1$. Numerically, at $h=1$ the ego's value at the same $q_1=+1$ depends on the rival's inventory ($V_1(1,-2)=0.0748$ versus $V_1(1,-1)=0.0318$) because a rival at $-2$ cannot sell, so the ego's asks face no competition.

### 3.2 Properties A/B can verify

- **Normalization.** Let $\Pi^a=\frac{W^a_1+W^a_2}{1+W^a_1+W^a_2}\in[0,1)$ and $\Pi^b$ likewise. Then $\sum_{k=1}^4P_k=\hat p[\hat\rho\Pi^a+(1-\hat\rho)\Pi^b]<\hat p<1$, so
  $$P_{\text{none}}=(1-\hat p)+\hat p\big[\hat\rho(1-\Pi^a)+(1-\hat\rho)(1-\Pi^b)\big]\ \ge\ 1-\hat p>0.$$
  All five probabilities are non-negative and sum to one. This also covers the corner states: both asks are disabled only at $(-2,-2)$ and both bids only at $(+2,+2)$ (A2 §4), where $\Pi^a=0$ (resp. $\Pi^b=0$), so a customer on that side is simply unserved and falls into no-trade.
- **Masks.** A disabled side has weight $0$, so that dealer's fill probability on that side is exactly $0$ and the next state stays inside the $5\times5$ grid. All other outcomes are strictly positive.
- **Reward.** Given $a_1$, the reward depends on the outcome only through $q_1'\in\{q_1-1,q_1,q_1+1\}$, so rival fills and no-trade share a reward, but land in different joint states.

### 3.3 Marginalizing the unknown rival action

$$P(q_1',q_2'\mid q_1,q_2,h,a_1)=\sum_{a_2\in\mathcal A_{\text{eff}}(q_2)}\hat\pi_{\text{opp}}(a_2\mid q_1,q_2,h)\;P(q_1',q_2'\mid q_1,q_2,a_1,a_2).$$

Each conditional row sums to one and $\hat\pi_{\text{opp}}$ is a probability vector on $\mathcal A_{\text{eff}}$, so the marginal row sums to one.

### 3.4 Numerical trace (anchored on the A2 packet)

Illustrative fill parameters (**not** the simulator truth in the packet): $\hat\alpha=1.5,\ \hat\beta=1.5,\ \hat p=0.9,\ \hat\rho=0.5$. The weights $e^{\hat\alpha-\hat\beta\delta}$ are $1.000000,\ 0.223130,\ 0.049787$ for $\delta=1,2,3$. Economics are the A2 fixture's: $f=.05,\lambda=.1,c=.2,\gamma=.95,H=3$.

**(a) One $(a_1,a_2)$ pair at a boundary.** A2 packet example 1: `dealer_0` has $q=+1$, quotes id 0 (offsets 1/1); `dealer_1` has $q=-2$ (ask disabled), quotes id 8 (offsets 3/3). Ask side: only the ego is active, $W^a_1=1.000000$, $W^a_2=0$. Bid side: both active, $W^b_1=1.000000$, $W^b_2=0.049787$, denominator $2.049787$.

| Outcome | Probability | Next $(q_1',q_2')$ |
|---|---|---|
| ego sells | $0.45\times\frac{1}{2}=0.225000$ | $(0,-2)$ |
| rival sells | $0$ (ask disabled) | n/a |
| ego buys | $0.45\times0.487858=0.219535$ | $(2,-2)$ |
| rival buys | $0.45\times0.024288=0.010930$ | $(1,-1)$ |
| none | $1-0.455465=0.544535$ | $(1,-2)$ |
| **Sum** | **1.000000** | |

(The packet's realized outcome, `dealer_1` fills at its bid of 97, is the "rival buys" row.)

**(b) Aliases.** At $q_1=+2$ the ids $1,4,7$ all mean "ask offset 2, no bid"; their rows in the base tensor and their $Q_h$ values are identical (asserted exactly in the reference code), and likewise $\{0,3,6\}$ and $\{2,5,8\}$; at $q_1=-2$ the groups are $\{0,1,2\},\{3,4,5\},\{6,7,8\}$.

**(c) Marginalization over the rival** (cold-start uniform; $q_2=-2$ so three effective ids, with bid offsets 1, 2, 3 each with probability $1/3$; ego plays id 0):

| Rival bid offset | ego sells | ego buys | rival buys | none |
|---|---|---|---|---|
| 1 (id 0) | 0.225000 | 0.150000 | 0.150000 | 0.475000 |
| 2 (id 3) | 0.225000 | 0.202417 | 0.045165 | 0.527417 |
| 3 (id 6) | 0.225000 | 0.219535 | 0.010930 | 0.544535 |
| **average** | **0.225000** | **0.190651** | **0.068698** | **0.515651** |

Marginal next-state distribution for ego id 0: $(0,-2)$: $0.225000$; $(2,-2)$: $0.190651$; $(1,-1)$: $0.068698$; $(1,-2)$: $0.515651$; **sum $=1.000000$**.

### 3.5 Reference-price assumption, expected reward and terminal liquidation

By A2 §6, a fill happens at the old price, then $S$ moves, wealth is marked at $S_{\text{next}}$, the penalty is charged on the post-execution inventory $q'$ and $L(q')=-c|q'|$ is added only when $h=1$. For a sell: $W_{\text{pre}}-W_{\text{before}}=(S+\delta-f)+(q-1)(S+\Delta S)-qS=\delta-f+q'\Delta S$; likewise for a buy and for no trade ($q\Delta S$). Hence the realized reward is

$$r_h=\underbrace{(\delta-f)\,\mathbb I(\text{fill})}_{\text{edge}}+q'\Delta S-\lambda q'^2+\mathbb I(h{=}1)\,L(q'),\qquad\bar r_h=\mathbb E_{\Delta S}[r_h]\ \text{drops the }q'\Delta S\text{ term (A4)}.$$

So expected rewards and the optimal policy are invariant to the price level $S$, and the table in §3.1 is exact. The reference code checks the realized formula against both A2 packets:

| Packet / dealer | $q\to q'$, $h$ | realized $r$ | packet reward |
|---|---|---|---|
| ex. 1, `dealer_0` (no fill) | $1\to1$, $h=3$ | $-0.1+1\cdot(+1)=0.9$ | 0.9 |
| ex. 1, `dealer_1` (buys at offset 3) | $-2\to-1$, $h=3$ | $3-0.05-0.1+(-1)(+1)=1.85$ | 1.85 |
| ex. 2, `dealer_0` (no arrival, terminal) | $1\to1$, $h=1$ | $-0.1+1-0.2=0.7$ | 0.7 |
| ex. 2, `dealer_1` (no arrival, terminal) | $-1\to-1$, $h=1$ | $-0.1-1-0.2=-1.3$ | $-1.3$ |

At $h=1$ the liquidation term is included **once** inside $r_1$, and $V_0\equiv0$. B's `next_state_key` after a terminal step is $(0,0,0)$ because inventory is liquidated; since $V_0\equiv0$ for every inventory, the planner is indifferent to it.

---

## 4. Finite-Horizon Backward Induction and Worked Examples

With the same $\gamma$, legal ids, step reward and boundary $V_0\equiv0$ as B1:

$$V_0(q_1,q_2)=0\quad\forall(q_1,q_2),$$
$$Q_h(q_1,q_2,a_1)=\sum_{(q_1',q_2')}P(q_1',q_2'\mid q_1,q_2,h,a_1)\Big[\bar r_h(q_1,a_1,q_1')+\gamma V_{h-1}(q_1',q_2')\Big],\quad a_1\in\{0,\dots,8\},$$
$$V_h(q_1,q_2)=\max_{a_1\in\{0..8\}}Q_h(q_1,q_2,a_1),\qquad \pi^*_h(q_1,q_2)\in\arg\max_{a_1}Q_h(q_1,q_2,a_1)\ \text{(exact ties broken as in §5.4)}.$$

**Timing and discount alignment with B1.**

| | Q-learner (B1 §3) | Planner |
|---|---|---|
| State key | $(q_{\text{self}},q_{\text{opp}},\text{time\_remaining})$ | same; $Q_h[q_1,q_2,\text{id}]$ has the same indexing as B's table |
| Step $h>1$ | $y=r+\gamma\max_{b\in\text{legal}(s')}Q(s',b)$, $s'$ has $h-1$ | $\sum P\,[\bar r_h+\gamma V_{h-1}]$, $V_{h-1}=\max_{a'}Q_{h-1}$ |
| Step $h=1$ (`done`) | $y=r$ (liquidation inside $r$) | $V_0\equiv0$ so $Q_1=\sum P\,\bar r_1$ |
| Discount | $\gamma$ once per step | $\gamma$ once per step |
| Legal set | all nine ids before terminal, empty at terminal | all nine ids, none at $h=0$ |

For a stationary rival, B's TD target is an unbiased sample of the planner's Bellman backup, so they share a fixed point. B's learned values for alias ids may differ between aliases; the planner's do not. Compare **effective groups**.

### Worked Example A: terminal layer ($h=1$)

State from A2 packet example 2: $(q_1,q_2)=(1,-1)$, $h=1$. Ego plays id 3 (bid offset 2, ask offset 1); rival marginalized uniformly over its nine ids. Rewards use $L(q')=-0.2|q'|$:

| Next $(q_1',q_2')$ | Event | Prob. | $\bar r_1$ | Prob. × $\bar r_1$ |
|---|---|---|---|---|
| $(0,-1)$ | ego sells | 0.190651 | $1-0.05-0.1(0)^2-0.2(0)=0.95$ | $+0.181118$ |
| $(1,-2)$ | rival sells | 0.068698 | $-0.1(1)^2-0.2(1)=-0.30$ | $-0.020609$ |
| $(1,-1)$ | none | 0.579679 | $-0.30$ | $-0.173904$ |
| $(1,0)$ | rival buys | 0.096481 | $-0.30$ | $-0.028944$ |
| $(2,-1)$ | ego buys | 0.064491 | $2-0.05-0.1(2)^2-0.2(2)=1.15$ | $+0.074165$ |

Probabilities sum to $1$. Since $V_0\equiv0$: $Q_1(1,-1,\text{id }3)=\mathbf{0.0318}$. No separate terminal charge is subtracted, matching B's target $y=r$ when `done`. All nine ids at $(1,-1)$, $h=1$ ($Q_1$ by [bid index × ask index]):

| bid idx \ ask idx | 0 | 1 | 2 |
|---|---|---|---|
| 0 | 0.0241 | −0.0691 | −0.1612 |
| 1 | **0.0318** | −0.0614 | −0.1535 |
| 2 | −0.0217 | −0.1150 | −0.2071 |

The optimum is id 3, so $V_1(1,-1)=0.0318$. The full terminal layer $V_1(q_1,q_2)$ (rows $q_1=-2..2$, columns $q_2=-2..2$) is the continuation input for Example B:

| $q_1\backslash q_2$ | −2 | −1 | 0 | 1 | 2 |
|---|---|---|---|---|---|
| −2 | −0.5236 | −0.5236 | −0.5236 | −0.5236 | −0.4737 |
| −1 | 0.0573 | 0.0318 | 0.0318 | 0.0318 | 0.0748 |
| 0 | 0.2702 | 0.2478 | 0.2478 | 0.2478 | 0.2702 |
| 1 | 0.0748 | 0.0318 | 0.0318 | 0.0318 | 0.0573 |
| 2 | −0.4737 | −0.5236 | −0.5236 | −0.5236 | −0.5236 |

Holding $|q_1'|=2$ into the last step costs about $0.74$ against being flat ($-0.4737$ versus $0.2702$ at $q_2=-2$), through $\lambda q'^2$ and the liquidation cost.

### Worked Example B: two-step inventory trade-off ($h=2\to h=1$), where myopic and dynamic choices differ

State $(q_1,q_2)=(1,-2)$ (the A2 example-1 state), $h=2$, $\gamma=0.95$, rival marginalized as in §3.4(c). Compare id 0 (tight both sides, bid 1/ask 1) with id 3 (wide bid 2, tight ask 1). Both sell with the same probability $0.225$ (the rival cannot ask), but tight quoting buys a second unit far more often. Marginal next-state distributions, rewards at $h=2$ (no liquidation; a buy at offset $\delta$ earns $\delta-0.05-0.1\cdot2^2$), and the continuation values from the table above:

| Next $(q_1',q_2')$ | $V_1$ | tight (id 0): prob. | $\bar r_2$ | wide bid (id 3): prob. | $\bar r_2$ |
|---|---|---|---|---|---|
| $(0,-2)$ ego sells | 0.2702 | 0.225000 | 0.95 | 0.225000 | 0.95 |
| $(1,-2)$ none | 0.0748 | 0.515651 | −0.10 | 0.614028 | −0.10 |
| $(1,-1)$ rival buys | 0.0318 | 0.068698 | −0.10 | 0.096481 | −0.10 |
| $(2,-2)$ ego buys | −0.4737 | 0.190651 | 0.55 | 0.064491 | 1.55 |

| | tight (id 0) | wide bid (id 3) |
|---|---|---|
| Immediate $\mathbb E[\bar r_2]$ | **0.2602** | 0.2427 |
| Continuation $\sum P\,V_1$ | 0.0112 | 0.0792 |
| $Q_2=\mathbb E[\bar r_2]+0.95\sum P\,V_1$ | 0.2708 | **0.3179** |

(Arithmetic uses unrounded probabilities; 4-decimal displays can differ from a hand calculation in the last digit.)

**Myopic and dynamic choices differ.** A myopic spread-maximizer picks the tight quote (higher immediate reward, $0.2602>0.2427$), but the dynamic planner picks the wide bid: tight quoting leaves the ego at $q_1'=+2$ with probability $0.191$ (versus $0.064$), a state worth $-0.4737$ at the last step. The decomposition is immediate gap $-0.0175$ against continuation gap $+0.95\times0.0680=+0.0646$, a net $+0.0471$ for the dynamic choice. Full grids at $(1,-2)$, $h=2$:

| Immediate $\mathbb E[\bar r_2]$ | ask 0 | ask 1 | ask 2 | | $Q_2$ (dynamic) | ask 0 | ask 1 | ask 2 |
|---|---|---|---|---|---|---|---|---|
| **bid 0** | **0.2602** | 0.1922 | 0.0890 | | **bid 0** | 0.2708 | 0.1763 | 0.0619 |
| **bid 1** | 0.2427 | 0.1747 | 0.0715 | | **bid 1** | **0.3179** | 0.2234 | 0.1089 |
| **bid 2** | 0.1795 | 0.1115 | 0.0083 | | **bid 2** | 0.2794 | 0.1849 | 0.0704 |

Myopic argmax is id 0; dynamic argmax is id 3 (bid index 1, ask index 0).

---

## 5. Computational Size, Caching, Risks, and Planner Interface

### 5.1 Size

- Joint inventory grid $5\times5=25$; $25H$ decision states over $H$ layers ($75$ for $H=3$, $1{,}250$ for $H=50$).
- Because all nine ids are legal, the Q-table has $25\cdot9=225$ entries per layer ($225H$, matching B1's unmasked count). The number of **effective** ego state-actions is smaller: $15\cdot9+10\cdot3=165$ per layer, because boundary inventories have only three distinct quotes.
- Base tensor $P(\cdot\mid q_1,q_2,a_1,a_2)$: $5\times5\times9\times9\times5=10{,}125$ entries (about $81$ KB).
- Per backward layer: marginalizing over the rival is $\le10{,}125$ multiply-adds and the Bellman backup is $25\times9\times5=1{,}125$, so about $1.1\times10^{4}\,H$ operations.
- **Measured** (vectorized NumPy, cached base tensor, development sandbox): about $0.4$ ms for $H=3$ and about $3$ ms for $H=50$ per full plan.

### 5.2 Caching and recomputation

1. **Reward tensor** $R[\text{terminal},q_1,a_1,o]$ depends only on `PublicConfig`; build once at `reset`.
2. **Fill tensor** depends only on $(\hat p,\hat\rho,\hat\alpha,\hat\beta)$; rebuild (about $0.1$ ms) only when these change.
3. **Plan cache:** re-run backward induction only when $\hat\psi$ or $\hat\pi_{\text{opp}}$ is refreshed (every $K_{\text{fit}}$ steps and at episode ends; dirty flag), so `act` is a table lookup (A5).

### 5.3 Approximation risks

1. **Non-stationary or adaptive rival.** Counts lag policy shifts; forgetting $\zeta$ helps but a learning rival remains a moving target, and two planners can cycle. The planner is a best response to a forecast, not an equilibrium.
2. **Sparse joint states.** Corner states such as $(2,2)$ and late layers are rarely visited; back-off reduces but does not remove dependence on the prior.
3. **Misspecification.** If the true customer choice deviates from linear-offset MNL, the planner optimizes a projected parametric model.
4. **Point estimates.** The plan ignores estimation uncertainty (no posterior averaging); with little data the prior dominates by design.
5. **Dynamics assumptions.** The planning state omits the reference price and uses $\mathbb E[\Delta S]=0$ with price-independent arrivals (A4). Changes to translation invariance require a joint review of the state key with B.
6. **Horizon.** The plan assumes the episode ends exactly at $h=0$; truncation is out of scope (A2 rejects `truncated=true` for integrated learning).

### 5.4 Planner interface (A2 signatures)

```python
class PlannerAgent:
    def __init__(
        self,
        *,
        K_fit=25,
        N_min=20,
        lam_reg=1e-2,
        prior=None,  # computed from public offsets at reset unless explicitly supplied
        kappa=0.5,
        zeta=0.99,
        beta_bounds=(0.05, 10.0),
        intercept_max=5.0,
        estimate_side_share=True,
        allow_unapproved_fixture=False,
    ):
        """Hyperparameters only. Economics, offsets and horizon come from PublicConfig."""

    def reset(self, *, dealer_id, public_config, seed_bundle, mode, checkpoint=None):
        """Start of a run, not of an episode: learned estimates persist across episodes.
        Refuses unapproved configs unless allow_unapproved_fixture is set (fixture review)."""

    def act(self, observation) -> int:
        """Own pre-action observation only. Returns an id in legal_action_ids; exact ties
        (aliases) are broken uniformly with the `greedy_tie_break` stream."""

    def update(self, observation, action_id, result) -> None:
        """Consumes the shared StepResult. No-op in mode == 'frozen_evaluation'."""

    def get_diagnostics(self) -> dict:
        """p_arr_hat, rho_hat, fill_intercept_hat, fill_sensitivity_hat, fallback_active,
        n_fit_obs, plan_version, min_opp_mass."""
```

- **Inputs.** `act` uses the own observation $(q_{\text{self}},q_{\text{opp}},\text{time\_remaining},\text{legal ids})$; `update` uses `result["feedback"]` and `result["terminal"]`. The planner never reads `audit_only`, simulator truth, or the other agent's observation.
- **Modes.** `training` updates counts, the fill model and the plan; `frozen_evaluation` updates nothing (A2 §6).
- **Seeds.** Only `AgentSeeds["greedy_tie_break"]` is used. The planner is otherwise deterministic and uses no exploration stream, so it does not interfere with B's exploration schedule.
- **Parity hook.** A `q_table()` method exposes $Q_h[q_1,q_2,\text{id}]$ for comparison with B's table (§7).

---

## 6. Pseudocode

```text
state: cells[(m_ego, m_riv, d_ego, d_riv, y)]  (MNL counts), n_steps, n_arr, n_buy,
       N[h, q1, q2, effective_id] (rival counts), theta_hat, last_good_theta, p_hat, rho_hat,
       Q[h, q1, q2, id], dirty, t

update(obs, a, result):                       # training mode only
    fb = result.feedback;  ss = fb.shared_state
    n_steps += 1
    N[ss.time_remaining, q_ego, q_riv, canon(q_riv, fb.joint_action[rival])] += 1     # pre-step state
    if fb.opportunity_occurred:
        n_arr += 1;  n_buy += (fb.order_side == "buy")
        side = "ask" if fb.order_side == "buy" else "bid"
        m_e, m_r = fb.action_masks[ego][side], fb.action_masks[rival][side]       # PRE-trade masks
        if m_e or m_r:                                                            # T_est
            y = {ego: 1, rival: 2, "no_trade": 0}[fb.outcome]
            cells[(m_e, m_r, offset_e if m_e else 0, offset_r if m_r else 0, y)] += 1
    t += 1
    if result.terminal: N *= zeta                                                 # forgetting
    if t % K_fit == 0 or result.terminal: refit();  dirty = True

refit():
    p_hat = (n_arr + 1) / (n_steps + 2);  rho_hat = (n_buy + 1) / (n_arr + 2)
    ok = n_obs(cells) >= N_min and number_of_distinct_active_offsets(cells) > 1
    if ok: theta, converged = damped_newton(-ell_reg, init = prior);  ok = converged and bounds_ok(theta)
    if ok:                theta_hat = last_good_theta = theta;  fallback_active = False
    elif last_good_theta: theta_hat = last_good_theta;          fallback_active = True
    else:                 theta_hat = prior;                    fallback_active = True   # p_hat, rho_hat kept

opponent_tensor():                            # pi[h, q1, q2, a2], zero on non-effective ids
    for h, q1, q2 in grid:
        A = effective_ids(q2);  tau = kappa * len(A)
        p1 = (N[q2][A]         + tau * uniform(A)) / (n[q2]         + tau)         # pool over q1, h
        p2 = (N[q1, q2][A]     + tau * p1        ) / (n[q1, q2]     + tau)         # pool over h
        pi = (N[h, q1, q2][A]  + tau * p2        ) / (n[h, q1, q2]  + tau)

build_base(theta_hat, p_hat, rho_hat):        # [q1, q2, a1, a2, o]; o = (sell1, sell2, buy1, buy2, none)
    W_ask[q, id] = (q > -2) * exp(alpha - beta * offset[id mod 3])
    W_bid[q, id] = (q < +2) * exp(alpha - beta * offset[id div 3])
    sell_i = p * rho       * W_ask_i / (1 + W_ask_1 + W_ask_2)
    buy_i  = p * (1 - rho) * W_bid_i / (1 + W_bid_1 + W_bid_2)
    none   = 1 - (sell_1 + sell_2 + buy_1 + buy_2)

plan():
    V[0] = 0
    for h in 1..H:
        Pm = sum over a2 of pi[h, q1, q2, a2] * base[q1, q2, a1, a2, o]                # rival averaged out
        r  = R[1 if h == 1 else 0]            # liquidation only inside r_1 (h == 1)
        Q[h, q1, q2, a1] = sum_o Pm[q1, q2, a1, o] * (r[q1, a1, o] + gamma * V[h-1][next(q1, q2, o)])
        Q[h, q1, q2, a1] = Q[h, q1, q2, canon(q1, a1)]                                # aliases equal
        V[h] = max over a1 of Q[h];  policy[h] = argmax over a1

act(obs):
    if dirty: plan();  dirty = False
    best = max(Q[h, q1, q2, a] for a in obs.legal_action_ids)
    return uniform_choice_with(greedy_tie_break_rng, [a for a in legal if Q[h, q1, q2, a] == best])
```

---

## 7. Reviewer Acceptance Checklist and Test Plan

| Requirement | Where it is met | Test (in `planner_reference.py`) |
|---|---|---|
| A/B can trace one transition and verify probabilities sum to one | §3.4 (a), (c), anchored on the A2 packet; §3.2 proof | `test_probabilities_sum_to_one_and_masks`, `test_doc_numbers`: all five probabilities $\ge0$, sum $=1$, $P_{\text{none}}\ge1-\hat p$ |
| Same dynamic objective as Q-learning ($\gamma$, ids, $V_0=0$, $Q_h=\mathbb E[r_h+\gamma V_{h-1}]$, liquidation once in $r_1$) | §3.5, §4 and the alignment table | `check_packet`: realized rewards, next-state keys, terminal $(0,0,0)$ for both packets and both dealers |
| Defined sparse-data behavior | §1.4 ladder; §2.2 full support and cold-start uniform | `test_fit_recovery_and_fallback` (recovery from simulated feedback; prior and `fallback_active` when data are short), `test_estimator` |
| Defined terminal behavior | §3.5, Example A | $h=1$ values use $V_0=0$ and one liquidation term |
| Does not plan with the rival's current action | §2 intro; counts use the pre-step state | `act` reads only the own observation; the rival id enters only via `update` |
| Joint (not own-only) next inventory | §3.1; $V_1(1,-2)\ne V_1(1,-1)$ | Transition tables carry both $q_1'$ and $q_2'$; loop and vectorized planner agree (`test_loop_equals_vectorised`) |
| Alias handling matches A2 §4 | §0.1, §2.1, §3.4(b) | `test_alias_ids_identical`, estimator aliasing in `test_estimator` |
| Consumes the A2 packet's pre-trade masks and choice categories | §1.1–§1.3 | `check_packet`: example 1 yields the cell $(\text{both active},1,3,y{=}2)$; example 2 (no arrival) yields none |
| No exactness promise for the opponent approximation | §2.3, §5.3 | Doc review |
| Dynamic differs from myopic | Example B | Asserted: myopic id $0$, dynamic id $3$ |

**Remaining checks.** Compare effective action groups against B’s learned table for a stationary rival and test both learners with A’s simulator. The examples above use fixture economics and illustrative fill parameters. See §11 for the separate environment and planner decisions.

---

## 8. P1-C3: Reconciliation with the P1-A3 execution rule

Sources: [P1-A3 reward and limits](reward_and_limits.md) §3 and §5, [configs/base.json](../../configs/base.json), [configs/debug.json](../../configs/debug.json) and the A3 checker's `choice_probabilities`. §11 links the A3 v2 acceptance record and lists the outstanding planner checks.

### 8.1 Model family versus the environment law

| A3 execution rule | C model | Match |
| --- | --- | --- |
| At most one unit customer per period; arrival probability `arrival_probability` | Bernoulli arrival $\hat p$ | Same family; $\hat p$ estimated |
| Customer buy with probability `customer_buy_probability` | Bernoulli side $\hat\rho$ | Same family; $\hat\rho$ estimated (§8.2) |
| Choice among active dealers and outside: weight `exp(fill_intercept - fill_sensitivity*offset)`, outside weight `outside_weight` | MNL with utility $\alpha-\beta\delta$, outside utility 0 | Same family. C's $\alpha$ equals `fill_intercept - log(outside_weight)`; only the difference is identified, so `outside_weight` is not a separate C parameter. **For A:** both configs set `outside_weight: 1`, but `check_accounting_fixtures.choice_probabilities` hard-codes the outside weight as 1.0 rather than reading it, so the two would disagree if the config value changed |
| Disabled sides removed before normalization; both-disabled side means outside with probability one | Weight exactly 0 for a disabled side; both-disabled arrivals excluded from the likelihood | Exact |
| One sensitivity for both sides and both dealers | One $(\alpha,\beta)$ pair | Exact under A3; side or dealer asymmetry would be misspecification (§8.3) |
| Execution at the old price, then an additive price move independent of the order event, mean zero | Planner drops $q'\Delta S$ in expectation and omits $S$ from the state | Exact for base (`[-1,0,1]`, `[.25,.5,.25]`) and debug (`[0]`) |
| Fee once to the winner; penalty $\lambda q'^2$; $L(q')=-c\lvert q'\rvert$ only at $h=1$; terminal bootstrap zero | §3.5 reward table and $V_0=0$ | Exact; checked against all 17 A3 fixtures by `tests/test_accounting_fixtures.py` |
| Rival's policy | Stationary Markov estimate over $(q_1,q_2,h)$ | **Deliberate approximation.** A learning rival is nonstationary (§2.3); this is the only intended mismatch in the main design |

**No deliberate misspecification of the customer model in the main study.** Under A3's laws the MNL family contains the truth, so a gap between the planner and the oracle comes from finite-sample estimation error, opponent-model error or exploration, not from the functional form. An optional misspecification check (for example side-specific sensitivities in the simulator while C keeps one $\beta$) belongs after the main study and needs a new A config identity.

### 8.2 What is estimated, what is common knowledge, what is oracle-only

| Category | Items | Source the agent may read |
| --- | --- | --- |
| **Estimated online** | $\hat\alpha$, $\hat\beta$ (MNL), $\hat p$ (arrival), $\hat\rho$ (buy share), $\hat\pi_{\text{opp}}$ (rival policy) | Shared post-action `StepResult.feedback` only |
| **Common knowledge (public config)** | Offsets, inventory bounds, horizon, $\gamma$, fee, $\lambda$, liquidation rule and $c$, mask policy, contract version | `public_config`, identical for Q-learning |
| **Common knowledge (contract rules, not numbers)** | Event order, one unit customer per period, side masks, alias groups, reward formula, terminal liquidation once | A2/A3 documents; Q-learning embodies the same rules through the environment |
| **Structural assumptions (disclosed, not estimated)** | MNL functional form with an outside option; one sensitivity for both sides; price move independent of the order event with mean zero; rival treated as stationary Markov | Design choice, written here and in the README |
| **Oracle-only diagnostics** | Every `simulator_private` field, `initial_state.cash`, `audit_only` / `audit_last_step`, environment seeds and RNG state, $V^\*$, oracle policies, fill-parameter error, predicted-vs-true fill probabilities, planning loss | Analysis scripts only; never passed to `reset`, `act` or `update` |

**Correction made in P1-C3.** The reference agent previously fixed $\hat\rho=0.5$, which is exactly A3's private `customer_buy_probability`. Like the old prior that matched simulator truth, a fixed value equal to truth would flatter the planner. `estimate_side_share` now defaults to `True` (Beta(1,1), so the starting value is still 0.5). Fixture review can still set it to `False` explicitly.

**Data availability check against Q-learning.** Every estimator input (`shared_state`, `joint_action`, `action_masks`, `realized_quotes`, `opportunity_occurred`, `order_side`, `outcome`, `terminal`) is a field of the same A2 `StepResult` that B's runner passes to the Q-learner, and the planner reads nothing else except `public_config` and its own `greedy_tie_break` seed. No estimator input is unavailable to Q-learning. Q-learning simply does not use the quote and outcome fields.

### 8.3 Objective alignment

| Item | Q-learning (B1, B3) | Model planner | Status |
| --- | --- | --- | --- |
| Objective | $\sum_{t=0}^{H-1}\gamma^t r_t$ with A3's reward | Same; $Q_h=\mathbb E[r_h+\gamma V_{h-1}]$, $V_0=0$ | Aligned |
| Terminal | Target $r$; no maximum over an empty mask | $Q_1=\mathbb E[r_1]$, liquidation inside $r_1$ | Aligned |
| State | $(q_\text{self},q_\text{opp},h)$ | Same | Aligned |
| Legal ids | Nine before terminal; aliases kept as separate entries | Nine; alias values identical | Aligned; parity must compare effective groups |
| Exploration | Shared $\varepsilon$ schedule applied once per decision ([protocol](../experiments/protocol.md)) | The runner must apply the shared wrapper once. The planner only breaks exact ties. | B confirmed the greedy branch in review. The end-to-end check remains open. |
| Tie-breaking | Uniform over exact maxima | Uniform over exact maxima with `greedy_tie_break` | Aligned |
| Frozen evaluation | $\varepsilon=0$, no updates | No count, fit, forgetting or plan update | Aligned |

No unresolved objective mismatch remains. The opponent approximation in §8.1 is a difference in what each learner can represent, not a difference in what it optimizes.

---

## 9. Fit and planning configuration schema

The draft values live in [configs/model_planner_draft.json](../../configs/model_planner_draft.json) with `approved_for_integration: false`. `tests/test_p1_c3_spec.py` checks that the file's defaults match `PlannerAgent` in the reference code.

| Group | Setting | Default | Rule |
| --- | --- | --- | --- |
| Prior / initialization | $(\alpha_0,\beta_0)$ | $(0,\ \log 2/(d_\max-d_\min))$ = (0, 0.346574) on [1, 2, 3] | Public grid only. An override must be recorded with its rationale before pilot outcomes are seen; checkpoints are rebuilt if it changes |
| | $\hat p$, $\hat\rho$ | Beta(1,1): $(n+1)/(N+2)$, so 0.5 before data | Both counted from period one |
| | $\hat\pi_\text{opp}$ | Uniform over rival effective ids | Back-off prior (§2.2) |
| Regularization | $\lambda_\text{reg}$ | 0.01 | Gaussian penalty toward the prior on $(\alpha,\beta)$ |
| Bounds | $\hat\beta$ | [0.05, 10] | Outside: reject the fit |
| | $\lvert\hat\alpha\rvert$ | ≤ 5 | Outside: reject the fit |
| Update frequency | `K_fit` | 25 training decisions | Also refit at every episode end |
| | Plan | After each refit or episode end | Dirty flag; `act` is a lookup otherwise |
| | Opponent forgetting $\zeta$ | 0.99 per training episode | Counts multiplied at episode end |
| | Back-off strength $\kappa$ | 0.5 | $\tau=\kappa\lvert\mathcal A_\text{eff}\rvert$ |
| Stopping (solver) | Newton iterations | ≤ 50 | Converged when $\max\lvert\nabla\rvert<10^{-8}$; accepted at loop end or stall only if $<10^{-5}$ |
| | Line search | Halve from step 1 until the penalized log-likelihood does not fall; give up below $10^{-8}$ | |
| Failure criteria | Too few observations | $\lvert\mathcal T_\text{est}\rvert<N_\min=20$ | Solver not run |
| | Not identified | Fewer than 2 distinct active offsets | Solver not run |
| | Not converged / out of bounds | As above | Fit rejected |
| Fallback (parameters) | Rung 0 | Accepted fit | `fallback_active=False` |
| | Rung 2 | Last accepted fit | `fallback_active=True` |
| | Rung 3 | Prior (cold start) | `fallback_active=True`; $\hat p,\hat\rho$ keep their Beta estimates |
| Fallback (action) | Any rung | Plan with whatever parameters the ladder returns; greedy action from that plan | No separate fixed-quote rule is needed because every rung yields finite, normalized transitions (§3.2) |
| Contract errors | Malformed feedback, illegal winner, terminal `act` | Raise, do not fall back | A fallback must never hide a contract bug |

Rung 1 is intentionally unused so the JSON log can add an intermediate rung (for example a partially pooled fit) without renumbering.

**Planner settings take precedence.** Use `configs/model_planner_draft.json` for planner settings. B3’s `configs/experiment_draft.json` still sets `model_reference.estimate_side_share` to `false`. Before integration, B must set it to `true` and regenerate `configs/experiment_manifest_draft.csv` with `python scripts/build_experiment_manifest.py`. In [the specification tests](../../tests/test_p1_c3_spec.py), `test_experiment_and_planner_drafts_agree` permits only this difference while both drafts are unapproved and B3 remains non-runnable. It also accepts the aligned settings.

**Why the switch matters.** In `test_cold_start_side_share_changes_quote` both dealers submit ID 4 for 25 steps under the base public config. Twenty customer buys choose the outside option and five periods have no arrival. The single offset prevents a choice-model fit. Both variants retain $\hat p=21/27$. At $(0,0,h=25)$ a fixed $\hat\rho=0.5$ yields ID 8, while the default estimate $\hat\rho=21/22$ yields ID 5.

---

## 10. Worked input/output examples

Generated by `python scripts/p1_c3_examples.py --output results/validation/p1_c3_spec_examples.json` and asserted by `tests/test_p1_c3_spec.py`. Count tables are hand-written illustrations, **not** simulated or experimental data. Cells are (active offsets in ego-then-rival order, winner position or none, count).

### 10.1 Fitting

| Case | Input | Screening | Output | Rung used |
| --- | --- | --- | --- | --- |
| F1 | Offset 1 alone: 14 fills, 10 rejections. Offset 3 alone: 5, 15. Pair (1, 3): ego 9, rival 2, outside 7. Pair (2, 2): 4, 4, 8. Total 78 | 78 ≥ 20; offsets {1, 2, 3} | Converged; $\hat\alpha=1.002227$, $\hat\beta=0.742141$; accepted | 0 |
| F2 | Offset 2 alone: 12, 18. Pair (2, 2): 5, 6, 9. Total 50 | One active offset | Solver not run, `one_active_offset` | 2 after F1 (keeps F1's fit); 3 at cold start (prior 0, 0.346574) |
| F3 | Offset 1: 4, 3. Offset 3: 1, 4. Total 12 | 12 < 20 | Solver not run, `n_lt_N_min` | 2 after F1; 3 at cold start |
| F4 | Offset 1: 2 fills, 28 rejections. Offset 3: 25 fills, 5 rejections | Passes | Converged to $\hat\alpha=-4.693873$, $\hat\beta=-2.098256$; rejected, `out_of_bounds` | 2 (keeps F1's fit) |

F1's fit reproduces its own data closely. Single dealer at offset 1: predicted fill 0.565 vs observed 14/24 = 0.583. At offset 3: 0.227 vs 5/20 = 0.250. Pair (1, 3): predicted 0.501 / 0.113 / 0.386 vs observed 0.500 / 0.111 / 0.389. Pair (2, 2): 0.276 each and 0.447 outside vs 0.25 and 0.50.

With F1's period counts (100 periods, 80 arrivals including 2 both-disabled, 41 customer buys): $\hat p=81/102=0.794118$, $\hat\rho=42/82=0.512195$.

### 10.2 Planning

Input: the `public_config` of [configs/debug.json](../../configs/debug.json) ($H=3$, $\gamma=0.95$, $f=0.05$, $\lambda=0.1$, $c=0.2$, offsets 1, 2, 3), F1's $(\hat\alpha,\hat\beta,\hat p,\hat\rho)$ and a cold-start uniform rival over effective ids.

Output at $h=3$, $(q_\text{self},q_\text{opp})=(0,0)$: $V_3=0.981031$, argmax id 4 (bid 2 / ask 2). $Q_3$ by id 0–8: 0.837471, 0.911324, 0.897835, 0.907177, **0.981031**, 0.967542, 0.893874, 0.967727, 0.954238.

Greedy quotes (bid/ask) with the rival flat:

| Own q | h = 3 | h = 2 | h = 1 |
| --- | --- | --- | --- |
| −2 | 1 / off | 1 / off | 2 / off |
| −1 | 2 / 3 | 2 / 3 | 2 / 2 |
| 0 | 2 / 2 | 2 / 2 | 2 / 2 |
| +1 | 3 / 2 | 3 / 2 | 2 / 2 |
| +2 | off / 1 | off / 1 | off / 2 |

The plan skews quotes against inventory before the last step and offers the inventory-reducing side tightly at the limits, as §4's dynamic example predicts.

### 10.3 How P3-C3 will separate the gaps (oracle-only)

The same file has an `oracle_only` block that reads A3's debug `simulator_private` (intercept 0, sensitivity 0.5, outside weight 1, arrival 0.8, buy share 0.5) **only for this diagnostic**. At $(0,0,h=3)$ against the same uniform rival:

| Quantity | Value |
| --- | --- |
| Oracle value $V^\*$ (true model, optimal plan) | 0.821140 |
| True value of the F1-estimated plan | 0.765867 |
| **Planning loss** $V^\* - V^{\hat\pi}_\text{true}$ | 0.055274 |
| Value the agent predicts for its own plan | 0.981031 |
| **Prediction gap** $\hat V - V^{\hat\pi}_\text{true}$ | 0.215164 |

F1 was not drawn from the debug law, so these gaps are large by construction; the point is the bookkeeping. Prediction error (the model believes 0.98) and the cost of acting on it (0.055 lost against the oracle) are reported separately, with the opponent fixed so nonstationarity is excluded. This is the decomposition required by P3-C3 (#65).

---

## 11. Review record

**Environment parameters.** [B’s acceptance](https://github.com/Zerune0/market-making-learning/issues/29#issuecomment-7971434324) and [B’s cross-check for C](https://github.com/Zerune0/market-making-learning/issues/29#issuecomment-7971499748) cover A3 v2. [PR #92](https://github.com/Zerune0/market-making-learning/pull/92) records C’s acceptance as relayed by A (`accepted_v2_via_role_A`). The [versioned evidence](https://github.com/Zerune0/market-making-learning/blob/d457e01dd53f720731ad97dc080c25efdd56158c/results/validation/p1_a3_acceptance.json) applies to the environment only.

**Planner review.** [B’s review of #91](https://github.com/Zerune0/market-making-learning/pull/91#pullrequestreview-6470145968) requested changes. The table records the technical findings carried forward into [#93](https://github.com/Zerune0/market-making-learning/pull/93). A’s review of the planner and end-to-end integration remain open.

| Item | B’s finding | Remaining work |
| --- | --- | --- |
| Likelihood (§§1.2, 8.1) | Pre-trade masks define the active set. The choice fit includes outside rejections when at least one dealer is active. It excludes no-arrivals and both-disabled events. Every period contributes to $\hat p$. | A to review the estimator against the execution rule. |
| Opponent model (§2) | Counts use the pre-trade state and aggregate equivalent rival actions. | Compare effective groups in integrated runs. |
| Bellman objective (§§3.5, 8.3) | Both learners include liquidation once in the last reward and use zero terminal continuation. | Check both learners in the simulator. |
| Data availability (§8.2) | The shared step result supplies the required observations to both agents. | Verify the same inputs in both seats. |
| Exploration (§8.3) | `act()` is greedy apart from tie-breaking. | Verify that the runner applies the shared exploration rule once per decision. |
| Estimation and fallback (§§1.4, 9) | B supported estimating $\rho$ and retaining the arrival and side estimates after a failed cold-start fit. | A to review the prior and default. B to align the experiment draft and manifest before integration. |

---

## 12. Implementation checklist mapped to later C tasks

The reference code in `planner_reference.py` is review material. Production code goes into `src/qd2/agents/` behind B's `Agent` protocol. Items marked "exists" are in the reference code today; everything else is planned.

| # | Item | Status | C task |
| --- | --- | --- | --- |
| 1 | Known-transition backward induction, vectorized and loop versions agree | Exists (reference) | [P2-C1 #21](https://github.com/Zerune0/market-making-learning/issues/21): port to `src/qd2/agents/model.py` |
| 2 | Fixed-opponent values checked against A3 fixtures and B rollouts | Fixtures exist; B rollouts pending | [P2-C2 #62](https://github.com/Zerune0/market-making-learning/issues/62) |
| 3 | Callable oracle (true transitions, labelled oracle-only), cached vs uncached timing | Timing measured once in §5.1 only | [P2-C3 #63](https://github.com/Zerune0/market-making-learning/issues/63) |
| 4 | Online MNL MAP fit with screening, bounds and fallback ladder | Exists (reference) | [P3-C1 #22](https://github.com/Zerune0/market-making-learning/issues/22): add `fallback_rung`, `fit_reason`, `distinct_active_offsets` to diagnostics; per-rung invocation counters |
| 5 | $\hat\rho$ estimated by default; $\hat p$ kept on cold-start fallback | Done in P1-C3 | P3-C1: carry into `src/` |
| 6 | Opponent estimator with back-off, forgetting, frozen-mode no-op | Exists (reference) | [P3-C2 #64](https://github.com/Zerune0/market-making-learning/issues/64) |
| 7 | Load `configs/model_planner_draft.json`; refuse unknown keys | Planned | P3-C2 |
| 8 | Runs under B's runner with the shared $\varepsilon$ wrapper, both seats | B2 tests the agent interface. Align B3 settings and regenerate the manifest (§9) before testing the wrapper. | [P3-C3 #65](https://github.com/Zerune0/market-making-learning/issues/65) |
| 9 | Gap report: prediction gap and planning loss vs oracle, fixed opponent | Bookkeeping shown in §10.3 | P3-C3 |
| 10 | Held-out fill prediction plots (predicted vs empirical by offset pair) | Planned | [P4-C1 #23](https://github.com/Zerune0/market-making-learning/issues/23) |
| 11 | Pre-break gate evidence bundle | Planned | [P4-C3 #67](https://github.com/Zerune0/market-making-learning/issues/67) |
| 12 | Freeze estimator, smoothing and fallback settings for the main runs | Draft values in §9 | [P5-C3 #69](https://github.com/Zerune0/market-making-learning/issues/69) |

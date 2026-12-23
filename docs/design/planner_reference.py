"""Reference implementation + self-test for docs/design/model_planner.md (P1-C2).

Written against the P1-A2 contract (1.0.0-draft.1) and the P1-B1 Q-learning design:
  * action id = 3 * bid_index + ask_index; ALL nine ids are legal before terminal.
    A disabled side ignores its index, so ids that differ only there are aliases.
  * state = (q_self, q_opponent, time_remaining); h = time_remaining, h = 1 is last.
  * agent API: reset(*, dealer_id, public_config, seed_bundle, mode, checkpoint),
    act(observation) -> id, update(observation, action_id, result).
  * learner-visible information only: own observation, PublicConfig, StepResult.

Two independent implementations of the planner are included (a scalar loop that is
easy to audit, and the vectorised tensor version) and the self-test asserts that they
agree, that every number quoted in the design doc is reproduced, and that the agent
ingests the A2 example packet. Run:  python planner_reference.py [path/to/step_example.json]
or  python -m pytest planner_reference.py
"""

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

QS = np.arange(-2, 3)
NID = 9
BID_IDX = np.arange(NID) // 3
ASK_IDX = np.arange(NID) % 3
OUTCOMES = ("sell1", "sell2", "buy1", "buy2", "none")  # axis order of the base tensor
MASK_POLICY = "side-disable-nine-ids-draft.1"
LIQ_RULE = "negative_cost_times_absolute_inventory"
DEALERS = ("dealer_0", "dealer_1")

# Same economics as docs/examples/step_example.json (arithmetic-only fixture values).
FIXTURE_CONFIG = {
    "contract_version": "1.0.0-draft.1",
    "approved_for_integration": False,
    "offsets": [1, 2, 3],
    "offset_units": "currency_per_asset_unit",
    "inventory_bounds": [-2, 2],
    "horizon": 3,
    "gamma": 0.95,
    "fee": 0.05,
    "inventory_penalty": 0.1,
    "liquidation_rule": LIQ_RULE,
    "liquidation_cost": 0.2,
    "mask_policy_version": MASK_POLICY,
}

# ILLUSTRATIVE fill parameters used only for worked examples. They are deliberately NOT
# the simulator truth in the A2 packet (intercept 0, sensitivity 0.5, arrival 0.8).
FILL = {
    "fill_intercept": 1.5,
    "fill_sensitivity": 1.5,
    "arrival_probability": 0.9,
    "buy_share": 0.5,
}


# ----------------------------------------------------------------------------- actions
def side_enabled(q):
    """(bid enabled, ask enabled) for own inventory q."""
    return q < 2, q > -2


def canon(q, a):
    """Canonical representative of id `a` at inventory q (disabled side index -> 0)."""
    if q == 2:
        return a % 3
    if q == -2:
        return 3 * (a // 3)
    return a


def canonical_ids(q):
    return sorted({canon(q, a) for a in range(NID)})


CANON = np.array([[canon(int(q), a) for a in range(NID)] for q in QS])  # [q, id]
IS_CANON = CANON == np.arange(NID)[None, :]  # [q, id]


# ----------------------------------------------------------------------------- scalar reference
def weights(q, a, off, fill):
    """(bid weight, ask weight) of a dealer at inventory q playing id a; 0 if disabled."""
    bid_on, ask_on = side_enabled(q)

    def w(d):
        return float(np.exp(fill["fill_intercept"] - fill["fill_sensitivity"] * d))

    return (w(off[a // 3]) if bid_on else 0.0), (w(off[a % 3]) if ask_on else 0.0)


def mnl(w1, w2):
    den = 1.0 + w1 + w2
    return w1 / den, w2 / den


def outcome_probs(q1, q2, a1, a2, cfg, fill):
    """The 5 mutually exclusive outcomes given BOTH actions (design doc Section 3)."""
    wb1, wa1 = weights(q1, a1, cfg["offsets"], fill)
    wb2, wa2 = weights(q2, a2, cfg["offsets"], fill)
    s1, s2 = mnl(wa1, wa2)  # customer BUY  -> dealers sell at their ask
    b1, b2 = mnl(wb1, wb2)  # customer SELL -> dealers buy at their bid
    p, rho = fill["arrival_probability"], fill["buy_share"]
    pr = {
        "sell1": p * rho * s1,
        "sell2": p * rho * s2,
        "buy1": p * (1 - rho) * b1,
        "buy2": p * (1 - rho) * b2,
    }
    pr["none"] = 1.0 - sum(pr.values())
    return pr


def realized_reward(q, a, qn, h, cfg, dS=0.0):
    """A2 reward for a dealer with inventory q, id a, post-execution inventory qn.

    reward = W_pre_liq - W_before - lam*qn^2 + L(qn); dS = realized price move.
    With dS = 0 this is the expected reward (E[dS] = 0).
    """
    off = cfg["offsets"]
    if qn == q - 1:
        edge = off[a % 3] - cfg["fee"]  # sold at ask
    elif qn == q + 1:
        edge = off[a // 3] - cfg["fee"]  # bought at bid
    else:
        edge = 0.0
    liq = -cfg["liquidation_cost"] * abs(qn) if h == 1 else 0.0
    return edge + qn * dS - cfg["inventory_penalty"] * qn**2 + liq


NEXT_DELTA = {
    "sell1": (-1, 0),
    "sell2": (0, -1),
    "buy1": (1, 0),
    "buy2": (0, 1),
    "none": (0, 0),
}


def marginal_transitions(q1, q2, a1, h, cfg, fill, pi=None):
    """P(q1', q2' | q1, q2, h, a1) after averaging over the rival's effective actions.

    pi: dict canonical rival id -> probability (default uniform over canonical ids).
    """
    A2 = canonical_ids(q2)
    pi = pi or {a: 1.0 / len(A2) for a in A2}
    out = {}
    for a2 in A2:
        for k, pr in outcome_probs(q1, q2, a1, a2, cfg, fill).items():
            if pr > 0.0:
                d1, d2 = NEXT_DELTA[k]
                out[(q1 + d1, q2 + d2)] = out.get((q1 + d1, q2 + d2), 0.0) + pi[a2] * pr
    return out


def backward_loop(cfg, fill, pi_opp=None):
    """pi_opp: array [H+1, 5, 5, 9] (mass on canonical ids) or None (uniform)."""
    H, g = cfg["horizon"], cfg["gamma"]
    V = [np.zeros((5, 5))]
    Q = {}
    for h in range(1, H + 1):
        Vh = np.zeros((5, 5))
        for q1 in QS:
            for q2 in QS:
                pi = None
                if pi_opp is not None:
                    pi = {a: pi_opp[h][q1 + 2, q2 + 2, a] for a in canonical_ids(q2)}
                best = -np.inf
                for a1 in range(NID):
                    T = marginal_transitions(q1, q2, a1, h, cfg, fill, pi)
                    assert abs(sum(T.values()) - 1.0) < 1e-12
                    imm = sum(
                        pr * realized_reward(q1, a1, n1, h, cfg)
                        for (n1, _), pr in T.items()
                    )
                    val = sum(
                        pr
                        * (
                            realized_reward(q1, a1, n1, h, cfg)
                            + g * V[h - 1][n1 + 2, n2 + 2]
                        )
                        for (n1, n2), pr in T.items()
                    )
                    Q[(h, q1, q2, a1)] = (val, imm)
                    best = max(best, val)
                Vh[q1 + 2, q2 + 2] = best
        V.append(Vh)
    return V, Q


# ----------------------------------------------------------------------------- vectorised planner
NEXT = np.zeros(
    (5, 5, 5, 2), int
)  # next-state index per outcome (clipped where prob == 0)
for _i in range(5):
    for _j in range(5):
        for _o, _k in enumerate(OUTCOMES):
            _d1, _d2 = NEXT_DELTA[_k]
            NEXT[_i, _j, _o] = (min(max(_i + _d1, 0), 4), min(max(_j + _d2, 0), 4))


def build_base(cfg, fill):
    """Base tensor T[q1, q2, a1, a2, o] over ALL nine ids (aliases give identical rows)."""
    w = np.exp(
        fill["fill_intercept"]
        - fill["fill_sensitivity"] * np.asarray(cfg["offsets"], float)
    )
    wb = w[BID_IDX][None, :] * (QS < 2)[:, None]  # [q, id]
    wa = w[ASK_IDX][None, :] * (QS > -2)[:, None]
    wa1, wa2 = wa[:, None, :, None], wa[None, :, None, :]
    wb1, wb2 = wb[:, None, :, None], wb[None, :, None, :]
    da, db = 1 + wa1 + wa2, 1 + wb1 + wb2
    one = np.ones((5, 5, NID, NID))
    p, rho = fill["arrival_probability"], fill["buy_share"]
    s1, s2 = p * rho * wa1 / da * one, p * rho * wa2 / da * one
    b1, b2 = p * (1 - rho) * wb1 / db * one, p * (1 - rho) * wb2 / db * one
    return np.stack([s1, s2, b1, b2, 1 - (s1 + s2 + b1 + b2)], -1)


def build_rewards(cfg):
    """R[terminal?, q1, a1, o]; terminal? = 1 only for h == 1 (liquidation inside r_1)."""
    R = np.zeros((2, 5, NID, 5))
    for t in (0, 1):
        for i, q in enumerate(QS):
            for a in range(NID):
                for o, k in enumerate(OUTCOMES):
                    R[t, i, a, o] = realized_reward(
                        int(q), a, int(q) + NEXT_DELTA[k][0], 1 if t else 2, cfg
                    )
    return R


def uniform_rival():
    """Uniform over canonical (effective) rival ids, indexed [q2, a2]."""
    return IS_CANON / IS_CANON.sum(1, keepdims=True)


def plan(cfg, fill, pi_opp=None, base=None):
    """Backward induction. Returns V[h,q1,q2], Q[h,q1,q2,id], greedy ids, last Pm."""
    H, g = cfg["horizon"], cfg["gamma"]
    base = build_base(cfg, fill) if base is None else base
    R = build_rewards(cfg)
    V = np.zeros((H + 1, 5, 5))
    Q = np.full((H + 1, 5, 5, NID), -np.inf)
    pol = np.zeros((H + 1, 5, 5), int)
    uni = np.broadcast_to(uniform_rival()[None], (5, 5, NID))
    alias = np.broadcast_to(CANON[:, None, :], (5, 5, NID))
    for h in range(1, H + 1):
        pi = pi_opp[h] if pi_opp is not None else uni
        Pm = np.einsum("ijl,ijklo->ijko", pi, base)  # sum over rival id
        Vn = V[h - 1][NEXT[..., 0], NEXT[..., 1]]  # [q1, q2, o]
        r = R[1 if h == 1 else 0]  # [q1, a1, o]
        q = np.einsum("ijko,ijko->ijk", Pm, r[:, None] + g * Vn[:, :, None, :])
        q = np.take_along_axis(q, alias, axis=2)  # aliases share one value exactly
        Q[h], V[h], pol[h] = q, q.max(-1), q.argmax(-1)
    return V, Q, pol, Pm


# ----------------------------------------------------------------------------- opponent estimator
class OpponentEstimator:
    """Smoothed pi_opp(a2 | q1, q2, h) over the rival's effective (canonical) ids."""

    def __init__(self, H, kappa=0.5, zeta=0.99):
        self.H, self.kappa, self.zeta = H, kappa, zeta
        self.N = np.zeros((H + 1, 5, 5, NID))

    def observe(self, q1, q2, h, a2):
        self.N[h, q1 + 2, q2 + 2, canon(q2, a2)] += 1.0

    def decay(self):
        self.N *= self.zeta

    def tensor(self):
        """pi[h, q1, q2, a2]; backs off (q1,q2,h) -> (q1,q2) -> q2 -> uniform."""
        k = IS_CANON.sum(1)  # effective actions per q2: 9 or 3
        tau = self.kappa * k
        p0 = IS_CANON / k[:, None]  # [q2, id]
        N2 = self.N.sum(0)  # [q1, q2, id]
        N1 = N2.sum(0)  # [q2, id]
        p1 = (N1 + tau[:, None] * p0) / (N1.sum(-1, keepdims=True) + tau[:, None])
        t2 = tau[None, :, None]
        p2 = (N2 + t2 * p1[None]) / (N2.sum(-1, keepdims=True) + t2)
        t3 = tau[None, None, :, None]
        return (self.N + t3 * p2[None]) / (self.N.sum(-1, keepdims=True) + t3)


# ----------------------------------------------------------------------------- fill-model fit
def fit_mnl(cells, prior, lam_reg):
    """MAP fit of (intercept, sensitivity) by damped Newton; returns (theta, converged).

    cells: list of (active_offsets, winner_position_or_None, count). The objective is
    strictly concave (MNL log-likelihood + Gaussian prior), so the maximiser is unique.
    """
    prior = np.asarray(prior, float)
    K = max(len(ds) for ds, _, _ in cells)
    d = np.zeros((len(cells), K))  # padded active offsets
    on = np.zeros((len(cells), K), bool)  # slot is an active dealer
    win = np.zeros((len(cells), K), bool)  # slot is the winner (all False = outside)
    cnt = np.array([c for _, _, c in cells], float)
    for r, (ds, y, _) in enumerate(cells):
        d[r, : len(ds)] = ds
        on[r, : len(ds)] = True
        if y is not None:
            win[r, y] = True

    def evaluate(th):
        a, b = th
        u = np.where(on, a - b * d, -np.inf)
        e = np.where(on, np.exp(np.where(on, u, 0.0)), 0.0)
        den = 1.0 + e.sum(1)
        p = e / den[:, None]
        # features x = (1, -d); m = sum_i p_i x_i; second moment sum_i p_i x_i x_i^T
        m1, m2 = p.sum(1), -(p * d).sum(1)
        s11, s12, s22 = p.sum(1), -(p * d).sum(1), (p * d * d).sum(1)
        w1, w2 = win.sum(1), -(win * d).sum(1)
        ll = -0.5 * lam_reg * float(np.sum((th - prior) ** 2))
        ll += float(np.sum(cnt * (np.where(win, a - b * d, 0.0).sum(1) - np.log(den))))
        g = -lam_reg * (th - prior) + np.array(
            [np.sum(cnt * (w1 - m1)), np.sum(cnt * (w2 - m2))]
        )
        hess = -lam_reg * np.eye(2) - np.array(
            [
                [np.sum(cnt * (s11 - m1 * m1)), np.sum(cnt * (s12 - m1 * m2))],
                [np.sum(cnt * (s12 - m1 * m2)), np.sum(cnt * (s22 - m2 * m2))],
            ]
        )
        return ll, g, hess

    th = prior.copy()
    ll, g, hess = evaluate(th)
    for _ in range(50):
        if np.max(np.abs(g)) < 1e-8:
            return th, True
        step = np.linalg.solve(hess, g)
        t = 1.0
        while t > 1e-8:
            cand = th - t * step
            ll2, g2, h2 = evaluate(cand)
            if np.isfinite(ll2) and ll2 >= ll - 1e-14:
                break
            t *= 0.5
        else:
            return th, bool(np.max(np.abs(g)) < 1e-5)
        improved = ll2 - ll
        th, ll, g, hess = cand, ll2, g2, h2
        if improved < 1e-13:  # no further progress at machine precision
            return th, bool(np.max(np.abs(g)) < 1e-5)
    return th, bool(np.max(np.abs(g)) < 1e-5)


# ----------------------------------------------------------------------------- agent (A2 API)
class PlannerAgent:
    """Model-based planner exposing the P1-A2 agent signatures."""

    def __init__(
        self,
        *,
        K_fit=25,
        N_min=20,
        lam_reg=1e-2,
        prior=None,
        kappa=0.5,
        zeta=0.99,
        beta_bounds=(0.05, 10.0),
        intercept_max=5.0,
        estimate_side_share=True,
        allow_unapproved_fixture=False,
    ):
        self.K_fit, self.N_min, self.lam_reg = K_fit, N_min, lam_reg
        self._prior_override = None if prior is None else tuple(prior)
        self.kappa, self.zeta = kappa, zeta
        self.beta_bounds, self.intercept_max = beta_bounds, intercept_max
        self.estimate_side_share = estimate_side_share
        self.allow_fixture = allow_unapproved_fixture

    # -- lifecycle ----------------------------------------------------------
    def reset(self, *, dealer_id, public_config, seed_bundle, mode, checkpoint=None):
        cfg = copy.deepcopy(public_config)
        self._check_config(cfg)
        if dealer_id not in DEALERS or mode not in ("training", "frozen_evaluation"):
            raise ValueError("bad dealer_id or mode")
        self.dealer_id = dealer_id
        self.rival_id = DEALERS[1] if dealer_id == DEALERS[0] else DEALERS[0]
        # Recompute on every reset. Only the public quote grid sets the default:
        # the dealer/outside odds halve from the narrowest to the widest quote.
        self.prior = self._prior_override
        if self.prior is None:
            offsets = cfg["offsets"]
            self.prior = (0.0, math.log(2) / (offsets[-1] - offsets[0]))
        if (
            len(self.prior) != 2
            or not all(math.isfinite(x) for x in self.prior)
            or self.prior[1] <= 0
        ):
            raise ValueError("expected a finite prior with positive sensitivity")
        self.cfg, self.mode = cfg, mode
        self._rng = np.random.default_rng(seed_bundle["greedy_tie_break"])
        self.est = OpponentEstimator(cfg["horizon"], self.kappa, self.zeta)
        self.cells = {}  # (m_ego, m_riv, d_ego, d_riv, y) -> count
        self.n_steps = self.n_arr = self.n_buy = self.t = 0
        self.theta, self.last_good = np.array(self.prior, float), None
        self.p_hat, self.rho_hat, self.fallback = 0.5, 0.5, True
        self.plan_version, self._dirty = 0, True
        if checkpoint is not None:
            self._load(checkpoint)

    def _check_config(self, cfg):
        need = [
            "offsets",
            "horizon",
            "gamma",
            "fee",
            "inventory_penalty",
            "liquidation_cost",
            "liquidation_rule",
            "mask_policy_version",
            "inventory_bounds",
            "approved_for_integration",
        ]
        miss = [k for k in need if cfg.get(k) is None]
        if miss:
            raise ValueError(f"missing public config: {miss}")
        if (
            set(cfg) != set(FIXTURE_CONFIG)
            or cfg["contract_version"] != FIXTURE_CONFIG["contract_version"]
        ):
            raise ValueError("expected only A2 public configuration fields and version")
        if type(cfg["approved_for_integration"]) is not bool:
            raise ValueError("approval must be a boolean")
        if not cfg["approved_for_integration"] and not self.allow_fixture:
            raise ValueError(
                "config not approved_for_integration (fixture review only)"
            )
        if (
            cfg["mask_policy_version"] != MASK_POLICY
            or cfg["liquidation_rule"] != LIQ_RULE
        ):
            raise ValueError("unsupported mask policy or liquidation rule")
        if cfg["offset_units"] != FIXTURE_CONFIG["offset_units"]:
            raise ValueError("unexpected quote units")
        if type(cfg["horizon"]) is not int or cfg["horizon"] < 1:
            raise ValueError("expected a positive integer horizon")
        if list(cfg["inventory_bounds"]) != [-2, 2] or len(cfg["offsets"]) != 3:
            raise ValueError("planner tensors assume bounds [-2, 2] and three offsets")
        offsets = cfg["offsets"]
        if (
            not all(type(x) in (int, float) and math.isfinite(x) for x in offsets)
            or not offsets[0] < offsets[1] < offsets[2]
        ):
            raise ValueError("offsets must be finite and strictly increasing")

    # -- acting -------------------------------------------------------------
    def act(self, observation):
        o = observation
        if o["dealer_id"] != self.dealer_id:
            raise ValueError("observation belongs to another dealer")
        q1, q2, h = (
            o["q_self_inventory"],
            o["q_opponent_inventory"],
            o["time_remaining"],
        )
        if any(type(x) is not int for x in (q1, q2, h)) or not (
            -2 <= q1 <= 2 and -2 <= q2 <= 2
        ):
            raise ValueError("invalid observation")
        legal = list(o["legal_action_ids"])
        if h < 1:
            raise RuntimeError("act() called at a terminal state")
        if (
            not legal
            or any(type(a) is not int or not 0 <= a < NID for a in legal)
            or legal != sorted(set(legal))
        ):
            raise ValueError("expected sorted, distinct legal action IDs in 0..8")
        if h > self.cfg["horizon"]:
            raise ValueError("time_remaining exceeds horizon")
        if self._dirty:
            self._replan()
        row = self.Q[h, q1 + 2, q2 + 2]
        best = max(row[a] for a in legal)
        ties = [a for a in legal if row[a] == best]  # exact ties only (aliases)
        return int(self._rng.choice(ties))

    def q_table(self):
        if self._dirty:
            self._replan()
        return self.Q

    def _replan(self):
        fill = {
            "fill_intercept": float(self.theta[0]),
            "fill_sensitivity": float(self.theta[1]),
            "arrival_probability": self.p_hat,
            "buy_share": self.rho_hat,
        }
        pi = self.est.tensor()
        self.V, self.Q, self.pol, _ = plan(self.cfg, fill, pi)
        self._dirty, self.plan_version = False, self.plan_version + 1

    # -- learning from the shared StepResult ---------------------------------
    def update(self, observation, action_id, result):
        if result.get("truncated", False):
            raise ValueError("truncation is unsupported by the A2 contract")
        if self.mode == "frozen_evaluation":
            return  # frozen evaluation must not update estimator parameters
        fb = result["feedback"]
        ss, me, rv = fb["shared_state"], self.dealer_id, self.rival_id
        arrived, side, winner = (
            fb["opportunity_occurred"],
            fb["order_side"],
            fb["outcome"],
        )
        if type(arrived) is not bool:
            raise ValueError("opportunity_occurred must be boolean")
        if arrived:
            if side not in ("buy", "sell") or winner not in (me, rv, "no_trade"):
                raise ValueError(
                    "an arrival requires a valid customer side and outcome"
                )
            active_side = "ask" if side == "buy" else "bid"
            if winner != "no_trade" and not fb["action_masks"][winner][active_side]:
                raise ValueError("winner was not active on the customer's side")
        elif side is not None or winner is not None:
            raise ValueError("no arrival requires null side and outcome")
        self.n_steps += 1
        # opponent counts: pre-step state, rival's realised id (always revealed)
        self.est.observe(
            ss["inventories"][me],
            ss["inventories"][rv],
            ss["time_remaining"],
            fb["joint_action"][rv],
        )
        if fb["opportunity_occurred"]:
            self.n_arr += 1
            buy = fb["order_side"] == "buy"
            self.n_buy += int(buy)
            side = "ask" if buy else "bid"
            m_e, m_r = fb["action_masks"][me][side], fb["action_masks"][rv][side]
            if m_e or m_r:  # outside rejections count; both-disabled do not
                d_e = fb["realized_quotes"][me][side + "_offset"] if m_e else 0
                d_r = fb["realized_quotes"][rv][side + "_offset"] if m_r else 0
                y = {me: 1, rv: 2, "no_trade": 0}[fb["outcome"]]
                key = (bool(m_e), bool(m_r), d_e, d_r, y)
                self.cells[key] = self.cells.get(key, 0) + 1
        self.t += 1
        if result["terminal"]:
            self.est.decay()  # forgetting at episode boundaries
        if self.t % self.K_fit == 0 or result["terminal"]:
            self._refit()

    def _cells_for_fit(self):
        out = []
        for (m_e, m_r, d_e, d_r, y), c in self.cells.items():
            deltas = ([d_e] if m_e else []) + ([d_r] if m_r else [])
            pos = None if y == 0 else (0 if y == 1 else len(deltas) - 1)
            out.append((tuple(deltas), pos, c))
        return out

    def _refit(self):
        self.p_hat = (self.n_arr + 1) / (self.n_steps + 2)
        if self.estimate_side_share:
            self.rho_hat = (self.n_buy + 1) / (self.n_arr + 2)
        cells = self._cells_for_fit()
        n_obs = sum(c for _, _, c in cells)
        offsets = {d for ds, _, _ in cells for d in ds}
        ok = n_obs >= self.N_min and len(offsets) > 1
        if ok:
            th, conv = fit_mnl(cells, self.prior, self.lam_reg)
            lo, hi = self.beta_bounds
            ok = conv and lo <= th[1] <= hi and abs(th[0]) <= self.intercept_max
        if ok:
            self.theta = self.last_good = th
            self.fallback = False
        elif self.last_good is not None:
            self.theta, self.fallback = self.last_good, True
        else:
            # p_hat and rho_hat keep their own Beta(1,1) estimates: arrivals and
            # sides are identified even when the choice model is not (P1-C3).
            self.theta, self.fallback = np.array(self.prior), True
        self._dirty = True

    # -- diagnostics / checkpoint ---------------------------------------------
    def get_diagnostics(self):
        return {
            "p_arr_hat": self.p_hat,
            "rho_hat": self.rho_hat,
            "fill_intercept_hat": float(self.theta[0]),
            "fill_sensitivity_hat": float(self.theta[1]),
            "fallback_active": self.fallback,
            "n_fit_obs": sum(self.cells.values()),
            "plan_version": self.plan_version,
            "min_opp_mass": float(self.est.N.sum(-1).min()),
        }

    def get_state(self):
        return copy.deepcopy(
            {
                k: getattr(self, k)
                for k in [
                    "est",
                    "cells",
                    "n_steps",
                    "n_arr",
                    "n_buy",
                    "t",
                    "theta",
                    "last_good",
                    "p_hat",
                    "rho_hat",
                    "fallback",
                ]
            }
        )

    def _load(self, ckpt):
        for k, v in copy.deepcopy(ckpt).items():
            setattr(self, k, v)
        self._dirty = True


# ----------------------------------------------------------------------------- synthetic feedback
def synth_feedback(rng, inv, actions, h, cfg, truth):
    """A2-style pre-trade feedback for tests (customer drawn from `truth`)."""
    off = cfg["offsets"]
    masks = {n: {"bid": inv[n] < 2, "ask": inv[n] > -2} for n in DEALERS}
    quotes = {}
    for n in DEALERS:
        b, a = off[actions[n] // 3], off[actions[n] % 3]
        quotes[n] = {
            "bid_offset": b,
            "ask_offset": a,
            "bid_price": 100 - b if masks[n]["bid"] else None,
            "ask_price": 100 + a if masks[n]["ask"] else None,
        }
    fb = {
        "step_t": cfg["horizon"] - h,
        "shared_state": {
            "inventories": dict(inv),
            "time_remaining": h,
            "reference_price": 100,
        },
        "joint_action": dict(actions),
        "action_masks": masks,
        "realized_quotes": quotes,
        "opportunity_occurred": False,
        "order_side": None,
        "outcome": None,
        "execution_price": None,
        "quantity": 0,
    }
    if rng.random() < truth["arrival_probability"]:
        buy = rng.random() < truth["buy_share"]
        side = "ask" if buy else "bid"
        act = [n for n in DEALERS if masks[n][side]]
        w = [
            np.exp(
                truth["fill_intercept"]
                - truth["fill_sensitivity"] * quotes[n][side + "_offset"]
            )
            for n in act
        ]
        pr = np.array([*w, 1.0]) / (1.0 + sum(w))
        k = int(rng.choice(len(pr), p=pr))
        fb["opportunity_occurred"], fb["order_side"] = True, "buy" if buy else "sell"
        fb["outcome"] = act[k] if k < len(act) else "no_trade"
        if k < len(act):
            fb["execution_price"], fb["quantity"] = quotes[act[k]][side + "_price"], 1
    return fb


# ----------------------------------------------------------------------------- self-test
def _close(x, y, tol=5e-5):
    assert abs(x - y) < tol, (x, y)


def _agent(ego="dealer_0", **kw):
    a = PlannerAgent(allow_unapproved_fixture=True, **kw)
    a.reset(
        dealer_id=ego,
        public_config=FIXTURE_CONFIG,
        seed_bundle={"greedy_tie_break": 7},
        mode="training",
    )
    return a


def test_probabilities_sum_to_one_and_masks():
    cfg, fill = FIXTURE_CONFIG, FILL
    base = build_base(cfg, fill)
    assert np.allclose(base.sum(-1), 1.0) and (base >= -1e-15).all()
    assert (base[..., 4] >= 1 - fill["arrival_probability"] - 1e-12).all()
    # both asks disabled only at (-2,-2): customer buys can never trade there
    assert base[0, 0, :, :, 0].max() == 0 and base[0, 0, :, :, 1].max() == 0
    # opposing boundaries leave one dealer available on each side (A2 section 4)
    assert base[4, 0, 0, 0, 1] == 0 and base[4, 0, 0, 0, 0] > 0  # q1=+2,q2=-2 sells
    assert base[4, 0, 0, 0, 3] > 0 and base[4, 0, 0, 0, 2] == 0  # rival buys only


def test_alias_ids_identical():
    cfg, fill = FIXTURE_CONFIG, FILL
    _V, Q, _, _ = plan(cfg, fill)
    for h in range(1, cfg["horizon"] + 1):
        for q1 in (-2, 2):
            for q2 in range(-2, 3):
                row = Q[h, q1 + 2, q2 + 2]
                for a in range(NID):
                    assert row[a] == row[canon(q1, a)]
    # alias transition rows are identical too
    T = marginal_transitions
    assert (
        T(2, 0, 1, 2, cfg, fill) == T(2, 0, 4, 2, cfg, fill) == T(2, 0, 7, 2, cfg, fill)
    )


def test_loop_equals_vectorised():
    cfg, fill = FIXTURE_CONFIG, FILL
    V, _, _, _ = plan(cfg, fill)
    Vl, _ = backward_loop(cfg, fill)
    assert max(abs(V[h] - Vl[h]).max() for h in range(1, 4)) < 1e-12
    rng = np.random.default_rng(0)
    pi = np.zeros((4, 5, 5, NID))
    for h in range(1, 4):
        for i in range(5):
            for j, q2 in enumerate(QS):
                ids = canonical_ids(int(q2))
                pi[h, i, j, ids] = rng.dirichlet(np.ones(len(ids)))
    V2, _, _, _ = plan(cfg, fill, pi_opp=pi)
    Vl2, _ = backward_loop(cfg, fill, pi_opp=pi)
    assert max(abs(V2[h] - Vl2[h]).max() for h in range(1, 4)) < 1e-12


def test_estimator():
    est = OpponentEstimator(3)
    pi = est.tensor()
    assert np.allclose(pi.sum(-1), 1.0) and (pi[..., :][:, :, 0, :][..., 0] > 0).all()
    assert np.allclose(pi[1, 2, 2], 1 / 9)  # cold start: uniform on 9 effective ids
    assert np.allclose(pi[1, 2, 4][[0, 1, 2]], 1 / 3) and pi[1, 2, 4][3:].sum() == 0
    for _ in range(40):
        est.observe(1, 0, 3, 8)
    pi = est.tensor()
    assert pi[3, 3, 2, 8] > 0.8  # finest cell concentrates
    assert pi[2, 3, 2, 8] > 1 / 9 + 0.05  # other h borrows via (q1,q2) back-off
    assert np.allclose(pi.sum(-1), 1.0) and (pi[:, :, 0, :][..., [0, 3, 6]] > 0).all()
    est.observe(0, -2, 1, 8)  # alias of canonical id 6 at q2=-2
    assert est.N[1, 2, 0, 6] == 1 and est.N[1, 2, 0, 8] == 0


def test_fit_recovery_and_fallback():
    truth = {
        "fill_intercept": 0.5,
        "fill_sensitivity": 1.2,
        "arrival_probability": 0.7,
        "buy_share": 0.5,
    }
    rng = np.random.default_rng(1)
    ag = _agent()
    inv, h = {"dealer_0": 0, "dealer_1": 0}, 3
    for step in range(6000):
        acts = {n: int(rng.integers(9)) for n in DEALERS}
        fb = synth_feedback(rng, inv, acts, h, FIXTURE_CONFIG, truth)
        ag.update(None, acts["dealer_0"], {"feedback": fb, "terminal": h == 1})
        h = 3 if h == 1 else h - 1
        inv = {n: int(rng.integers(-2, 3)) for n in DEALERS}
    d = ag.get_diagnostics()
    assert not d["fallback_active"]
    assert abs(d["fill_intercept_hat"] - 0.5) < 0.12
    assert abs(d["fill_sensitivity_hat"] - 1.2) < 0.12
    assert abs(d["p_arr_hat"] - 0.7) < 0.03
    # cold start / sparse data: prior and p=0.5, flagged as fallback
    cold = _agent()
    d0 = cold.get_diagnostics()
    assert d0["fallback_active"]
    _close(d0["fill_sensitivity_hat"], math.log(2) / 2, 1e-12)
    assert d0["p_arr_hat"] == 0.5 and cold.act(_obs(0, 0, 3, "dealer_0")) in range(9)
    for _ in range(6):  # fewer than N_min observations -> still prior
        fb = synth_feedback(rng, inv, {n: 0 for n in DEALERS}, 3, FIXTURE_CONFIG, truth)
        cold.update(None, 0, {"feedback": fb, "terminal": False})
    cold._refit()
    d1 = cold.get_diagnostics()
    assert d1["fallback_active"]
    _close(d1["fill_sensitivity_hat"], math.log(2) / 2, 1e-12)
    # arrival/side estimates survive a rejected cold-start fit (P1-C3 rule)
    assert d1["p_arr_hat"] == (cold.n_arr + 1) / (cold.n_steps + 2)
    assert d1["rho_hat"] == (cold.n_buy + 1) / (cold.n_arr + 2)


def test_doc_numbers():
    """Every number quoted in model_planner.md Sections 3-4."""
    cfg, fill = FIXTURE_CONFIG, FILL
    V, _Q, pol, _ = plan(cfg, fill)
    _, Ql = backward_loop(cfg, fill)
    # Section 3 trace: A2 packet example 1 (ego dealer_0 id 0 vs dealer_1 id 8 at (1, -2))
    tr = outcome_probs(1, -2, 0, 8, cfg, fill)
    for k, v in zip(OUTCOMES, (0.225, 0.0, 0.219535, 0.010930, 0.544535)):
        _close(tr[k], v, 5e-7)
    _close(sum(tr.values()), 1.0, 1e-12)
    # marginalisation over the rival's three effective ids (uniform at cold start)
    T0 = marginal_transitions(1, -2, 0, 2, cfg, fill)
    for ns, v in {
        (0, -2): 0.225,
        (1, -2): 0.515651,
        (1, -1): 0.068698,
        (2, -2): 0.190651,
    }.items():
        _close(T0[ns], v, 5e-7)
    # Example A: (q1, q2, h) = (1, -1, 1), packet example 2 state
    grid = [[Ql[(1, 1, -1, 3 * b + k)][0] for k in range(3)] for b in range(3)]
    ref = [
        [0.0241, -0.0691, -0.1612],
        [0.0318, -0.0614, -0.1535],
        [-0.0217, -0.1150, -0.2071],
    ]
    assert np.allclose(grid, ref, atol=5e-5) and pol[1][3, 1] == 3
    TA = marginal_transitions(1, -1, 3, 1, cfg, fill)
    for ns, v in {
        (0, -1): 0.190651,
        (1, -2): 0.068698,
        (1, -1): 0.579679,
        (1, 0): 0.096481,
        (2, -1): 0.064491,
    }.items():
        _close(TA[ns], v, 5e-7)
    # Example B: (1, -2, 2); V_1 layer values used for continuation
    for (n1, n2), v in {
        (0, -2): 0.2702,
        (1, -2): 0.0748,
        (1, -1): 0.0318,
        (2, -2): -0.4737,
    }.items():
        _close(V[1][n1 + 2, n2 + 2], v)
    (qt, it), (qd, idd) = Ql[(2, 1, -2, 0)], Ql[(2, 1, -2, 3)]
    _close(it, 0.2602)
    _close(qt, 0.2708)
    _close(idd, 0.2427)
    _close(qd, 0.3179)
    myopic = max(range(NID), key=lambda a: (round(Ql[(2, 1, -2, a)][1], 12), -a))
    assert (
        myopic == 0 and pol[2][3, 0] == 3
    )  # myopic tight/tight; DP wide bid, tight ask


def _obs(q1, q2, h, dealer):
    legal = list(range(NID)) if h > 0 else []
    return {
        "dealer_id": dealer,
        "q_self_inventory": q1,
        "q_opponent_inventory": q2,
        "time_remaining": h,
        "reference_price": 100,
        "side_mask": {"bid": h > 0 and q1 < 2, "ask": h > 0 and q1 > -2},
        "legal_action_ids": legal,
    }


def test_agent_api_contract():
    ag = _agent()
    a = ag.act(_obs(1, -2, 3, "dealer_0"))
    assert type(a) is int and 0 <= a < NID
    for bad in (
        lambda: ag.act(_obs(1, -2, 0, "dealer_0")),
        lambda: ag.act(_obs(1, -2, 3, "dealer_1")),
    ):
        try:
            bad()
        except (RuntimeError, ValueError):
            continue
        raise AssertionError("expected an error")
    unapproved = PlannerAgent()
    try:
        unapproved.reset(
            dealer_id="dealer_0",
            public_config=FIXTURE_CONFIG,
            seed_bundle={"greedy_tie_break": 1},
            mode="training",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("unapproved config must be refused outside fixtures")
    frozen = _agent()
    frozen.mode = "frozen_evaluation"
    frozen.update(None, 0, {"feedback": {}, "terminal": False})  # no-op, no crash


def check_packet(packet):
    cfg = packet["public_config"]
    for ex in packet["examples"]:
        fb, aft = ex["after"]["feedback"], ex["after"]
        dS = ex["audit_only"]["price_move"]
        for me in DEALERS:
            rv = DEALERS[1] if me == DEALERS[0] else DEALERS[0]
            pre = ex["before"][me]
            q, h = pre["q_self_inventory"], pre["time_remaining"]
            a = ex["joint_action"][me]
            out, buy = fb["outcome"], fb["order_side"] == "buy"
            qn = q - 1 if (out == me and buy) else q + 1 if out == me else q
            _close(realized_reward(q, a, qn, h, cfg, dS), aft["rewards"][me], 1e-10)
            # joint next inventory for B's key and for the planner's transition
            q2 = pre["q_opponent_inventory"]
            q2n = q2 - 1 if (out == rv and buy) else q2 + 1 if out == rv else q2
            nxt = ex["expected_b_views"][me]["next_state_key"]
            if aft["terminal"]:
                assert nxt == [0, 0, 0]  # liquidated; V_0 = 0 for every inventory
            else:
                assert nxt == [qn, q2n, h - 1]
            assert ex["expected_b_views"][me]["state_key"] == [q, q2, h]
    # agent ingests both packets: counts match the expected C view
    ag = _agent("dealer_0")
    ex1, ex2 = packet["examples"]
    ag.update(ex1["before"]["dealer_0"], 0, ex1["after"])
    assert ag.n_arr == 1 and ag.n_steps == 1
    assert ag.cells == {
        (True, True, 1, 3, 2): 1
    }  # rival (dealer_1) won at bid offset 3
    assert ag.est.N[3, 1 + 2, -2 + 2, 6] == 1  # id 8 at q=-2 -> canonical id 6
    ag.update(ex2["before"]["dealer_0"], 0, ex2["after"])
    assert ag.n_arr == 1 and ag.n_steps == 2  # no arrival: no likelihood cell
    assert sum(ag.cells.values()) == 1
    # terminal step: episode-boundary forgetting (zeta = 0.99) is applied once
    _close(ag.est.N[1, 1 + 2, -1 + 2, 8], 0.99, 1e-12)
    # same packets from dealer_1's seat
    ag1 = _agent("dealer_1")
    ag1.update(ex1["before"]["dealer_1"], 8, ex1["after"])
    assert ag1.cells == {(True, True, 3, 1, 1): 1}  # ego (dealer_1) won at offset 3


def _packet(argv):
    p = Path(argv[1]) if len(argv) > 1 else None
    p = p or Path(__file__).resolve().parents[2] / "docs/examples/step_example.json"
    return json.loads(p.read_text()) if p.exists() else None


def test_packet_if_available():
    pk = _packet(sys.argv[:1])
    if pk is not None:
        check_packet(pk)


def main():
    for name, fn in sorted(globals().items()):
        if (
            name.startswith("test_")
            and callable(fn)
            and name != "test_packet_if_available"
        ):
            fn()
    pk = _packet(sys.argv)
    if pk is None:
        print("A2 packet not found: pass its path as argv[1] to check it")
    else:
        check_packet(pk)
        print("A2 packet: rewards, next-state keys, C-view counts reproduced")
    for H in (3, 50):
        cfg = {**FIXTURE_CONFIG, "horizon": H}
        base = build_base(cfg, FILL)
        t0 = time.perf_counter()
        for _ in range(20):
            plan(cfg, FILL, base=base)
        print(f"plan(H={H}): {(time.perf_counter() - t0) / 20 * 1e3:.2f} ms")
    print("all checks passed")


if __name__ == "__main__":
    main()

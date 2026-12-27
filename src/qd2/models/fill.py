"""P3-C1 online fill estimator: masked multinomial logit fitted from fills and nonfills.

Reads only the shared A2 step feedback (``feedback`` in a StepResult or a runner log
row) and ``public_config``. It never reads ``simulator_private``, audit data, seeds
or benchmark values, and a test enforces that this module imports none of them.

Model (P1-C1/C3, approved family). When a customer arrives on a side, each dealer
whose side is enabled competes with weight ``exp(alpha - beta * offset)`` and the
outside option has weight 1. A disabled side has weight exactly 0.

    P(dealer d wins | arrival, side) = w_d / (1 + sum of enabled w)
    P(no_trade      | arrival, side) = 1   / (1 + sum of enabled w)

How each period enters (P1-C2 section 1.2):

* **no arrival**  -> arrival counter only (``p_hat``). Not a choice observation.
* **arrival, outside chosen (no_trade)** -> arrival and side counters, *and* a
  choice observation whose outcome is the outside option. Nonfills count.
* **arrival, a dealer fills** -> arrival and side counters and a choice observation.
* **arrival, both dealers disabled on that side** -> arrival and side counters only;
  the outcome was forced, so it carries no information about (alpha, beta).

Fit: penalized maximum likelihood (Gaussian prior toward a grid-derived prior),
damped Newton with backtracking. A fit is *accepted* only if it has enough
observations, at least two distinct active offsets, converged, is finite and is
inside the bounds. Otherwise the estimator keeps the last accepted fit (rung 2) or
the prior (rung 3) and records why. It never returns NaN and never falls back to
simulator truth.
"""

import copy
import math

import numpy as np

SIDES = {"buy": "ask", "sell": "bid"}  # a buying customer lifts asks
STATUS_REASONS = (
    "accepted",
    "too_few_observations",
    "one_active_offset",
    "not_converged",
    "non_finite",
    "out_of_bounds",
)


def grid_prior(offsets):
    """Prior from the public grid only: alpha 0, beta = log 2 / offset range."""
    lo, hi = min(offsets), max(offsets)
    if hi <= lo:
        raise ValueError("The offset grid needs at least two distinct offsets")
    return (0.0, math.log(2) / (hi - lo))


def choice_probabilities(theta, offsets, enabled):
    """Winner probabilities for active dealers and the outside option.

    ``offsets`` and ``enabled`` are equal-length sequences, one entry per dealer.
    Returns a list of per-dealer probabilities followed by the outside probability.
    """
    alpha, beta = theta
    weights = [
        math.exp(alpha - beta * d) if on else 0.0 for d, on in zip(offsets, enabled)
    ]
    total = 1.0 + sum(weights)
    return [w / total for w in weights] + [1.0 / total]


def fit_mnl(cells, prior, lam_reg, max_iter=50):
    """MAP fit of (alpha, beta). Returns a dict with theta, convergence and curvature.

    ``cells`` is a list of (active offsets, winner position or None, count). The
    penalized log-likelihood is strictly concave, so the maximizer is unique.
    """
    prior = np.asarray(prior, float)
    K = max(len(ds) for ds, _, _ in cells)
    d = np.zeros((len(cells), K))
    on = np.zeros((len(cells), K), bool)
    win = np.zeros((len(cells), K), bool)
    cnt = np.array([c for _, _, c in cells], float)
    for r, (ds, y, _) in enumerate(cells):
        d[r, : len(ds)] = ds
        on[r, : len(ds)] = True
        if y is not None:
            win[r, y] = True

    def evaluate(th):
        a, b = th
        u = np.where(on, a - b * d, 0.0)
        e = np.where(on, np.exp(u), 0.0)
        den = 1.0 + e.sum(1)
        p = e / den[:, None]
        m1, m2 = p.sum(1), -(p * d).sum(1)
        s11, s12, s22 = p.sum(1), -(p * d).sum(1), (p * d * d).sum(1)
        w1, w2 = win.sum(1), -(win * d).sum(1)
        ll = -0.5 * lam_reg * float(np.sum((th - prior) ** 2))
        ll += float(np.sum(cnt * (np.where(win, u, 0.0).sum(1) - np.log(den))))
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
    converged, iterations = False, 0
    for iterations in range(1, max_iter + 1):
        if np.max(np.abs(g)) < 1e-8:
            converged = True
            break
        step = np.linalg.solve(hess, g)
        t = 1.0
        while t > 1e-8:
            cand = th - t * step
            ll2, g2, h2 = evaluate(cand)
            if np.isfinite(ll2) and ll2 >= ll - 1e-14:
                break
            t *= 0.5
        else:
            break
        improved = ll2 - ll
        th, ll, g, hess = cand, ll2, g2, h2
        if improved < 1e-13:
            break
    grad = float(np.max(np.abs(g)))
    converged = converged or grad < 1e-5
    try:
        cov = np.linalg.inv(-hess)
        se = [float(math.sqrt(max(cov[0, 0], 0))), float(math.sqrt(max(cov[1, 1], 0)))]
    except np.linalg.LinAlgError:
        se = [math.inf, math.inf]
    return {
        "theta": th,
        "converged": bool(converged),
        "iterations": iterations,
        "max_abs_gradient": grad,
        "log_likelihood": ll,
        "approx_se": se,
    }


def extract(feedback, dealer_id):
    """Turn one A2 feedback packet into the estimator's view of that period.

    Returns a dict with ``arrived``, ``side`` and, when informative, ``choice`` =
    (active offsets in own-then-rival order, winner position or None). Raises on a
    malformed packet instead of guessing.
    """
    rival_id = next(d for d in feedback["action_masks"] if d != dealer_id)
    arrived = feedback["opportunity_occurred"]
    side, winner = feedback["order_side"], feedback["outcome"]
    if type(arrived) is not bool:
        raise ValueError("opportunity_occurred must be boolean")
    if not arrived:
        if side is not None or winner is not None:
            raise ValueError("No arrival requires null side and outcome")
        return {"arrived": False, "side": None, "choice": None}
    if side not in SIDES or winner not in (dealer_id, rival_id, "no_trade"):
        raise ValueError("An arrival requires a valid side and outcome")
    quote_side = SIDES[side]
    masks = feedback["action_masks"]
    if winner != "no_trade" and not masks[winner][quote_side]:
        raise ValueError("The winner was not active on the customer's side")
    active, order = [], []
    for d in (dealer_id, rival_id):
        if masks[d][quote_side]:
            active.append(feedback["realized_quotes"][d][quote_side + "_offset"])
            order.append(d)
    if not active:  # both disabled: outcome forced, no choice information
        return {"arrived": True, "side": side, "choice": None}
    position = None if winner == "no_trade" else order.index(winner)
    return {"arrived": True, "side": side, "choice": (tuple(active), position)}


class FillEstimator:
    """Online estimator of arrival, customer side and fill probabilities."""

    def __init__(
        self,
        public_config,
        dealer_id="dealer_0",
        *,
        lam_reg=0.01,
        N_min=20,
        beta_bounds=(0.05, 10.0),
        intercept_max=5.0,
        K_fit=25,
        estimate_side_share=True,
        prior=None,
    ):
        if "simulator_private" in public_config:
            raise ValueError("Pass public_config only, not the full envelope")
        if K_fit < 1 or N_min < 1 or lam_reg <= 0:
            raise ValueError("K_fit and N_min must be positive; lam_reg > 0")
        self.dealer_id = dealer_id
        self.offsets = list(public_config["offsets"])
        self.lam_reg, self.N_min, self.K_fit = lam_reg, N_min, K_fit
        self.beta_bounds = tuple(beta_bounds)
        self.intercept_max = intercept_max
        self.estimate_side_share = estimate_side_share
        self.prior = tuple(prior) if prior is not None else grid_prior(self.offsets)
        self.cells = {}  # (active offsets, winner position) -> count
        self.n_periods = self.n_arrivals = self.n_buys = 0
        self.n_forced = 0  # arrivals with both sides disabled
        self.decisions = 0
        self.theta = np.array(self.prior, float)
        self.last_accepted = None
        self.status = {
            "status": "prior",
            "reason": "no_fit_yet",
            "fallback_rung": 3,
            "theta_used": list(self.prior),
        }
        self.history = []

    # ------------------------------------------------------------------ data in
    def observe(self, feedback, terminal=False):
        """Record one period; refit every K_fit periods and at episode end.

        Returns the new fit status when a refit happened, else None.
        """
        view = extract(feedback, self.dealer_id)
        self.n_periods += 1
        if view["arrived"]:
            self.n_arrivals += 1
            self.n_buys += view["side"] == "buy"
            if view["choice"] is None:
                self.n_forced += 1
            else:
                self.cells[view["choice"]] = self.cells.get(view["choice"], 0) + 1
        self.decisions += 1
        if self.decisions % self.K_fit == 0 or terminal:
            return self.refit()
        return None

    # ------------------------------------------------------------------ fitting
    @property
    def p_arrival(self):
        return (self.n_arrivals + 1) / (self.n_periods + 2)

    @property
    def p_buy(self):
        if not self.estimate_side_share:
            return 0.5
        return (self.n_buys + 1) / (self.n_arrivals + 2)

    def fit_cells(self):
        return [(ds, y, c) for (ds, y), c in sorted(self.cells.items(), key=str)]

    def refit(self):
        cells = self.fit_cells()
        n_obs = sum(c for _, _, c in cells)
        offsets = sorted({d for ds, _, _ in cells for d in ds})
        record = {
            "decision": self.decisions,
            "n_fit_obs": n_obs,
            "distinct_active_offsets": offsets,
            "solver_run": False,
        }
        if n_obs < self.N_min:
            reason = "too_few_observations"
        elif len(offsets) < 2:
            reason = "one_active_offset"
        else:
            fit = fit_mnl(cells, self.prior, self.lam_reg)
            th = fit["theta"]
            record.update(
                solver_run=True,
                converged=fit["converged"],
                iterations=fit["iterations"],
                max_abs_gradient=fit["max_abs_gradient"],
                fitted_theta=[float(x) for x in th],
                approx_se=fit["approx_se"],
            )
            lo, hi = self.beta_bounds
            if not np.all(np.isfinite(th)):
                reason = "non_finite"
            elif not fit["converged"]:
                reason = "not_converged"
            elif not (lo <= th[1] <= hi and abs(th[0]) <= self.intercept_max):
                reason = "out_of_bounds"
            else:
                reason = "accepted"
        if reason == "accepted":
            self.theta = np.array(record["fitted_theta"])
            self.last_accepted = self.theta.copy()
            rung, status = 0, "accepted"
        elif self.last_accepted is not None:
            self.theta, rung, status = self.last_accepted.copy(), 2, "fallback"
        else:
            self.theta, rung, status = np.array(self.prior, float), 3, "fallback"
        record.update(
            status=status,
            reason=reason,
            fallback_rung=rung,
            theta_used=[float(x) for x in self.theta],
            p_arrival=self.p_arrival,
            p_buy=self.p_buy,
        )
        self.status = record
        self.history.append(record)
        return record

    # ------------------------------------------------------------------ data out
    def predict_choice(self, side, own, rival):
        """P(winner | arrival on ``side``). ``own``/``rival`` = (offset, enabled).

        Returns {"own", "rival", "no_trade"}; values are in [0, 1] and sum to 1.
        """
        if side not in SIDES:
            raise ValueError("side must be 'buy' or 'sell'")
        p = choice_probabilities(
            self.theta, (own[0], rival[0]), (bool(own[1]), bool(rival[1]))
        )
        return {"own": p[0], "rival": p[1], "no_trade": p[2]}

    def predict_period(self, own_quotes, rival_quotes, own_mask, rival_mask):
        """Full one-period outcome distribution, no arrival included.

        Quotes are dicts with ``bid_offset``/``ask_offset``; masks have ``bid``/``ask``.
        Keys: "no_arrival" and (side, winner) for side in buy/sell and winner in
        own/rival/no_trade. Sums to 1.
        """
        out = {"no_arrival": 1.0 - self.p_arrival}
        for side, p_side in (("buy", self.p_buy), ("sell", 1.0 - self.p_buy)):
            q = SIDES[side]
            choice = self.predict_choice(
                side,
                (own_quotes[q + "_offset"], own_mask[q]),
                (rival_quotes[q + "_offset"], rival_mask[q]),
            )
            for winner, p in choice.items():
                out[(side, winner)] = self.p_arrival * p_side * p
        return out

    def choice_log_loss(self, cells=None, theta=None):
        """Mean negative log-likelihood per choice observation (lower is better)."""
        cells = self.fit_cells() if cells is None else cells
        theta = self.theta if theta is None else theta
        total, n = 0.0, 0
        for ds, y, c in cells:
            p = choice_probabilities(theta, ds, [True] * len(ds))
            total -= c * math.log(p[-1] if y is None else p[y])
            n += c
        return total / n if n else math.nan

    def diagnostics(self):
        return {
            "dealer_id": self.dealer_id,
            "periods": self.n_periods,
            "arrivals": self.n_arrivals,
            "forced_arrivals": self.n_forced,
            "choice_observations": sum(self.cells.values()),
            "p_arrival": self.p_arrival,
            "p_buy": self.p_buy,
            "fill_intercept": float(self.theta[0]),
            "fill_sensitivity": float(self.theta[1]),
            **{k: self.status[k] for k in ("status", "reason", "fallback_rung")},
        }

    # ------------------------------------------------------------------ resume
    def snapshot(self):
        state = copy.deepcopy(self.__dict__)
        state["cells"] = [[list(k[0]), k[1], v] for k, v in self.cells.items()]
        state["theta"] = self.theta.tolist()
        state["last_accepted"] = (
            None if self.last_accepted is None else self.last_accepted.tolist()
        )
        return state

    def restore(self, state):
        state = copy.deepcopy(state)
        state["cells"] = {(tuple(k), y): v for k, y, v in state["cells"]}
        state["theta"] = np.array(state["theta"], float)
        if state["last_accepted"] is not None:
            state["last_accepted"] = np.array(state["last_accepted"], float)
        state["beta_bounds"] = tuple(state["beta_bounds"])
        state["prior"] = tuple(state["prior"])
        self.__dict__.update(state)

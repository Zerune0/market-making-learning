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
import json
import math

import numpy as np

SIDES = {"buy": "ask", "sell": "bid"}  # a buying customer lifts asks
STATUS_REASONS = (
    "accepted",
    "too_few_observations",
    "one_active_offset",
    "solver_error",
    "not_converged",
    "non_finite",
    "out_of_bounds",
)
CHECKPOINT_SCHEMA = "p3-c1-fill-estimator-v1"
SETTINGS = (
    "dealer_id",
    "offsets",
    "lam_reg",
    "N_min",
    "beta_bounds",
    "intercept_max",
    "K_fit",
    "estimate_side_share",
    "prior",
)


def _json_float(x):
    """A float for JSON, or None when it is NaN or infinite (strict JSON)."""
    x = float(x)
    return x if math.isfinite(x) else None


def _json_floats(values):
    return [_json_float(v) for v in values]


def _initial_status(prior):
    return {
        "status": "prior",
        "reason": "no_fit_yet",
        "fallback_rung": 3,
        "theta_used": list(prior),
    }


def _screen(n_obs, offsets, n_min):
    if n_obs < n_min:
        return "too_few_observations"
    if len(offsets) < 2:
        return "one_active_offset"
    return None


def _fit_reason(record, beta_bounds, intercept_max):
    if not record["fitted_theta_finite"]:
        return "non_finite"
    if not record["converged"]:
        return "not_converged"
    alpha, beta = record["fitted_theta"]
    lo, hi = beta_bounds
    if not (lo <= beta <= hi and abs(alpha) <= intercept_max):
        return "out_of_bounds"
    return "accepted"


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
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _newton(evaluate, th, max_iter)


def _newton(evaluate, th, max_iter):
    ll, g, hess = evaluate(th)
    converged, iterations = False, 0
    for iterations in range(1, max_iter + 1):
        if np.max(np.abs(g)) < 1e-8:
            converged = True
            break
        step = np.linalg.solve(hess, g)
        # The log-likelihood sums thousands of terms, so near the optimum a
        # Newton step's gain is below its rounding error. Accept steps that do
        # not lose more than that rounding error, and stop only when a step no
        # longer changes theta. (An absolute 1e-13 gain rule stopped at
        # gradients of 1e-5 to 4e-5 and made acceptance machine-dependent.)
        slack = 8 * np.finfo(float).eps * max(1.0, abs(ll))
        t = 1.0
        while t > 1e-8:
            cand = th - t * step
            ll2, g2, h2 = evaluate(cand)
            if np.isfinite(ll2) and ll2 >= ll - slack:
                break
            t *= 0.5
        else:
            break
        if np.array_equal(cand, th):
            break
        th, ll, g, hess = cand, ll2, g2, h2
    grad = float(np.max(np.abs(g)))
    converged = converged or grad < 1e-5
    try:
        cov = np.linalg.inv(-hess)
        se = [float(math.sqrt(max(cov[0, 0], 0))), float(math.sqrt(max(cov[1, 1], 0)))]
    except (np.linalg.LinAlgError, ValueError):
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
        self.status = _initial_status(self.prior)
        self.history = []
        self._rung_counts = {"0": 0, "2": 0, "3": 0}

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
        reason = _screen(n_obs, offsets, self.N_min)
        if reason is None:
            try:
                fit = fit_mnl(cells, self.prior, self.lam_reg)
            except (ArithmeticError, ValueError) as error:  # incl. LinAlgError
                fit = None
                record.update(solver_run=True, solver_error=repr(error))
                reason = "solver_error"
            if fit is not None:
                th = np.asarray(fit["theta"], float)
                finite = bool(np.all(np.isfinite(th)))
                record.update(
                    solver_run=True,
                    converged=bool(fit["converged"]),
                    iterations=int(fit["iterations"]),
                    max_abs_gradient=_json_float(fit["max_abs_gradient"]),
                    fitted_theta=_json_floats(th),
                    fitted_theta_finite=finite,
                    approx_se=_json_floats(fit["approx_se"]),
                )
                reason = _fit_reason(record, self.beta_bounds, self.intercept_max)
        if reason == "accepted":
            self.theta = np.array(record["fitted_theta"], float)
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
        self._rung_counts[str(rung)] += 1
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
        """Current data coverage and the result of the most recent refit."""
        n_obs = sum(self.cells.values())
        return {
            "dealer_id": self.dealer_id,
            "periods": self.n_periods,
            "arrivals": self.n_arrivals,
            "forced_arrivals": self.n_forced,
            "choice_observations": n_obs,
            "n_fit_obs": n_obs,
            "distinct_active_offsets": sorted({d for ds, _ in self.cells for d in ds}),
            "fit_reason": self.status["reason"],
            "fallback_active": self.status["fallback_rung"] != 0,
            "fallback_rung_counts": self._rung_counts.copy(),
            "p_arrival": self.p_arrival,
            "p_buy": self.p_buy,
            "fill_intercept": float(self.theta[0]),
            "fill_sensitivity": float(self.theta[1]),
            **{k: self.status[k] for k in ("status", "reason", "fallback_rung")},
        }

    # ------------------------------------------------------------------ resume
    def settings(self):
        """Settings a checkpoint must match exactly to be restored."""
        return {
            "dealer_id": self.dealer_id,
            "offsets": list(self.offsets),
            "lam_reg": self.lam_reg,
            "N_min": self.N_min,
            "beta_bounds": list(self.beta_bounds),
            "intercept_max": self.intercept_max,
            "K_fit": self.K_fit,
            "estimate_side_share": self.estimate_side_share,
            "prior": list(self.prior),
        }

    def snapshot(self):
        """Strict-JSON checkpoint (no NaN or infinity anywhere)."""
        state = {
            "schema": CHECKPOINT_SCHEMA,
            "settings": self.settings(),
            "counts": {
                "n_periods": self.n_periods,
                "n_arrivals": self.n_arrivals,
                "n_buys": self.n_buys,
                "n_forced": self.n_forced,
                "decisions": self.decisions,
            },
            "cells": [
                [list(k[0]), k[1], v] for k, v in sorted(self.cells.items(), key=str)
            ],
            "theta": [float(x) for x in self.theta],
            "last_accepted": None
            if self.last_accepted is None
            else [float(x) for x in self.last_accepted],
            "status": copy.deepcopy(self.status),
            "history": copy.deepcopy(self.history),
        }
        json.dumps(state, allow_nan=False)  # raises if anything is not strict JSON
        return state

    def restore(self, state):
        """Restore a snapshot after validating it; on failure nothing changes."""
        new = _validated(state, self.settings())
        for key, value in new.items():
            setattr(self, key, value)


def _fail(message):
    raise ValueError(f"Incompatible fill-estimator checkpoint: {message}")


def _number(x):
    return type(x) in (int, float) and -math.inf < x < math.inf


def _pair(value, *, nullable=False):
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(_number(x) or (nullable and x is None) for x in value)
    )


def _solver_reason(record, settings):
    """Validate the fields specific to each solver path without rerunning a fit."""
    reason = _screen(
        record["n_fit_obs"], record["distinct_active_offsets"], settings["N_min"]
    )
    should_run = reason is None
    if record.get("solver_run") is not should_run:
        _fail("history solver flag disagrees with screening")
    if reason is not None:
        return reason
    if "solver_error" in record:
        if not isinstance(record["solver_error"], str) or not record["solver_error"]:
            _fail("history solver error is invalid")
        return "solver_error"

    fitted = record.get("fitted_theta")
    gradient = record.get("max_abs_gradient")
    if not (
        _pair(fitted, nullable=True)
        and record.get("fitted_theta_finite") is (None not in fitted)
        and type(record.get("converged")) is bool
        and type(record.get("iterations")) is int
        and record["iterations"] >= 0
        and "max_abs_gradient" in record
        and (gradient is None or (_number(gradient) and gradient >= 0))
        and _pair(record.get("approx_se"), nullable=True)
    ):
        _fail("history solver diagnostics are invalid")
    return _fit_reason(record, settings["beta_bounds"], settings["intercept_max"])


def _validate_history(state, settings, cells):
    """Replay fit decisions, deriving counters from the v1 history on restore."""
    history = state.get("history")
    if not isinstance(history, list):
        _fail("history must be a list")
    prior = settings["prior"]
    expected = history[-1] if history else _initial_status(prior)
    # Strict comparison also distinguishes booleans from numeric 0 and 1.
    status = state.get("status")
    if not isinstance(status, dict) or json.dumps(status, sort_keys=True) != json.dumps(
        expected, sort_keys=True
    ):
        _fail("status disagrees with fit history")

    counters = {"0": 0, "2": 0, "3": 0}
    last = None
    periods = state["counts"]["decisions"]
    total = sum(cells.values())
    active = {d for ds, _ in cells for d in ds}
    prev_decision = prev_n = 0
    seen = set()
    for record in history:
        if not isinstance(record, dict):
            _fail("history record must be an object")
        decision = record.get("decision")
        n = record.get("n_fit_obs")
        offsets = record.get("distinct_active_offsets")
        if not (
            type(decision) is int
            and prev_decision <= decision <= periods
            and type(n) is int
            and prev_n <= n <= total
            and n - prev_n <= decision - prev_decision
            and total - n <= periods - decision
            and isinstance(offsets, list)
            and all(_number(d) for d in offsets)
            and offsets == sorted(set(offsets))
            and seen <= set(offsets) <= active
            and bool(offsets) == bool(n)
            and (n != total or set(offsets) == active)
        ):
            _fail("history observations disagree with counts or cells")
        prev_decision, prev_n, seen = decision, n, set(offsets)
        reason = _solver_reason(record, settings)
        if reason == "accepted":
            last = record["fitted_theta"]
            rung = 0
        else:
            rung = 2 if last is not None else 3
        if not (
            record.get("reason") == reason
            and record.get("status") == ("accepted" if rung == 0 else "fallback")
            and type(record.get("fallback_rung")) is int
            and record["fallback_rung"] == rung
            and _pair(record.get("theta_used"))
            and record["theta_used"] == (last or prior)
            and all(
                _number(record.get(k)) and 0 <= record[k] <= 1
                for k in ("p_arrival", "p_buy")
            )
        ):
            _fail("history fit status or fallback is inconsistent")
        counters[str(rung)] += 1

    if state["theta"] != (last or prior) or state["last_accepted"] != last:
        _fail("theta or last_accepted disagrees with history")
    return counters


def _validated(state, settings):
    """Check a checkpoint completely and return the attributes to set."""

    if not isinstance(state, dict) or state.get("schema") != CHECKPOINT_SCHEMA:
        _fail("unknown schema")
    try:
        json.dumps(state, allow_nan=False)
    except (TypeError, ValueError):
        _fail("not strict JSON")
    saved = state.get("settings", {})
    if not isinstance(saved, dict):
        _fail("settings must be an object")
    for key in SETTINGS:
        if saved.get(key) != settings[key]:
            _fail(f"{key} is {saved.get(key)!r}, expected {settings[key]!r}")

    counts = state.get("counts", {})
    names = ("n_periods", "n_arrivals", "n_buys", "n_forced", "decisions")
    if (
        not isinstance(counts, dict)
        or set(counts) != set(names)
        or any(type(counts[k]) is not int or counts[k] < 0 for k in names)
    ):
        _fail("counts must be five non-negative integers")
    if not (
        counts["n_buys"] <= counts["n_arrivals"] <= counts["n_periods"]
        and counts["n_forced"] <= counts["n_arrivals"]
        and counts["decisions"] == counts["n_periods"]
    ):
        _fail("counts are inconsistent")

    cells = {}
    grid = set(settings["offsets"])
    if not isinstance(state.get("cells"), list):
        _fail("cells must be a list")
    for item in state["cells"]:
        if not (isinstance(item, list) and len(item) == 3):
            _fail("malformed cell")
        ds, y, c = item
        if not (
            isinstance(ds, list)
            and 1 <= len(ds) <= 2
            and all(_number(d) and d in grid for d in ds)
            and (y is None or (type(y) is int and 0 <= y < len(ds)))
            and type(c) is int
            and c > 0
        ):
            _fail("cell outside the offset grid or with an invalid winner/count")
        key = (tuple(ds), y)
        if key in cells:
            _fail("duplicate cell")
        cells[key] = c
    if sum(cells.values()) != counts["n_arrivals"] - counts["n_forced"]:
        _fail("choice observations do not match the arrival counts")

    def parameters(value, name, allow_none=False):
        if value is None and allow_none:
            return None
        if not _pair(value):
            _fail(f"{name} must be two finite numbers")
        return np.array(value, float)

    theta = parameters(state.get("theta"), "theta")
    if "last_accepted" not in state:
        _fail("missing last_accepted")
    last = parameters(state.get("last_accepted"), "last_accepted", allow_none=True)
    lo, hi = settings["beta_bounds"]

    def in_bounds(th):
        return lo <= th[1] <= hi and abs(th[0]) <= settings["intercept_max"]

    if not (in_bounds(theta) or list(theta) == list(settings["prior"])):
        _fail("theta is neither the prior nor inside the fit bounds")
    if last is not None and not in_bounds(last):
        _fail("last_accepted is outside the fit bounds")
    counters = _validate_history(state, settings, cells)
    return {
        "cells": cells,
        "n_periods": counts["n_periods"],
        "n_arrivals": counts["n_arrivals"],
        "n_buys": counts["n_buys"],
        "n_forced": counts["n_forced"],
        "decisions": counts["decisions"],
        "theta": theta,
        "last_accepted": last,
        "status": copy.deepcopy(state["status"]),
        "history": copy.deepcopy(state["history"]),
        "_rung_counts": counters,
    }

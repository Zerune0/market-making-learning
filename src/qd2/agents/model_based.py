"""P3-C2 model-based learner: estimated fills + state-conditioned opponent model.

Everything this agent knows comes from ``public_config`` and the learner-facing
StepResult (A2), the same inputs as B's Q learner. It holds no simulator,
benchmark or private-parameter object.

Each decision state is ``(q_self, q_opp, time_remaining)``.

1. **Fills.** ``qd2.models.fill.FillEstimator`` (P3-C1) estimates the masked-MNL
   parameters (alpha, beta), the arrival rate p and the buy share rho from fills
   *and* nonfills, with the reviewed screening and fallback ladder.
2. **Opponent.** ``OpponentModel`` counts the rival's realized action, revealed
   after each step, at the *pre-trade* public state, by effective action (ids
   that differ only on a disabled side are one action). Sparse cells pool
   toward coarser ones: (q_self, q_opp, h) -> (q_self, q_opp) -> q_opp ->
   uniform over the rival's effective ids, each with prior strength
   ``kappa * |effective ids|``. Counts decay by ``zeta`` at each training
   episode end (P1-C2 section 2).
3. **Transitions.** For each own id, outcome and next-state probabilities are
   averaged over the rival's *predicted distribution* at that state, never its
   unseen current action. One customer fill moves at most one inventory.
4. **Values.** Finite-horizon backward induction with the public gamma and
   horizon, ``V_0 = 0``, and the reward at ``h = 1`` containing the single
   liquidation adjustment (P1-A3). No terminal value is added. The expected
   price move is assumed zero (P1-C3 section 8.1), so ``q' * E[dS]`` drops out.

Exploration matches B's ``QLearningAgent`` exactly (protocol.md): linear epsilon
in the per-dealer training decision index, the ``exploration_gate`` and
``exploratory_action`` streams, uniform among legal ids on the random branch,
uniform among exact maxima on the greedy branch. No exploration when frozen.

Caching: the value table is rebuilt only when its inputs change. The key is the
exact (alpha, beta, p, rho) used and a digest of the opponent tensor, so the
cache is never reused after the opponent model or fill estimate moves, whatever
the agent's own inventory does.
"""

import copy
import hashlib
import json
import math
from pathlib import Path
from random import Random

import numpy as np

from ..models.fill import FillEstimator
from .base import state_key
from .baselines import AgentRuntime

NID = 9
QS = np.arange(-2, 3)
BID_IDX = np.arange(NID) // 3
ASK_IDX = np.arange(NID) % 3
OUTCOMES = ("own_sells", "rival_sells", "own_buys", "rival_buys", "no_fill")
# Inventory change (own, rival) for each outcome. "own_sells": a buying customer
# lifts this dealer's ask, so own inventory falls by one.
NEXT_DELTA = ((-1, 0), (0, -1), (1, 0), (0, 1), (0, 0))
CHECKPOINT_SCHEMA = "p3-c2-model-based-v2"


def canon(q, a):
    """Effective id: at a bound the disabled side's index is irrelevant (-> 0)."""
    if q == 2:  # bid disabled
        return a % 3
    if q == -2:  # ask disabled
        return 3 * (a // 3)
    return a


CANON = np.array([[canon(int(q), a) for a in range(NID)] for q in QS])  # [q, id]
IS_CANON = CANON == np.arange(NID)[None, :]
NEXT = np.zeros((5, 5, 5, 2), int)  # next-state index per outcome
for _i in range(5):
    for _j in range(5):
        for _o, (_d1, _d2) in enumerate(NEXT_DELTA):
            # Clipping only touches outcomes whose probability is exactly 0.
            NEXT[_i, _j, _o] = (min(max(_i + _d1, 0), 4), min(max(_j + _d2, 0), 4))


def outcome_tensor(public_config, fill):
    """T[q1, q2, a1, a2, outcome] for every pair of the nine ids.

    ``fill`` has alpha, beta, p_arrival, p_buy. Disabled sides have weight 0,
    so an impossible inventory move always has probability 0.
    """
    offsets = np.asarray(public_config["offsets"], float)
    w = np.exp(fill["alpha"] - fill["beta"] * offsets)
    wb = w[BID_IDX][None, :] * (QS < 2)[:, None]  # [q, id]
    wa = w[ASK_IDX][None, :] * (QS > -2)[:, None]
    wa1, wa2 = wa[:, None, :, None], wa[None, :, None, :]
    wb1, wb2 = wb[:, None, :, None], wb[None, :, None, :]
    da, db = 1 + wa1 + wa2, 1 + wb1 + wb2
    one = np.ones((5, 5, NID, NID))
    p, rho = fill["p_arrival"], fill["p_buy"]
    s1, s2 = p * rho * wa1 / da * one, p * rho * wa2 / da * one
    b1, b2 = p * (1 - rho) * wb1 / db * one, p * (1 - rho) * wb2 / db * one
    return np.stack([s1, s2, b1, b2, 1 - (s1 + s2 + b1 + b2)], -1)


def reward_table(public_config):
    """R[last_step, q1, a1, outcome]: expected one-step reward for this dealer."""
    off, fee = public_config["offsets"], public_config["fee"]
    lam, c = public_config["inventory_penalty"], public_config["liquidation_cost"]
    R = np.zeros((2, 5, NID, 5))
    for last in (0, 1):
        for i, q in enumerate(QS):
            for a in range(NID):
                for o, (d1, _) in enumerate(NEXT_DELTA):
                    qn = int(q) + d1
                    edge = 0.0
                    if d1 == -1:
                        edge = off[a % 3] - fee  # sold at own ask
                    elif d1 == 1:
                        edge = off[a // 3] - fee  # bought at own bid
                    liq = -c * abs(qn) if last else 0.0
                    R[last, i, a, o] = edge - lam * qn**2 + liq
    return R


def marginal(T, pi):
    """Average outcomes over the rival's predicted ids: P[q1, q2, a1, outcome]."""
    return np.einsum("ijl,ijklo->ijko", pi, T)


def backward(public_config, fill, pi_opp):
    """Values from fitted transitions. pi_opp[h, q1, q2, a2] for h = 1..H.

    Returns V[h, q1, q2] and Q[h, q1, q2, a1] (index 0 = boundary, V_0 = 0).
    """
    H, g = public_config["horizon"], public_config["gamma"]
    T, R = outcome_tensor(public_config, fill), reward_table(public_config)
    V = np.zeros((H + 1, 5, 5))
    Q = np.zeros((H + 1, 5, 5, NID))
    alias = np.broadcast_to(CANON[:, None, :], (5, 5, NID))
    for h in range(1, H + 1):
        P = marginal(T, pi_opp[h])
        Vn = V[h - 1][NEXT[..., 0], NEXT[..., 1]]  # [q1, q2, outcome]
        r = R[1 if h == 1 else 0]  # liquidation only in the last step's reward
        q = np.einsum("ijko,ijko->ijk", P, r[:, None] + g * Vn[:, :, None, :])
        q = np.take_along_axis(q, alias, axis=2)  # aliases share one value exactly
        Q[h], V[h] = q, q.max(-1)
    return V, Q


class OpponentModel:
    """Smoothed pi(a_rival | q_self, q_opp, h) over the rival's effective ids."""

    def __init__(self, horizon, kappa=0.5, zeta=0.99):
        if not (kappa > 0 and 0 < zeta <= 1 and type(horizon) is int and horizon > 0):
            raise ValueError("Invalid opponent-model settings")
        self.horizon, self.kappa, self.zeta = horizon, kappa, zeta
        self.N = np.zeros((horizon + 1, 5, 5, NID))

    def observe(self, q_self, q_opp, h, rival_action):
        if not 1 <= h <= self.horizon:
            raise ValueError("time_remaining outside 1..horizon")
        self.N[h, q_self + 2, q_opp + 2, canon(q_opp, rival_action)] += 1.0

    def decay(self):
        self.N *= self.zeta

    def tensor(self, counts=None):
        """pi[h, q1, q2, a2] with back-off (q1,q2,h) -> (q1,q2) -> q2 -> uniform.

        ``counts`` defaults to the live counts; a saved copy rebuilds an old plan.
        """
        N = self.N if counts is None else np.asarray(counts, float)
        k = IS_CANON.sum(1)  # effective ids per rival inventory: 9 inside, 3 at bounds
        tau = self.kappa * k
        p0 = IS_CANON / k[:, None]  # [q2, id]
        N2 = N.sum(0)  # pooled over time: [q1, q2, id]
        N1 = N2.sum(0)  # pooled over own inventory: [q2, id]
        p1 = (N1 + tau[:, None] * p0) / (N1.sum(-1, keepdims=True) + tau[:, None])
        t2 = tau[None, :, None]
        p2 = (N2 + t2 * p1[None]) / (N2.sum(-1, keepdims=True) + t2)
        t3 = tau[None, None, :, None]
        return (N + t3 * p2[None]) / (N.sum(-1, keepdims=True) + t3)


def transition_rows(public_config, fill, pi_opp, h):
    """Per (q_self, q_opp, own id): next-state distribution and expected reward.

    Returns a list of dicts. Each row's probabilities sum to one; aliases of a
    disabled side give identical rows.
    """
    T, R = outcome_tensor(public_config, fill), reward_table(public_config)
    P = marginal(T, pi_opp[h])
    r = R[1 if h == 1 else 0]
    rows = []
    for i, q1 in enumerate(QS):
        for j, q2 in enumerate(QS):
            for a in range(NID):
                nxt = {}
                for o in range(5):
                    key = (int(QS[NEXT[i, j, o, 0]]), int(QS[NEXT[i, j, o, 1]]))
                    nxt[key] = nxt.get(key, 0.0) + float(P[i, j, a, o])
                rows.append(
                    {
                        "q_self": int(q1),
                        "q_opp": int(q2),
                        "time_remaining": h,
                        "action_id": a,
                        "next": {f"{k[0]},{k[1]}": v for k, v in sorted(nxt.items())},
                        "expected_reward": float(P[i, j, a] @ r[i, a]),
                        "mass": float(P[i, j, a].sum()),
                    }
                )
    return rows


ESTIMATOR_KEYS = frozenset(
    {"lam_reg", "N_min", "beta_bounds", "intercept_max", "estimate_side_share", "prior"}
)
FILL_KEYS = ("alpha", "beta", "p_arrival", "p_buy")
MODEL_KEYS = frozenset(
    {
        "schema",
        "settings",
        "public_config",
        "dealer_id",
        "decisions",
        "replans",
        "fills",
        "opponent_counts",
        "plan_inputs",
    }
)
SNAPSHOT_KEYS = frozenset({"dealer_id", "rng", "mode", "model"})
UPDATE_RECORD_KEYS = (
    "fit_status",
    "fit_reason",
    "fallback_active",
    "fallback_rung",
    "fill_intercept_hat",
    "fill_sensitivity_hat",
    "p_arr_hat",
    "rho_hat",
    "n_fit_obs",
    "distinct_active_offsets",
    "refit",
    "replanned",
    "plan_version",
    "plan_fill",
    "min_opp_mass",
)


def _plain(value):
    """The value as it reads back from strict JSON (tuples become lists)."""
    return json.loads(json.dumps(value, allow_nan=False))


def _finite_number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _checked_counts(counts, shape, what):
    if not isinstance(counts, list):
        raise ValueError(f"{what} must be a list")
    array = np.asarray(counts, float)
    if array.shape != shape or not np.all(np.isfinite(array) & (array >= 0)):
        raise ValueError(f"{what} have the wrong shape or values")
    return array


def _checked_fill(fill):
    if not isinstance(fill, dict) or tuple(fill) != FILL_KEYS:
        raise ValueError("Plan fill parameters must be alpha, beta, p_arrival, p_buy")
    if not all(_finite_number(fill[k]) for k in FILL_KEYS) or not all(
        0 <= fill[k] <= 1 for k in ("p_arrival", "p_buy")
    ):
        raise ValueError("Plan fill parameters must be finite probabilities/numbers")
    return {k: float(fill[k]) for k in FILL_KEYS}


class ModelBasedAgent(AgentRuntime):
    """Plans each decision from fitted fills and a state-conditioned opponent model."""

    def __init__(
        self,
        *,
        start,
        end,
        decay_decisions,
        kappa=0.5,
        zeta=0.99,
        K_fit=25,
        estimator=None,
        allow_unapproved_fixture=False,
    ):
        super().__init__(allow_unapproved_fixture=allow_unapproved_fixture)
        if (
            not all(_finite_number(x) for x in (start, end))
            or not 0 <= end <= start <= 1
            or type(decay_decisions) is not int
            or decay_decisions < 1
            or type(K_fit) is not int
            or K_fit < 1
        ):
            raise ValueError("Invalid epsilon schedule or refit interval")
        if not (_finite_number(kappa) and kappa > 0) or not (
            _finite_number(zeta) and 0 < zeta <= 1
        ):
            raise ValueError("kappa must be > 0 and zeta in (0, 1]")
        estimator = dict(estimator or {})
        unknown = set(estimator) - ESTIMATOR_KEYS
        if unknown:
            raise ValueError(f"Unknown estimator settings: {sorted(unknown)}")
        self.start, self.end, self.decay = start, end, decay_decisions
        self.kappa, self.zeta, self.K_fit = kappa, zeta, K_fit
        # Stored as JSON reads it back, so a saved model compares equal after a
        # round trip (a tuple such as beta_bounds would otherwise become a list).
        self.estimator_settings = _plain(estimator)

    @classmethod
    def from_config(cls, path=None, *, allow_draft=False, **schedule):
        """Agent with the planner settings of a P1-C3 config file (§9, §12 item 7)."""
        return cls(**load_planner_config(path, allow_draft=allow_draft), **schedule)

    def policy_settings(self):
        return _plain(
            dict(
                algorithm="model-based-v1",
                start=self.start,
                end=self.end,
                decay_decisions=self.decay,
                kappa=self.kappa,
                zeta=self.zeta,
                K_fit=self.K_fit,
                estimator=self.estimator_settings,
            )
        )

    # ------------------------------------------------------------------ lifecycle
    def reset(self, *, dealer_id, public_config, seed_bundle, mode, checkpoint=None):
        super().reset(
            dealer_id=dealer_id,
            public_config=public_config,
            seed_bundle=seed_bundle,
            mode=mode,
        )
        self._ready = False
        if (mode == "frozen_evaluation") != (checkpoint is not None):
            raise ValueError(
                "Frozen evaluation needs a saved model. Resume training via restore()."
            )
        self.rival_id = "dealer_1" if dealer_id == "dealer_0" else "dealer_0"
        self.fills = self._new_estimator()
        self.opponent = OpponentModel(public_config["horizon"], self.kappa, self.zeta)
        self.decisions = self.replans = 0
        self.last_epsilon = self.last_update = None
        self._key = self.V = self.Q = self._plan_inputs = None
        if checkpoint is not None:
            self._commit(self._validated(checkpoint))
        else:
            # First plan from the prior alone, before any decision, so its timing
            # never depends on whether the first action explores (P1-C3 §9).
            self._plan()
        self._ready = True

    def _new_estimator(self):
        return FillEstimator(
            self.public_config,
            self.dealer_id,
            K_fit=self.K_fit,
            **copy.deepcopy(self.estimator_settings),
        )

    # ------------------------------------------------------------------ acting
    def fill_parameters(self):
        f = self.fills
        return {
            "alpha": float(f.theta[0]),
            "beta": float(f.theta[1]),
            "p_arrival": float(f.p_arrival),
            "p_buy": float(f.p_buy),
        }

    def _solve(self, fill, counts):
        """Value tables and cache key for the given plan inputs (no state change)."""
        pi = self.opponent.tensor(counts)
        key = (
            tuple(fill.values()),
            hashlib.sha256(np.ascontiguousarray(pi).tobytes()).hexdigest(),
        )
        if key == self._key:
            return key, self.V, self.Q
        V, Q = backward(self.public_config, fill, pi)
        if not (np.all(np.isfinite(V)) and np.all(np.isfinite(Q))):
            raise ValueError("Plan has non-finite values")
        return key, V, Q

    def _plan(self):
        """Rebuild the plan from the live estimates if its inputs changed."""
        fill, counts = self.fill_parameters(), self.opponent.N.copy()
        key, V, Q = self._solve(fill, counts)
        if key != self._key:
            self._key, self.V, self.Q = key, V, Q
            self._plan_inputs = {"fill": fill, "opponent_counts": counts}
            self.replans += 1
        return self.Q

    def q_values(self, observation):
        q1, q2, h = state_key(observation)
        return [float(x) for x in self.Q[h, q1 + 2, q2 + 2]]

    def act(self, observation):
        ids = self._legal(observation)
        training = self.mode == "training"
        self.last_epsilon = 0.0
        if training:
            self.last_epsilon = (
                self.end
                if self.decisions >= self.decay
                else self.start
                + (self.end - self.start) * (self.decisions / self.decay)
            )
        self.last_exploration = (
            training and self._rngs["exploration_gate"].random() < self.last_epsilon
        )
        if self.last_exploration:
            return self._rngs["exploratory_action"].choice(ids)
        values = self.q_values(observation)
        best = max(values[a] for a in ids)
        return self._rngs["greedy_tie_break"].choice(
            [a for a in ids if values[a] == best]
        )

    # ------------------------------------------------------------------ learning
    def update(self, observation, action_id, result):
        super().update(observation, action_id, result)  # A2 checks, no audit data
        if self.mode == "frozen_evaluation":
            self.last_update = None
            return
        fb = result["feedback"]
        shared = fb["shared_state"]
        q1, q2, h = state_key(observation)
        if (
            shared["inventories"][self.dealer_id] != q1
            or shared["inventories"][self.rival_id] != q2
            or shared["time_remaining"] != h
        ):
            raise ValueError("Feedback state does not match the observation")
        self.opponent.observe(q1, q2, h, fb["joint_action"][self.rival_id])
        refit = self.fills.observe(fb, terminal=result["terminal"])
        self.decisions += 1
        if result["terminal"]:
            self.opponent.decay()
        version = self.replans
        if refit is not None or result["terminal"]:
            self._plan()  # replan only when the inputs were refreshed (P1-C2)
        self.last_update = self._update_record(refit is not None, version)

    def _update_record(self, refit, version_before):
        """Per-step record for B's runner log (P1-C3 ``diagnostics_logged``)."""
        d, status = self.fills.diagnostics(), self.fills.status
        return {
            "fit_status": status["status"],
            "fit_reason": status["reason"],
            "fallback_active": status["fallback_rung"] != 0,
            "fallback_rung": status["fallback_rung"],
            "fill_intercept_hat": float(self.fills.theta[0]),
            "fill_sensitivity_hat": float(self.fills.theta[1]),
            "p_arr_hat": float(self.fills.p_arrival),
            "rho_hat": float(self.fills.p_buy),
            "n_fit_obs": int(d["n_fit_obs"]),
            "distinct_active_offsets": [int(x) for x in d["distinct_active_offsets"]],
            "refit": bool(refit),
            "replanned": self.replans != version_before,
            "plan_version": self.replans,
            "plan_fill": dict(self._plan_inputs["fill"]),
            # Smallest raw count over (h, q_self, q_opp) cells (planner_reference).
            "min_opp_mass": float(self.opponent.N[1:].sum(-1).min()),
        }

    # ------------------------------------------------------------------ resume
    def model_state(self):
        """Learned state and the active plan's exact inputs; strict JSON."""
        state = {
            "schema": CHECKPOINT_SCHEMA,
            "settings": self.policy_settings(),
            "public_config": _plain(self.public_config),
            "dealer_id": self.dealer_id,
            "decisions": self.decisions,
            "replans": self.replans,
            "fills": self.fills.snapshot(),
            "opponent_counts": self.opponent.N.tolist(),
            "plan_inputs": {
                "fill": dict(self._plan_inputs["fill"]),
                "opponent_counts": self._plan_inputs["opponent_counts"].tolist(),
            },
        }
        json.dumps(state, allow_nan=False)
        return state

    def snapshot(self):
        return {**super().snapshot(), "mode": self.mode, "model": self.model_state()}

    def restore(self, state):
        """Validate the model, phase and every random stream before any change."""
        if not self._ready:
            raise RuntimeError("reset() required")
        try:
            if not isinstance(state, dict) or set(state) != SNAPSHOT_KEYS:
                raise ValueError("Checkpoint must hold dealer_id, rng, mode and model")
            if state["dealer_id"] != self.dealer_id:
                raise ValueError("Checkpoint dealer mismatch")
            if state["mode"] != self.mode:
                raise ValueError("Checkpoint phase mismatch")
            candidate = self._validated(state["model"])
            if self.mode == "frozen_evaluation" and _plain(state["model"]) != _plain(
                self.model_state()
            ):
                raise ValueError("Checkpoint differs from the frozen policy")
            if not isinstance(state["rng"], dict) or set(state["rng"]) != set(
                self._rngs
            ):
                raise ValueError("Checkpoint RNG bundle mismatch")
            rngs = {}
            for name, saved in state["rng"].items():
                version, words, gaussian = saved
                rngs[name] = Random()
                rngs[name].setstate((version, tuple(words), gaussian))
        except (KeyError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError("Invalid model checkpoint") from exc
        # Everything is validated: only now replace live state.
        self._commit(candidate)
        self._rngs = rngs
        self.last_epsilon = self.last_update = None
        self.last_exploration = False

    def _validated(self, model):
        """Check a saved model and rebuild its plan without touching live state."""
        try:
            if not isinstance(model, dict) or model.get("schema") != CHECKPOINT_SCHEMA:
                raise ValueError("Unknown model checkpoint")
            if set(model) != MODEL_KEYS:
                raise ValueError("Model checkpoint has missing or unknown keys")
            if model["dealer_id"] != self.dealer_id:
                raise ValueError("Checkpoint dealer mismatch")
            if _plain(model["settings"]) != self.policy_settings():
                raise ValueError("Checkpoint settings differ from this agent")
            if _plain(model["public_config"]) != _plain(self.public_config):
                raise ValueError("Checkpoint public configuration differs")
            shape = self.opponent.N.shape
            counts = _checked_counts(model["opponent_counts"], shape, "Opponent counts")
            decisions, replans = model["decisions"], model["replans"]
            if type(decisions) is not int or decisions < 0:
                raise ValueError("Invalid decision count")
            if type(replans) is not int or replans < 1:
                raise ValueError("Invalid plan count")
            fills = self._new_estimator()
            fills.restore(copy.deepcopy(model["fills"]))  # raises if incompatible
            if fills.decisions != decisions:
                raise ValueError("Fill estimator and agent disagree on decisions")
            plan = model["plan_inputs"]
            if not isinstance(plan, dict) or set(plan) != {"fill", "opponent_counts"}:
                raise ValueError("Plan inputs must hold fill and opponent_counts")
            fill = _checked_fill(plan["fill"])
            plan_counts = _checked_counts(
                plan["opponent_counts"], shape, "Plan opponent counts"
            )
            key, V, Q = self._solve(fill, plan_counts)
        except (KeyError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError("Invalid model checkpoint") from exc
        return {
            "fills": fills,
            "counts": counts,
            "decisions": decisions,
            "replans": replans,
            "plan": (key, V, Q, {"fill": fill, "opponent_counts": plan_counts}),
        }

    def _commit(self, candidate):
        self.fills, self.opponent.N = candidate["fills"], candidate["counts"]
        self.decisions, self.replans = candidate["decisions"], candidate["replans"]
        self._key, self.V, self.Q, self._plan_inputs = candidate["plan"]


# ---------------------------------------------------------------- config loader
DRAFT_CONFIG = Path(__file__).resolve().parents[3] / "configs/model_planner_draft.json"
_TEXT, _LIST = "text", "list"
# Every key the P1-C3 config may hold. Values are "apply" (passed to the agent),
# a fixed value this implementation uses (must match exactly), or a type for
# documentation-only fields. Any other key is refused (P1-C3 §12 item 7).
_CONFIG_SCHEMA = {
    "schema_version": 1,
    "issue": int,
    "config_id": _TEXT,
    "status": _TEXT,
    "approved_for_integration": bool,
    "documentation": _TEXT,
    "reads_only": _LIST,
    "never_reads": _LIST,
    "estimator": {
        "choice_model": "masked_mnl_with_outside_option",
        "parameters": ["fill_intercept", "fill_sensitivity"],
        "prior_rule": _TEXT,
        "prior_override": "apply",
        "lam_reg": "apply",
        "N_min": "apply",
        "min_distinct_active_offsets": 2,
        "beta_bounds": "apply",
        "intercept_max": "apply",
        "solver": {
            "method": "damped_newton_backtracking",
            "initial_point": "prior",
            "max_iterations": 50,
            "gradient_tolerance": 1e-08,
            "accept_gradient_tolerance": 1e-05,
            "min_step": 1e-08,
        },
        "arrival_probability": {"rule": "beta_1_1", "counts_every_period": True},
        "customer_buy_share": {"rule": "beta_1_1", "estimate_side_share": "apply"},
        "K_fit": "apply",
        "refit_at_episode_end": True,
        "fallback_ladder": ["accepted_fit", "last_accepted_fit", "prior"],
    },
    "opponent_model": {
        "conditioning": ["q_self_inventory", "q_opponent_inventory", "time_remaining"],
        "action_space": _TEXT,
        "backoff": ["(q1,q2,h)", "(q1,q2)", "q2", "uniform"],
        "kappa": "apply",
        "zeta": "apply",
        "forgetting": _TEXT,
        "count_every_training_step": True,
    },
    "planner": {
        "method": "finite_horizon_backward_induction",
        "boundary_value": "V_0 = 0",
        "horizon_source": "public_config.horizon",
        "replan_when": _TEXT,
        "alias_values": _TEXT,
    },
    "acting": {
        "greedy_tie_break": _TEXT,
        "exploration": _TEXT,
        "frozen_evaluation": _TEXT,
    },
    "diagnostics_logged": _LIST,
    "oracle_only_diagnostics": _LIST,
}


def _check_section(data, schema, where):
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be an object")
    unknown, missing = set(data) - set(schema), set(schema) - set(data)
    if unknown or missing:
        raise ValueError(
            f"{where}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}"
        )
    for key, rule in schema.items():
        value, at = data[key], f"{where}.{key}"
        if isinstance(rule, dict):
            _check_section(value, rule, at)
        elif rule == "apply":
            continue
        elif rule == _TEXT:
            if not isinstance(value, str):
                raise ValueError(f"{at} must be text")
        elif rule == _LIST:
            if not isinstance(value, list):
                raise ValueError(f"{at} must be a list")
        elif isinstance(rule, type):
            if type(value) is not rule:
                raise ValueError(f"{at} must be {rule.__name__}")
        elif type(value) is not type(rule) or value != rule:
            raise ValueError(f"{at} is {value!r}; this implementation uses {rule!r}")


def load_planner_config(path=None, *, allow_draft=False):
    """Agent settings from a P1-C3 planner config, refusing unknown keys.

    Returns keyword arguments for ``ModelBasedAgent`` (without the epsilon
    schedule). A config with ``approved_for_integration: false`` is refused
    unless ``allow_draft`` is set, because no draft authorizes a main run.
    """
    data = json.loads(Path(path or DRAFT_CONFIG).read_text(encoding="utf-8"))
    _check_section(data, _CONFIG_SCHEMA, "config")
    if not data["approved_for_integration"] and not allow_draft:
        raise ValueError(f"{data['config_id']} is a draft; pass allow_draft=True")
    missing = set(data["diagnostics_logged"]) - set(UPDATE_RECORD_KEYS)
    if missing:
        raise ValueError(f"Diagnostics not in the update record: {sorted(missing)}")
    est, opp = data["estimator"], data["opponent_model"]
    estimator = {
        "lam_reg": est["lam_reg"],
        "N_min": est["N_min"],
        "beta_bounds": est["beta_bounds"],
        "intercept_max": est["intercept_max"],
        "estimate_side_share": est["customer_buy_share"]["estimate_side_share"],
    }
    if est["prior_override"] is not None:
        estimator["prior"] = est["prior_override"]
    return {
        "kappa": opp["kappa"],
        "zeta": opp["zeta"],
        "K_fit": est["K_fit"],
        "estimator": estimator,
    }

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
CHECKPOINT_SCHEMA = "p3-c2-model-based-v1"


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

    def tensor(self):
        """pi[h, q1, q2, a2] with back-off (q1,q2,h) -> (q1,q2) -> q2 -> uniform."""
        k = IS_CANON.sum(1)  # effective ids per rival inventory: 9 inside, 3 at bounds
        tau = self.kappa * k
        p0 = IS_CANON / k[:, None]  # [q2, id]
        N2 = self.N.sum(0)  # pooled over time: [q1, q2, id]
        N1 = N2.sum(0)  # pooled over own inventory: [q2, id]
        p1 = (N1 + tau[:, None] * p0) / (N1.sum(-1, keepdims=True) + tau[:, None])
        t2 = tau[None, :, None]
        p2 = (N2 + t2 * p1[None]) / (N2.sum(-1, keepdims=True) + t2)
        t3 = tau[None, None, :, None]
        return (self.N + t3 * p2[None]) / (self.N.sum(-1, keepdims=True) + t3)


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
            not all(
                isinstance(x, (int, float)) and math.isfinite(x) for x in (start, end)
            )
            or not 0 <= end <= start <= 1
            or type(decay_decisions) is not int
            or decay_decisions < 1
            or type(K_fit) is not int
            or K_fit < 1
        ):
            raise ValueError("Invalid epsilon schedule or refit interval")
        self.start, self.end, self.decay = start, end, decay_decisions
        self.kappa, self.zeta, self.K_fit = kappa, zeta, K_fit
        self.estimator_settings = dict(estimator or {})

    def policy_settings(self):
        return dict(
            algorithm="model-based-v1",
            start=self.start,
            end=self.end,
            decay_decisions=self.decay,
            kappa=self.kappa,
            zeta=self.zeta,
            K_fit=self.K_fit,
            estimator=self.estimator_settings,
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
        self.fills = FillEstimator(
            public_config, dealer_id, K_fit=self.K_fit, **self.estimator_settings
        )
        self.opponent = OpponentModel(public_config["horizon"], self.kappa, self.zeta)
        self.decisions = 0
        self.last_epsilon = None
        self._key = self.V = self.Q = None
        self.replans = 0
        if checkpoint is not None:
            self._load_model(checkpoint)
        self._ready = True

    # ------------------------------------------------------------------ acting
    def fill_parameters(self):
        f = self.fills
        return {
            "alpha": float(f.theta[0]),
            "beta": float(f.theta[1]),
            "p_arrival": float(f.p_arrival),
            "p_buy": float(f.p_buy),
        }

    def _plan(self):
        fill = self.fill_parameters()
        pi = self.opponent.tensor()
        key = (
            tuple(fill.values()),
            hashlib.sha256(np.ascontiguousarray(pi).tobytes()).hexdigest(),
        )
        if key != self._key:
            self.V, self.Q = backward(self.public_config, fill, pi)
            self._key, self.replans = key, self.replans + 1
        return self.Q

    def q_values(self, observation):
        q1, q2, h = state_key(observation)
        if self.Q is None:
            self._plan()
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
        if self.Q is None:
            self._plan()
        values = self.q_values(observation)
        best = max(values[a] for a in ids)
        return self._rngs["greedy_tie_break"].choice(
            [a for a in ids if values[a] == best]
        )

    # ------------------------------------------------------------------ learning
    def update(self, observation, action_id, result):
        super().update(observation, action_id, result)  # A2 checks, no audit data
        if self.mode == "frozen_evaluation":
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
        if refit is not None or result["terminal"]:
            self._plan()  # replan only when the inputs were refreshed (P1-C2)

    # ------------------------------------------------------------------ resume
    def model_state(self):
        """Learned state only (for frozen evaluation); strict JSON."""
        state = {
            "schema": CHECKPOINT_SCHEMA,
            "settings": self.policy_settings(),
            "dealer_id": self.dealer_id,
            "decisions": self.decisions,
            "fills": self.fills.snapshot(),
            "opponent_counts": self.opponent.N.tolist(),
        }
        json.dumps(state, allow_nan=False)
        return state

    def snapshot(self):
        return {**super().snapshot(), "model": self.model_state()}

    def restore(self, state):
        if state.get("dealer_id") != self.dealer_id:
            raise ValueError("Checkpoint dealer mismatch")
        self._load_model(state["model"])  # validates before any change
        super().restore(state)

    def _load_model(self, model):
        if not isinstance(model, dict) or model.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("Unknown model checkpoint")
        if model.get("dealer_id") != self.dealer_id:
            raise ValueError("Checkpoint dealer mismatch")
        if model.get("settings") != self.policy_settings():
            raise ValueError("Checkpoint settings differ from this agent")
        counts = np.asarray(model.get("opponent_counts"), float)
        if counts.shape != self.opponent.N.shape or not np.all(
            np.isfinite(counts) & (counts >= 0)
        ):
            raise ValueError("Opponent counts have the wrong shape or values")
        decisions = model.get("decisions")
        if type(decisions) is not int or decisions < 0:
            raise ValueError("Invalid decision count")
        fills = FillEstimator(
            self.public_config,
            self.dealer_id,
            K_fit=self.K_fit,
            **self.estimator_settings,
        )
        fills.restore(copy.deepcopy(model["fills"]))  # raises if incompatible
        if fills.decisions != decisions:
            raise ValueError("Fill estimator and agent disagree on decisions")
        self.fills, self.opponent.N, self.decisions = fills, counts, decisions
        self._key = self.V = self.Q = None
        self._plan()

"""Reference implementation + self-test for docs/design/model_planner.md (P1-C2).

Two independent implementations of the same finite-horizon planner:
  * `backward_loop`  - scalar, transition-by-transition, easy to audit by hand.
  * `plan`           - vectorised NumPy tensors (the production layout).
Running this file asserts that they agree and that every number quoted in the
design doc (Sections 3-5) is reproduced.

Conventions (see doc Section 0):
  * canonical action id = 3*bid_idx + ask_idx, offsets DELTAS[idx] = idx + 1.
  * q = +2 -> bid disabled, legal ids {0,1,2}; q = -2 -> ask disabled, legal ids {0,3,6}.
  * state arrays are indexed [q1 + 2, q2 + 2]; time-to-go h = 1 is the last step.
"""

import time

import numpy as np

DELTAS = np.array([1.0, 2.0, 3.0])
QS = np.arange(-2, 3)
OUTCOMES = ("sell1", "sell2", "buy1", "buy2", "none")  # axis order of the base tensor

# Illustrative parameters used for every worked example in the doc.
PARAMS = {
    "al": 1.0,
    "be": 1.5,
    "p": 0.8,
    "rho": 0.5,
    "f": 0.05,
    "lam": 0.5,
    "c": 0.4,
    "g": 0.95,
}


# ----------------------------------------------------------------------------- actions
def legal_ids(q):
    if q == 2:
        return [0, 1, 2]
    if q == -2:
        return [0, 3, 6]
    return list(range(9))


def decode(q, aid):
    """canonical id -> (bid_idx | None, ask_idx | None)"""
    b, a = divmod(aid, 3)
    return (None if q == 2 else b, None if q == -2 else a)


LEGAL = np.zeros((5, 9), bool)
for _i, _q in enumerate(QS):
    LEGAL[_i, legal_ids(_q)] = True


# ----------------------------------------------------------------------------- scalar reference
def mnl(i1, i2, al, be):
    """Win probabilities of dealers 1 and 2 on one customer side (None = side disabled)."""
    w1 = np.exp(al - be * DELTAS[i1]) if i1 is not None else 0.0
    w2 = np.exp(al - be * DELTAS[i2]) if i2 is not None else 0.0
    den = 1.0 + w1 + w2
    return w1 / den, w2 / den


def outcome_probs(q1, q2, id1, id2, P=PARAMS):
    """The 5 mutually exclusive outcomes given BOTH actions (Section 3)."""
    b1, a1 = decode(q1, id1)
    b2, a2 = decode(q2, id2)
    s1, s2 = mnl(a1, a2, P["al"], P["be"])  # customer BUY  -> dealers sell at their ask
    r1, r2 = mnl(b1, b2, P["al"], P["be"])  # customer SELL -> dealers buy at their bid
    pr = {
        "sell1": P["p"] * P["rho"] * s1,
        "sell2": P["p"] * P["rho"] * s2,
        "buy1": P["p"] * (1 - P["rho"]) * r1,
        "buy2": P["p"] * (1 - P["rho"]) * r2,
    }
    pr["none"] = 1.0 - sum(pr.values())
    return pr


def expected_reward(q1, id1, qn, h, P=PARAMS):
    """r_bar_h(q1, a1, q1') with E[dS] = 0 already taken (Section 3)."""
    b1, a1 = decode(q1, id1)
    liq = (lambda q: -P["c"] * abs(q)) if h == 1 else (lambda q: 0.0)
    if qn == q1 - 1:
        return DELTAS[a1] - P["f"] - P["lam"] * qn**2 + liq(qn)
    if qn == q1 + 1:
        return DELTAS[b1] - P["f"] - P["lam"] * qn**2 + liq(qn)
    return -P["lam"] * q1**2 + liq(q1)


def marginal_transitions(q1, q2, id1, h, P=PARAMS, pi=None):
    """P(q1', q2' | q1, q2, h, a1) after averaging over rival actions. pi: dict id->prob."""
    A2 = legal_ids(q2)
    pi = pi or {a: 1.0 / len(A2) for a in A2}
    nxt = {
        "sell1": (q1 - 1, q2),
        "sell2": (q1, q2 - 1),
        "buy1": (q1 + 1, q2),
        "buy2": (q1, q2 + 1),
        "none": (q1, q2),
    }
    out = {}
    for a2 in A2:
        for k, pr in outcome_probs(q1, q2, id1, a2, P).items():
            if pr > 0.0:
                out[nxt[k]] = out.get(nxt[k], 0.0) + pi[a2] * pr
    return out


def backward_loop(H, P=PARAMS, pi_opp=None):
    """pi_opp: array [H+1, 5, 5, 9] or None (uniform over legal rival actions)."""
    V = [np.zeros((5, 5))]
    Q = {}
    for h in range(1, H + 1):
        Vh = np.zeros((5, 5))
        for q1 in QS:
            for q2 in QS:
                pi = None
                if pi_opp is not None:
                    pi = {a: pi_opp[h][q1 + 2, q2 + 2, a] for a in legal_ids(q2)}
                best = -np.inf
                for a1 in legal_ids(q1):
                    T = marginal_transitions(q1, q2, a1, h, P, pi)
                    assert abs(sum(T.values()) - 1.0) < 1e-12
                    imm = sum(
                        pr * expected_reward(q1, a1, n1, h, P)
                        for (n1, _), pr in T.items()
                    )
                    q = sum(
                        pr
                        * (
                            expected_reward(q1, a1, n1, h, P)
                            + P["g"] * V[h - 1][n1 + 2, n2 + 2]
                        )
                        for (n1, n2), pr in T.items()
                    )
                    Q[(h, q1, q2, a1)] = (q, imm)
                    best = max(best, q)
                Vh[q1 + 2, q2 + 2] = best
        V.append(Vh)
    return V, Q


# ----------------------------------------------------------------------------- vectorised planner
ASK_IDX, BID_IDX = np.arange(9) % 3, np.arange(9) // 3
NEXT = np.zeros(
    (5, 5, 5, 2), int
)  # next-state index per outcome (clipped where prob == 0)
for _i in range(5):
    for _j in range(5):
        for _o, (_d1, _d2) in enumerate([(-1, 0), (0, -1), (1, 0), (0, 1), (0, 0)]):
            NEXT[_i, _j, _o] = (min(max(_i + _d1, 0), 4), min(max(_j + _d2, 0), 4))


def build_base(P=PARAMS):
    """Base tensor T[q1, q2, a1, a2, o]; rows for illegal (a1, a2) are never read."""
    w = np.exp(P["al"] - P["be"] * DELTAS)
    wa = (
        w[ASK_IDX][None, :] * (QS > -2)[:, None]
    )  # [q, id] ask weight (0 if ask disabled)
    wb = w[BID_IDX][None, :] * (QS < 2)[:, None]
    wa1, wa2 = wa[:, None, :, None], wa[None, :, None, :]
    wb1, wb2 = wb[:, None, :, None], wb[None, :, None, :]
    da, db = 1 + wa1 + wa2, 1 + wb1 + wb2
    one = np.ones((5, 5, 9, 9))
    s1, s2 = P["p"] * P["rho"] * wa1 / da * one, P["p"] * P["rho"] * wa2 / da * one
    b1, b2 = (
        P["p"] * (1 - P["rho"]) * wb1 / db * one,
        P["p"] * (1 - P["rho"]) * wb2 / db * one,
    )
    return np.stack([s1, s2, b1, b2, 1 - (s1 + s2 + b1 + b2)], -1)


def build_rewards(P=PARAMS):
    """R[terminal?, q1, a1, o]; terminal? = 1 only for h == 1."""
    R = np.zeros((2, 5, 9, 5))
    for t in (0, 1):
        liq = (lambda q: -P["c"] * abs(q)) if t else (lambda q: 0.0)
        for i, q in enumerate(QS):
            for a in range(9):
                R[t, i, a, 0] = (
                    DELTAS[ASK_IDX[a]] - P["f"] - P["lam"] * (q - 1) ** 2 + liq(q - 1)
                )
                R[t, i, a, 2] = (
                    DELTAS[BID_IDX[a]] - P["f"] - P["lam"] * (q + 1) ** 2 + liq(q + 1)
                )
                R[t, i, a, (1, 3, 4)] = -P["lam"] * q**2 + liq(q)
    return R


def plan(H, P=PARAMS, pi_opp=None, base=None):
    """Backward induction. Returns V[h,q1,q2], Q[h,q1,q2,a1] (-inf if illegal), policy, last Pm."""
    base = build_base(P) if base is None else base
    R = build_rewards(P)
    V = np.zeros((H + 1, 5, 5))
    Q = np.full((H + 1, 5, 5, 9), -np.inf)
    pol = np.zeros((H + 1, 5, 5), int)
    uniform = LEGAL / LEGAL.sum(1, keepdims=True)  # [q2, a2]
    for h in range(1, H + 1):
        pi = (
            pi_opp[h]
            if pi_opp is not None
            else np.broadcast_to(uniform[None], (5, 5, 9))
        )
        Pm = np.einsum("ijl,ijklo->ijko", pi, base)  # sum over a2
        Vn = V[h - 1][NEXT[..., 0], NEXT[..., 1]]  # [q1, q2, o]
        r = R[1 if h == 1 else 0]  # [q1, a1, o]
        q = np.einsum("ijko,ijko->ijk", Pm, r[:, None] + P["g"] * Vn[:, :, None, :])
        q = np.where(LEGAL[:, None, :], q, -np.inf)
        Q[h], V[h], pol[h] = q, q.max(-1), q.argmax(-1)
    return V, Q, pol, Pm


# ----------------------------------------------------------------------------- self-test
def _close(x, y, tol=5e-5):
    assert abs(x - y) < tol, (x, y)


if __name__ == "__main__":
    P = PARAMS
    # --- Section 3 trace: (q1,q2)=(0,0); dealer 1 tight (id 0: d=1/1); rival (id 4: d=2/2)
    tr = outcome_probs(0, 0, 0, 4, P)
    for k, v in zip(OUTCOMES, (0.13928, 0.03108, 0.13928, 0.03108, 0.65928)):
        _close(tr[k], v, 5e-6)
    _close(sum(tr.values()), 1.0, 1e-12)
    # boundary trace: dealer 1 at q1=+2 quoting ask d=1 (id 0); rival interior (id 4)
    tb = outcome_probs(2, 0, 0, 4, P)
    _close(tb["buy1"], 0.0, 1e-12)
    _close(tb["buy2"], 0.04768, 5e-6)
    _close(tb["none"], 0.78196, 5e-6)
    _close(sum(tb.values()), 1.0, 1e-12)
    # marginalisation over a uniform rival
    _close(marginal_transitions(0, 0, 0, 2, P)[(-1, 0)], 0.1324)

    # --- loop vs vectorised, uniform and random opponent policy
    H = 5
    V, Q, pol, _ = plan(H, P)
    Vl, Ql = backward_loop(H, P)
    assert max(abs(V[h] - Vl[h]).max() for h in range(1, H + 1)) < 1e-12
    rng = np.random.default_rng(0)
    pi = np.zeros((H + 1, 5, 5, 9))
    for h in range(1, H + 1):
        for j, q2 in enumerate(QS):
            for i in range(5):
                ids = legal_ids(q2)
                pi[h, i, j, ids] = rng.dirichlet(np.ones(len(ids)))
    V2, _, _, _ = plan(H, P, pi_opp=pi)
    Vl2, _ = backward_loop(H, P, pi_opp=pi)
    assert max(abs(V2[h] - Vl2[h]).max() for h in range(1, H + 1)) < 1e-12
    base = build_base(P)
    legal2 = LEGAL[:, None, :, None] & LEGAL[None, :, None, :]
    assert np.allclose(base.sum(-1), 1.0) and (base[legal2] >= -1e-15).all()
    assert (base[legal2][:, 4] >= 1 - P["p"] - 1e-12).all()  # P_none >= 1 - p_arr

    # --- Example A: (q1,q2)=(1,0), h=1
    T = marginal_transitions(1, 0, 3, 1, P)  # id 3 = bid d=2, ask d=1
    for ns, pr in {
        (0, 0): 0.1324,
        (1, -1): 0.0494,
        (1, 0): 0.7141,
        (1, 1): 0.0641,
        (2, 0): 0.0400,
    }.items():
        _close(T[ns], pr)
    _close(Ql[(1, 1, 0, 3)][0], -0.6531)
    _close(V[1][3, 2], -0.6449)
    assert pol[1][3, 2] == 6  # id 6 = bid d=3, ask d=1
    _close(V[1][2, 2], 0.0841)
    _close(V[1][2, 0], 0.0921)

    # --- Example B: (0,0), h=2
    (qt, it), (qb, ib) = Ql[(2, 0, 0, 0)], Ql[(2, 0, 0, 4)]
    _close(it, 0.1191)
    _close(qt, 0.0157)
    _close((qt - it) / P["g"], -0.1089)
    _close(ib, 0.1161)
    _close(qb, 0.1405)
    _close((qb - ib) / P["g"], 0.0257)
    myopic = max(legal_ids(0), key=lambda a: Ql[(2, 0, 0, a)][1])
    assert myopic == 0 and pol[2][2, 2] == 4  # myopic: tight; DP: balanced

    # --- timing
    for HH in (3, 50):
        t0 = time.perf_counter()
        for _ in range(20):
            plan(HH, P, base=base)
        print(f"plan(H={HH}): {(time.perf_counter() - t0) / 20 * 1e3:.2f} ms")
    print("all doc numbers reproduced; loop == vectorised")

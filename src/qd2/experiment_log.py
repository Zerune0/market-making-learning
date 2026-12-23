"""Joint-period records and episode metrics under the A2 public contract."""

from math import fsum, isclose, isfinite

from .agents.base import DEALERS, state_key
from .scaffold import effective_action


def _mean(values):
    kept = [x for x in values if x is not None]
    return fsum(kept) / len(kept) if kept else None


def _spread(quotes):
    bids = [q["bid_price"] for q in quotes if q["bid_price"] is not None]
    asks = [q["ask_price"] for q in quotes if q["ask_price"] is not None]
    return min(asks) - max(bids) if asks and bids else None


def _market(feedback):
    side, winner = feedback["order_side"], feedback["outcome"]
    arrived = feedback["opportunity_occurred"]
    price = feedback["execution_price"]
    filled = winner in DEALERS
    if type(arrived) is not bool or (
        (
            arrived
            and (side not in ("buy", "sell") or winner not in (*DEALERS, "no_trade"))
        )
        or (not arrived and (side is not None or winner is not None))
        or type(feedback["quantity"]) is not int
        or feedback["quantity"] != int(filled)
        or (price is None) != (not filled)
    ):
        raise ValueError("Inconsistent arrival, side, outcome, quantity or price")
    quotes = feedback["realized_quotes"]
    if filled:
        key = "ask_price" if side == "buy" else "bid_price"
        if price != quotes[winner][key]:
            raise ValueError("Execution must match an enabled winning quote")
    reference = feedback["shared_state"]["reference_price"]
    return dict(
        quoted_spread=_spread(quotes.values()),
        executed_spread=2 * abs(price - reference) if filled else None,
    )


def transition(before, result, decisions, public):
    """Reconstruct economic profit independently of rewards, including on the last step."""
    fb = result["feedback"]
    market = _market(fb)
    terminal = result["terminal"]
    if result["truncated"] is not False or terminal is not (
        fb["shared_state"]["time_remaining"] == 1
    ):
        raise ValueError("Incomplete step or wrong horizon")
    if result["termination_reason"] != ("horizon" if terminal else None):
        raise ValueError("Invalid termination reason")
    records = {}
    for d in DEALERS:
        obs, after = before[d], result["observations"][d]
        state = state_key(obs)
        action = fb["joint_action"][d]
        fill = fb["outcome"] == d
        change = (1 if fb["order_side"] == "sell" else -1) if fill else 0
        q = state[0] + change
        if abs(q) > 2 or after["q_self_inventory"] != (0 if terminal else q):
            raise ValueError("Post-fill inventory or liquidation mismatch")
        fee = public["fee"] if fill else 0
        liquidation = -public["liquidation_cost"] * abs(q) if terminal else 0
        offset = (
            -change * (fb["execution_price"] - obs["reference_price"]) if fill else 0
        )
        profit = (
            offset
            - fee
            + q * (after["reference_price"] - obs["reference_price"])
            + liquidation
        )
        penalty = public["inventory_penalty"] * q**2
        reward = result["rewards"][d]
        if (
            type(reward) not in (int, float)
            or not isfinite(reward)
            or not isclose(reward, profit - penalty, rel_tol=0, abs_tol=1e-10)
        ):
            raise ValueError(f"Reward does not reconcile for {d}")
        records[d] = dict(
            state=state,
            legal_ids=obs["legal_action_ids"],
            action_id=action,
            effective_id=effective_action(state[0], action),
            next_state=state_key(after),
            next_legal_ids=after["legal_action_ids"],
            q_after_execution=q,
            fill=fill,
            fee=fee,
            penalty=penalty,
            liquidation=liquidation,
            profit=profit,
            reward=reward,
            quoted_spread=_spread([fb["realized_quotes"][d]]),
            **decisions[d],
        )
    return dict(
        step=fb["step_t"],
        terminal=terminal,
        termination_reason=result["termination_reason"],
        next_reference_price=result["observations"][DEALERS[0]]["reference_price"],
        feedback=fb,
        market=market,
        dealers=records,
    )


def summarize(rows, public):
    """Only complete trajectories get a summary. Market events count once."""
    horizon = public["horizon"]
    if len(rows) != horizon or any(
        r["step"] != i
        or r["terminal"] != (i == horizon - 1)
        or any(r[k] != rows[0][k] for k in ("run_id", "episode", "mode"))
        for i, r in enumerate(rows)
    ):
        raise ValueError("Expected one complete episode in step order")
    volume = sum(r["feedback"]["quantity"] for r in rows)
    arrivals = sum(r["feedback"]["opportunity_occurred"] for r in rows)
    spreads = [r["market"]["quoted_spread"] for r in rows]
    market = dict(
        arrivals=arrivals,
        outside=arrivals - volume,
        no_arrival=horizon - arrivals,
        volume=volume,
        volume_per_period=volume / horizon,
        no_trade_rate=(horizon - volume) / horizon,
        outside_rate=(arrivals - volume) / arrivals if arrivals else None,
        quoted_periods=sum(s is not None for s in spreads),
        quoted_spread=_mean(spreads),
        executed_spread=_mean(r["market"]["executed_spread"] for r in rows),
    )
    dealers = {}
    for d in DEALERS:
        steps = [r["dealers"][d] for r in rows]
        inventories = [s["q_after_execution"] for s in steps]
        quotes = [s["quoted_spread"] for s in steps]
        dealers[d] = dict(
            profit=fsum(s["profit"] for s in steps),
            reward_sum=fsum(s["reward"] for s in steps),
            discounted_return=fsum(
                public["gamma"] ** t * s["reward"] for t, s in enumerate(steps)
            ),
            fills=sum(s["fill"] for s in steps),
            mean_q2=_mean(q * q for q in inventories),
            boundary_occupancy=sum(abs(q) == 2 for q in inventories) / horizon,
            quoted_periods=sum(s is not None for s in quotes),
            quoted_spread=_mean(quotes),
            executed_spread=_mean(
                r["market"]["executed_spread"] for r in rows if r["dealers"][d]["fill"]
            ),
            unique_ids_by_state=len(
                {(tuple(s["state"]), s["action_id"]) for s in steps}
            ),
            unique_groups_by_state=len(
                {(tuple(s["state"]), s["effective_id"]) for s in steps}
            ),
        )
    return dict(periods=horizon, market=market, dealers=dealers)

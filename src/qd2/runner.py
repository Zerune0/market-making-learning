"""Two-dealer A2 rollout with separate replay and static diagnostic opt-ins."""

from collections import Counter
from copy import deepcopy
from math import isfinite

from .agents.base import DEALERS, state_key
from .benchmarks import simulator_projection
from .experiment_log import summarize, transition
from .seeds import fingerprint, seed_bundle

OBS_FIELDS = {
    "dealer_id",
    "q_self_inventory",
    "q_opponent_inventory",
    "time_remaining",
    "reference_price",
    "side_mask",
    "legal_action_ids",
}
RESULT_FIELDS = {
    "observations",
    "rewards",
    "terminal",
    "truncated",
    "termination_reason",
    "feedback",
}
FEEDBACK_FIELDS = {
    "step_t",
    "shared_state",
    "joint_action",
    "action_masks",
    "realized_quotes",
    "opportunity_occurred",
    "order_side",
    "outcome",
    "execution_price",
    "quantity",
}


def _check_observations(obs, remaining):
    if set(obs) != set(DEALERS):
        raise ValueError("Missing or unexpected dealer")
    for i, d in enumerate(DEALERS):
        own, other = obs[d], obs[DEALERS[1 - i]]
        q, rival, h = state_key(own)
        ids = list(range(9)) if remaining else []
        if (
            set(own) != OBS_FIELDS
            or own["dealer_id"] != d
            or h != remaining
            or rival != other["q_self_inventory"]
            or type(own["reference_price"]) not in (int, float)
            or not isfinite(own["reference_price"])
            or own["reference_price"] != other["reference_price"]
            or any(type(v) is not bool for v in own["side_mask"].values())
            or own["side_mask"] != {"bid": h > 0 and q < 2, "ask": h > 0 and q > -2}
            or own["legal_action_ids"] != ids
            or any(type(a) is not int for a in own["legal_action_ids"])
        ):
            raise ValueError("Invalid A2 observation or private information")


def _check_feedback(result, before, actions, step, public):
    if set(result) != RESULT_FIELDS or set(result["rewards"]) != set(DEALERS):
        raise ValueError("Expected learner-safe result and both rewards")
    fb = result["feedback"]
    shared = dict(
        inventories={d: before[d]["q_self_inventory"] for d in DEALERS},
        time_remaining=public["horizon"] - step,
        reference_price=before[DEALERS[0]]["reference_price"],
    )
    if (
        set(fb) != FEEDBACK_FIELDS
        or fb["step_t"] != step
        or fb["shared_state"] != shared
        or fb["joint_action"] != actions
        or any(type(v) is not int for v in fb["joint_action"].values())
        or fb["action_masks"] != {d: before[d]["side_mask"] for d in DEALERS}
        or set(fb["realized_quotes"]) != set(DEALERS)
    ):
        raise ValueError("Feedback does not match the joint decision")
    for d, action in actions.items():
        bid, ask = (public["offsets"][i] for i in divmod(action, 3))
        price, mask = before[d]["reference_price"], before[d]["side_mask"]
        if fb["realized_quotes"][d] != dict(
            bid_offset=bid,
            ask_offset=ask,
            bid_price=price - bid if mask["bid"] else None,
            ask_price=price + ask if mask["ask"] else None,
        ):
            raise ValueError("Quote inconsistent with submitted ID and side mask")


def run_episodes(
    env,
    agents,
    config,
    *,
    run_id,
    master_seed,
    episodes=1,
    fixture=False,
    journal=None,
    frozen=None,
    static_source=None,
    swap_of=None,
):
    """Keep run IDs distinct even when a seat swap shares a market draw tape."""
    public = config["public_config"]
    if type(episodes) is not int or episodes <= 0 or set(agents) != set(DEALERS):
        raise ValueError("Expected positive episode count and two agents")
    if agents[DEALERS[0]] is agents[DEALERS[1]]:
        raise ValueError("Use distinct agent instances")
    if type(fixture) is not bool:
        raise ValueError("Expected explicit boolean fixture option")
    if static_source is not None:
        if (
            fixture
            or static_source["execution_mode"] != "stochastic_candidate"
            or static_source["approved_for_integration"] is not True
            or fingerprint(config) != fingerprint(simulator_projection(static_source))
        ):
            raise ValueError(
                "Expected the exact static projection of an approved market"
            )
    elif fixture:
        if config["execution_mode"] != "deterministic_fixture_replay":
            raise ValueError("Fixture opt-in permits only deterministic replay")
    elif (
        config["execution_mode"] != "stochastic_candidate"
        or config["approved_for_integration"] is not True
        or public["approved_for_integration"] is not True
    ):
        raise ValueError("Integrated runs require approved settings")
    mode = "training" if frozen is None else "frozen_evaluation"
    phase = "fixture" if fixture and frozen is None else mode
    if frozen is not None and set(frozen) != set(DEALERS):
        raise ValueError("Both frozen policies must be specified")
    if swap_of is not None and (
        not isinstance(swap_of, str) or not swap_of or swap_of == run_id or fixture
    ):
        raise ValueError("A matched seat swap needs a distinct stochastic source ID")
    stream_id = swap_of or run_id
    owners = DEALERS if swap_of is None else DEALERS[::-1]
    for d, owner in zip(DEALERS, owners, strict=True):
        agents[d].reset(
            dealer_id=d,
            public_config=deepcopy(public),
            seed_bundle=seed_bundle(master_seed, stream_id, phase, owner),
            mode=mode,
            checkpoint=None if frozen is None else deepcopy(frozen[d]),
        )
    horizon = public["horizon"]
    visits = Counter()
    start_episode = offset = 0
    if journal is not None:
        state = journal.load(
            run_id=run_id,
            master_seed=master_seed,
            phase=phase,
            fixture=fixture,
            episodes=episodes,
            config_hash=fingerprint(config),
            frozen_hash=fingerprint(frozen),
            environment=type(env).__name__,
            agents={d: agents[d].policy_settings() for d in DEALERS},
            **({"swap_of": swap_of} if swap_of is not None else {}),
        )
        if state is not None:
            start_episode, offset = divmod(journal.count, horizon)
            visits.update({(d, tuple(key), a): n for d, key, a, n in state["visits"]})
            for d in DEALERS:
                agents[d].restore(state["agents"][d])

    def snapshot():
        return dict(
            environment=env.snapshot(),
            agents={d: agents[d].snapshot() for d in DEALERS},
            visits=[[d, key, a, n] for (d, key, a), n in sorted(visits.items())],
        )

    for episode in range(start_episode, episodes):
        seeds = seed_bundle(
            master_seed, stream_id, phase, "environment", episode=episode
        )
        before = deepcopy(env.reset(seed=seeds, config=deepcopy(config)))
        header = dict(run_id=run_id, mode=phase, episode=episode, is_fixture=fixture)
        rows = []
        if offset:
            before = deepcopy(env.restore(state["environment"]))
            rows = [r for r, _ in journal.history(start=episode * horizon)]
        _check_observations(before, horizon - offset)
        for step in range(offset, horizon):
            for d in DEALERS:
                if (
                    list(env.legal_actions(deepcopy(before[d])))
                    != before[d]["legal_action_ids"]
                ):
                    raise ValueError("Observation and environment masks disagree")
            actions = {d: agents[d].act(deepcopy(before[d])) for d in DEALERS}
            decisions = {}
            for d, action in actions.items():
                if (
                    type(action) is not int
                    or action not in before[d]["legal_action_ids"]
                ):
                    raise ValueError("Illegal action before joint step")
                key = (d, state_key(before[d]), action)
                decisions[d] = dict(
                    exploration_flag=agents[d].last_exploration,
                    epsilon=getattr(agents[d], "last_epsilon", None),
                    visit_count_before=visits[key],
                    visit_count_after=visits[key] + 1,
                    q_update=None,
                )
            result = deepcopy(env.step(actions.copy()))
            _check_feedback(result, before, actions, step, public)
            _check_observations(result["observations"], public["horizon"] - step - 1)
            row = transition(before, result, decisions, public)
            for d in DEALERS:
                agents[d].update(deepcopy(before[d]), actions[d], deepcopy(result))
                # Snapshot the post-step payload even if the agent reuses a dict.
                row["dealers"][d]["q_update"] = deepcopy(
                    getattr(agents[d], "last_update", None)
                )
                visits[d, state_key(before[d]), actions[d]] += 1
            rows.append({**header, **row})
            before = result["observations"]
            summary = (
                {**header, **summarize(rows, public)} if result["terminal"] else None
            )
            stop = journal is not None and journal.append(rows[-1], summary, snapshot)
            if summary is not None:
                yield rows, summary
            if stop:
                return
        offset = 0

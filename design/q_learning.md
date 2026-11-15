# Tabular Q-Learning Design

Status: Draft for Issue #12.

## 1.State

Before chossing its quote, the agent observes its own inventory,
the opponent's inventory, and the number of trading periods remaining.

We represent the state as (q_self_inventory, q_opponent_inventory, time_remaining).
- q_self_inventory: the agent's own inventory.
- q_opponent_inventory: the opponent's current net inventory.
- time_remaining: the number of trading periods remaining in the episode.

Time remaining is included because the best quoting action may change as the episode approaches its end.

We assume that the opponent's inventory is observable, but both market makers choose their quotes simultaneously.
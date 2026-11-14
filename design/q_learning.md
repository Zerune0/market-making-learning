# Tabular Q-Learning Design

Status: Draft for Issue #12.

## 1.State

Before chossing its quote, the agent observes its own inventory,
the opponent's inventory, and the number of trading periods remaining.

We represent the state as (q_self_inventory, q_opponent_inventory, time_remaining).
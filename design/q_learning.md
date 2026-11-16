# Tabular Q-Learning Design

Status: Draft for Issue #12.

## 1.State

Before chossing its quote, the agent observes its own inventory, the opponent's inventory, and the number of trading periods remaining.

We represent the state as (q_self_inventory, q_opponent_inventory, time_remaining).
- q_self_inventory: the agent's own inventory.
- q_opponent_inventory: the opponent's current net inventory.
- time_remaining: the number of trading periods remaining in the episode.

Time remaining is included because the best quoting action may change as the episode approaches its end.

We assume that the opponent's inventory is observable, but both market makers choose their quotes simultaneously.

The state doen not include the opponent's current quote because both agents choose their quotes simultaneously.

In the current draft, both inventory variables take values in {-2,-1,0,1,2}, subject to confirmation with A.

When time_remaining reaches 0, the episode terminates and no further quoting action is selected.

For example, the state (1,-2,3) means our inventory is +1, the opponent's inventory is -2, and three trading periods remain.

After each trading period, the state is updated using the realized inventory changes and the remaining time.

The state representation is a draft and must be validated against A's environment design.

## 2. Action

An action represents the market maker's quoting decisiin for one trading period.

A quoting action may specify both a bid and an ask, subject to confirmation with A.

The set of legal actions may depend on the agent's current inventory.

At the upper inventory limit (+2), the agent must prevent further inventory increases, with the exact action-masking rule to be confirmed with A.

At the lower inventory limit (-2), the agent must prevent further invemtory decreases, with the exact action-masking rule to be confirmed with A.
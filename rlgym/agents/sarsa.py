"""Phase 6 — SARSA (on-policy TD control).

The name is the data it learns from: (S, A, R, S', A').

Q-learning (off-policy) target:   r + gamma * max_a' Q(s', a')
SARSA      (on-policy)  target:   r + gamma * Q(s', a')   <- a' is the action we WILL take

That's the whole difference — one line. But it changes what gets learned:

  * Q-learning learns the value of the *greedy* policy, even while it's actually
    behaving epsilon-greedily. It assumes "from here on I'll act perfectly."
  * SARSA learns the value of the policy it's *actually following*, random
    exploration included. It knows "sometimes I stumble."

Near a cliff, Q-learning walks the edge (optimal if you never slip up) and keeps
falling off during training. SARSA learns that its own exploration makes the edge
dangerous and takes a safer path. See scripts/05_sarsa_vs_q.py.

We subclass QLearningAgent because everything else (Q-table, epsilon-greedy,
tie-breaking, decay) is identical — only the update rule changes.
"""
from __future__ import annotations

from .q_learning import QLearningAgent


class SarsaAgent(QLearningAgent):
    def update(self, s: int, a: int, r: float, s_next: int, terminated: bool,
               next_action: int | None = None) -> float:
        if terminated:
            future = 0.0
        else:
            if next_action is None:
                raise ValueError("SARSA needs next_action for non-terminal transitions")
            future = self.gamma * self.Q[s_next, next_action]
        td_error = (r + future) - self.Q[s, a]
        self.Q[s, a] += self.alpha * td_error
        return float(td_error)

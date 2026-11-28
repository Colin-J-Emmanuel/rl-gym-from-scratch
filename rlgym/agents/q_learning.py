"""Phase 4 — Tabular Q-learning (learning: we DON'T know the rules).

Q(s, a) = "how good is taking action a in state s, then acting well afterwards?"
We keep a table of these numbers and nudge them after every single step:

    target = r + gamma * max_a' Q(s', a')      (if not terminated)
    target = r                                  (if terminated: no future)
    Q(s,a) <- Q(s,a) + alpha * (target - Q(s,a))

`target - Q(s,a)` is the TD error: how surprised we were. alpha is how much we
trust one surprise.

Exploration vs exploitation: if the agent always picks its current best guess it
never discovers better paths. Epsilon-greedy = with probability epsilon act
randomly, otherwise greedily. We start epsilon high (explore a lot) and decay it
(exploit what we've learned).

Ties: a fresh Q-table is all zeros, so np.argmax would always pick action 0 and
the agent would bias toward UP. We break ties randomly instead.
"""
from __future__ import annotations

import numpy as np


class QLearningAgent:
    def __init__(self, n_states: int, n_actions: int, alpha: float = 0.1, gamma: float = 0.99,
                 epsilon: float = 1.0, epsilon_min: float = 0.05, epsilon_decay: float = 0.995,
                 seed: int | None = None):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= epsilon_min <= epsilon <= 1.0:
            raise ValueError("need 0 <= epsilon_min <= epsilon <= 1")
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((n_states, n_actions))

    def _argmax_random_tie(self, values: np.ndarray) -> int:
        best = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best))

    def act(self, obs: int, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self._argmax_random_tie(self.Q[obs])

    def update(self, s: int, a: int, r: float, s_next: int, terminated: bool,
               next_action: int | None = None) -> float:
        """One Q-learning step. Returns the TD error (handy for debugging).

        `next_action` is accepted so every agent shares one update signature, but
        Q-learning ignores it: it bootstraps from the BEST next action (max), not
        the one it will actually take. That's what "off-policy" means.
        """
        future = 0.0 if terminated else self.gamma * self.Q[s_next].max()
        td_error = (r + future) - self.Q[s, a]
        self.Q[s, a] += self.alpha * td_error
        return float(td_error)

    def end_episode(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def greedy_policy(self) -> np.ndarray:
        return self.Q.argmax(axis=1)

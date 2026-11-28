"""Phase 7 — Double Q-learning (fixing maximization bias).

The problem: Q-learning's target uses max_a' Q(s', a'). Each Q value is a noisy
estimate. The max of noisy estimates is biased UPWARD — if five actions are all
truly worth 0 but your estimates are [-0.3, 0.1, -0.2, 0.4, 0.0], max says 0.4.
Q-learning then trains toward that inflated number, and the inflation compounds
backward through the state space. You saw it in Phase 4: on the slippery map
Q-learning believed the start was worth ~2.2 when the truth is ~1.3.

The cause is using the SAME noisy numbers to (1) pick the best action and
(2) score it. Noise that makes an action look best also makes its score look high.

The fix (van Hasselt, 2010): keep two independent tables, QA and QB.
  * Flip a coin. Say heads -> update QA:
        a* = argmax_a QA(s', a)          # QA picks the action
        target = r + gamma * QB(s', a*)  # QB scores it (its noise is independent)
  * Tails -> same thing with the roles swapped.
Act epsilon-greedily on QA + QB, since both hold useful information.

Each table only sees half the updates, so it learns a bit slower — the price of
an unbiased estimate.
"""
from __future__ import annotations

import numpy as np

from .q_learning import QLearningAgent


class DoubleQLearningAgent(QLearningAgent):
    def __init__(self, n_states: int, n_actions: int, **kwargs):
        super().__init__(n_states, n_actions, **kwargs)
        self.QA = np.zeros((n_states, n_actions))
        self.QB = np.zeros((n_states, n_actions))
        # self.Q (used by act() and greedy_policy()) is kept as the average of both.

    def update(self, s: int, a: int, r: float, s_next: int, terminated: bool,
               next_action: int | None = None) -> float:
        if self.rng.random() < 0.5:
            learn, judge = self.QA, self.QB
        else:
            learn, judge = self.QB, self.QA

        if terminated:
            future = 0.0
        else:
            a_star = self._argmax_random_tie(learn[s_next])
            future = self.gamma * judge[s_next, a_star]

        td_error = (r + future) - learn[s, a]
        learn[s, a] += self.alpha * td_error
        self.Q[s] = (self.QA[s] + self.QB[s]) / 2  # only row s changed
        return float(td_error)

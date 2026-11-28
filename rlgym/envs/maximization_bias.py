"""Phase 7 — The maximization-bias MDP (Sutton & Barto, Example 6.7).

A tiny world built to trap Q-learning:

          RIGHT              LEFT                any action
    [end] <----- (A) ----------------> (B) -----------------> [end]
     r = 0              r = 0               r ~ Normal(-0.1, 1)

Going LEFT is strictly worse: its expected return is -0.1 versus 0 for RIGHT.
But B has many actions with noisy rewards, so some of them will *look* positive
by luck. Q-learning takes the max over B's estimates, concludes B is worth more
than 0, and prefers LEFT — the bias in action.

API note: Gymnasium-style envs have one fixed action space. The book gives A two
actions; here every state has `n_actions` actions, and in A the first half mean
RIGHT and the second half mean LEFT. Random exploration is therefore still a
50/50 coin flip in A, exactly as in the book.
"""
from __future__ import annotations

from ..core import Env
from ..spaces import Discrete

A, B, END = 0, 1, 2


class MaximizationBiasEnv(Env):
    def __init__(self, n_actions: int = 10, mean: float = -0.1, std: float = 1.0):
        super().__init__()
        if n_actions < 2 or n_actions % 2:
            raise ValueError("n_actions must be an even number >= 2")
        if std < 0:
            raise ValueError("std must be >= 0")
        self.mean, self.std = mean, std
        self.observation_space = Discrete(3)
        self.action_space = Discrete(n_actions)
        self.state = A
        # Model for value iteration. B's reward is random, but its EXPECTED value is
        # all the Bellman equation needs.
        half = n_actions // 2
        self.P = {
            A: {a: [(1.0, END if a < half else B, 0.0, a < half)] for a in range(n_actions)},
            B: {a: [(1.0, END, mean, True)] for a in range(n_actions)},
            END: {a: [(1.0, END, 0.0, True)] for a in range(n_actions)},
        }

    def is_left(self, action: int) -> bool:
        return action >= self.action_space.n // 2

    def _reset(self, options):
        self.state = A
        return A, {}

    def _step(self, action):
        if self.state == A:
            if self.is_left(action):
                self.state = B
                return B, 0.0, False, False, {"went_left": True}
            self.state = END
            return END, 0.0, True, False, {"went_left": False}
        # state B: every action ends the episode with a noisy reward
        reward = float(self.np_random.normal(self.mean, self.std))
        self.state = END
        return END, reward, True, False, {}

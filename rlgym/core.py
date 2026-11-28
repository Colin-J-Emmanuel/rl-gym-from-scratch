"""Phase 1b — The Env contract.

Every RL problem is the same loop:

    obs, info = env.reset(seed=...)
    while True:
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

This base class pins down that contract (it matches Gymnasium >= 0.26) and adds
the guard rails beginners trip over: stepping before reset, stepping after the
episode ended, and passing an invalid action. Those are *failure paths* and they
raise loudly instead of silently producing garbage data.

terminated vs truncated — the single most misunderstood API detail:
  * terminated: the MDP itself ended (reached goal / fell in pit). There is no
    future reward, so the value of the next state is 0.
  * truncated:  we cut the episode off (time limit). The world did NOT end; the
    next state still has value. Learning code must still bootstrap from it.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .spaces import Discrete


class EnvStateError(RuntimeError):
    """Raised when step() is called at a point in the episode where it's invalid."""


class Env(ABC):
    observation_space: Discrete
    action_space: Discrete

    def __init__(self) -> None:
        self.np_random = np.random.default_rng()
        self._needs_reset = True

    # --- public API -------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
            self.action_space.seed(seed)
        self._needs_reset = False
        return self._reset(options or {})

    def step(self, action):
        if self._needs_reset:
            raise EnvStateError(
                "step() called before reset() or after the episode ended. Call reset() first."
            )
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r} for {self.action_space}")
        obs, reward, terminated, truncated, info = self._step(int(action))
        if terminated or truncated:
            self._needs_reset = True
        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self) -> str:
        return ""

    # --- subclass hooks ---------------------------------------------------
    @abstractmethod
    def _reset(self, options: dict):
        ...

    @abstractmethod
    def _step(self, action: int):
        ...

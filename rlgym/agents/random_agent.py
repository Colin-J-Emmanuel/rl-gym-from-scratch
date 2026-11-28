"""Phase 2b — The baseline agent.

Always build the dumbest possible agent first. It proves the env loop works end to
end, and it gives you a number to beat. If your "smart" agent can't beat random,
something is broken.
"""
from __future__ import annotations

import numpy as np


class RandomAgent:
    def __init__(self, n_actions: int, seed: int | None = None):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs, greedy: bool = False) -> int:
        return int(self.rng.integers(self.n_actions))

    def update(self, *args, **kwargs) -> None:
        pass  # learns nothing, by design

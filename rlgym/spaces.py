"""Phase 1a — Spaces.

A *space* describes the set of valid observations or actions. Agents use it to
know "how many actions can I pick from?" and environments use it to reject
invalid input. We only need one kind for a grid world: a finite set {0..n-1}.

Why build this instead of using Gymnasium's? Because it's ~20 lines and it makes
the contract explicit. Our Discrete mirrors gymnasium.spaces.Discrete closely
enough that the same agent code works against both (see Phase 5).
"""
from __future__ import annotations

import numpy as np


class Discrete:
    def __init__(self, n: int):
        if not isinstance(n, (int, np.integer)) or n <= 0:
            raise ValueError(f"Discrete space needs a positive integer n, got {n!r}")
        self.n = int(n)
        self._rng = np.random.default_rng()

    def seed(self, seed: int | None) -> None:
        self._rng = np.random.default_rng(seed)

    def sample(self) -> int:
        return int(self._rng.integers(self.n))

    def contains(self, x) -> bool:
        # bool is a subclass of int in Python; reject it explicitly.
        if isinstance(x, bool):
            return False
        if isinstance(x, (int, np.integer)):
            return 0 <= int(x) < self.n
        return False

    def __repr__(self) -> str:
        return f"Discrete({self.n})"

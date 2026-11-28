"""Phase 8a — Experience replay buffer.

Why it exists: a neural net trained on consecutive steps sees highly correlated
data (step t looks almost exactly like step t+1). Gradient descent assumes roughly
independent samples, and correlated batches make it chase its own tail. So we
store transitions in a big ring buffer and train on RANDOM minibatches from it.
Bonus: each transition gets reused many times, which is far more sample-efficient.

Plain NumPy, no PyTorch, so it's testable on its own. Storage is preallocated
arrays (not a Python list of tuples) so sampling a batch is one fancy-index op.
"""
from __future__ import annotations

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, seed: int | None = None):
        if capacity <= 0 or obs_dim <= 0:
            raise ValueError("capacity and obs_dim must be positive")
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        # Store TERMINATED only, never truncated: a time limit isn't the end of the
        # world, so the target must still bootstrap (same lesson as Phase 1).
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action: int, reward: float, next_obs, terminated: bool) -> None:
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity  # ring: overwrite the oldest
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if batch_size > self.size:
            raise ValueError(f"cannot sample {batch_size} from a buffer holding {self.size}")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "terminated": self.terminated[idx],
        }

    def __len__(self) -> int:
        return self.size

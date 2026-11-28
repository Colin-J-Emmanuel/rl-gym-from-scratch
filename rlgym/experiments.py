"""Phase 7 — Reusable experiment: how often does an agent choose LEFT in the
maximization-bias MDP? Shared by scripts/06_double_q.py and the tests so both
measure exactly the same thing.
"""
from __future__ import annotations

import numpy as np

from .envs.maximization_bias import MaximizationBiasEnv


def left_rate_curve(agent_cls, runs: int = 1000, episodes: int = 300, n_actions: int = 10,
                    alpha: float = 0.1, epsilon: float = 0.1) -> np.ndarray:
    """Fraction of runs that chose LEFT from A, per episode (averaged over runs)."""
    left = np.zeros(episodes)
    for run in range(runs):
        env = MaximizationBiasEnv(n_actions=n_actions)
        env.reset(seed=run)
        agent = agent_cls(3, n_actions, alpha=alpha, gamma=1.0, epsilon=epsilon,
                          epsilon_min=epsilon, epsilon_decay=1.0, seed=run)
        for ep in range(episodes):
            obs, _ = env.reset()
            action = agent.act(obs)
            left[ep] += env.is_left(action)
            while True:
                nxt, reward, terminated, truncated, _ = env.step(action)
                nxt_action = None if terminated else agent.act(nxt)
                agent.update(obs, action, reward, nxt, terminated, nxt_action)
                if terminated or truncated:
                    break
                obs, action = nxt, nxt_action
    return left / runs

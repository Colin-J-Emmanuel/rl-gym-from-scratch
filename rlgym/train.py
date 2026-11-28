"""Phase 4b — Training and evaluation loops.

Kept separate from the agent on purpose: the loop is the same for every agent and
every env, so it shouldn't live inside either one.

Note the update call passes `terminated`, NOT `terminated or truncated`. A time
limit isn't the end of the world, so we still bootstrap from the next state.
"""
from __future__ import annotations

import numpy as np


def run_episode(env, agent, learn: bool = True, greedy: bool = False, seed: int | None = None):
    """One episode. The next action is chosen BEFORE the update so on-policy agents
    (SARSA) can learn from the action they will actually take. Off-policy agents
    (Q-learning) simply ignore `next_action`.
    """
    obs, _ = env.reset(seed=seed)
    action = agent.act(obs, greedy=greedy)
    total, steps = 0.0, 0
    while True:
        next_obs, reward, terminated, truncated, info = env.step(action)
        # No next action exists after a true terminal state; after truncation the
        # world goes on, so SARSA still needs a' to bootstrap from.
        next_action = None if terminated else agent.act(next_obs, greedy=greedy)
        if learn:
            agent.update(obs, action, reward, next_obs, terminated, next_action)
        total += reward
        steps += 1
        if terminated or truncated:
            # Prefer the env's own success flag; fall back to "ended with positive reward"
            # (works for FrozenLake, whose only positive reward is the goal).
            success = info.get("is_success", terminated and reward > 0)
            return total, steps, bool(success)
        obs, action = next_obs, next_action


def train(env, agent, episodes: int = 500, seed: int | None = 0, log_every: int = 0):
    returns = []
    for ep in range(episodes):
        # Seed only the first reset; later episodes continue the same RNG stream.
        total, _, _ = run_episode(env, agent, learn=True, seed=seed if ep == 0 else None)
        if hasattr(agent, "end_episode"):
            agent.end_episode()
        returns.append(total)
        if log_every and (ep + 1) % log_every == 0:
            recent = np.mean(returns[-log_every:])
            eps = getattr(agent, "epsilon", float("nan"))
            print(f"episode {ep + 1:5d} | avg return (last {log_every}) {recent:7.2f} | epsilon {eps:.3f}")
    return np.array(returns)


def evaluate(env, agent, episodes: int = 100, seed: int | None = 123):
    """Greedy rollouts with learning OFF. Returns (mean_return, success_rate)."""
    totals, wins = [], 0
    for ep in range(episodes):
        total, _, success = run_episode(env, agent, learn=False, greedy=True,
                                        seed=seed if ep == 0 else None)
        totals.append(total)
        wins += int(success)
    return float(np.mean(totals)), wins / episodes


def moving_average(x, window: int = 20) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")

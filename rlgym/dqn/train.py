"""Phase 8c — DQN training loop.

Step-based (not episode-based) because DQN's schedules (epsilon decay, target
sync, learning start) are all counted in env steps.

Best-checkpoint tracking: DQN on CartPole commonly reaches a perfect score and
then partly un-learns it ("catastrophic forgetting": once the buffer is full of
good episodes, the net stops seeing the failures that taught it what to avoid).
We saw this in every configuration we tried. The standard practical answer is
the same one Stable-Baselines3's EvalCallback uses: evaluate the greedy policy
periodically on a separate env and keep the best weights.
"""
from __future__ import annotations

import numpy as np


def evaluate_dqn(env, agent, episodes: int = 20, seed: int = 1_000) -> float:
    totals = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            obs, r, terminated, truncated, _ = env.step(agent.act(obs, greedy=True))
            total += r
            done = terminated or truncated
        totals.append(total)
    return float(np.mean(totals))


def train_dqn(env, agent, total_steps: int, seed: int | None = 0, log_every: int = 0,
              eval_env=None, eval_every: int = 0, eval_episodes: int = 10, keep_best: bool = True):
    """Returns a dict with per-episode training returns, losses, the eval history
    [(step, score)], and the best eval score. If keep_best, the agent ends holding
    the best weights seen, not the last ones."""
    if eval_every and eval_env is None:
        raise ValueError("eval_every needs an eval_env (use a separate env instance)")
    obs, _ = env.reset(seed=seed)
    ep_return, returns, losses, evals = 0.0, [], [], []
    best_score, best_state = -np.inf, None
    for t in range(1, total_steps + 1):
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        loss = agent.step(obs, action, reward, next_obs, terminated)
        if loss is not None:
            losses.append(loss)
        ep_return += reward
        obs = next_obs
        if terminated or truncated:
            returns.append(ep_return)
            ep_return = 0.0
            obs, _ = env.reset()

        if eval_every and t % eval_every == 0:
            score = evaluate_dqn(eval_env, agent, episodes=eval_episodes)
            evals.append((t, score))
            if score > best_score:
                best_score, best_state = score, agent.state()
        if log_every and t % log_every == 0 and returns:
            last_eval = f" | eval {evals[-1][1]:5.1f}" if evals else ""
            print(f"step {t:6d} | episodes {len(returns):4d} | train avg (last 20) "
                  f"{np.mean(returns[-20:]):6.1f} | epsilon {agent.epsilon:.2f}{last_eval}")

    if keep_best and best_state is not None:
        agent.restore(best_state)
    return {"returns": np.array(returns), "losses": np.array(losses),
            "evals": evals, "best_score": best_score}

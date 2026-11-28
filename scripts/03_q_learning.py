"""Phase 4: learn the same policy from experience alone, then check it against value iteration."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rlgym.agents import QLearningAgent, value_iteration
from rlgym.envs import GridWorld
from rlgym.train import evaluate, moving_average, train

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=1000)
p.add_argument("--slip", type=float, default=0.0)
p.add_argument("--alpha", type=float, default=0.1)
p.add_argument("--gamma", type=float, default=0.99)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

env = GridWorld(slip_prob=args.slip)
agent = QLearningAgent(env.observation_space.n, env.action_space.n,
                       alpha=args.alpha, gamma=args.gamma, seed=args.seed)

returns = train(env, agent, episodes=args.episodes, seed=args.seed, log_every=args.episodes // 10)
mean_ret, success = evaluate(env, agent, episodes=200)
print(f"\nGreedy evaluation: avg return {mean_ret:.2f}, reached goal {success:.0%}")

print("\nLearned policy:")
print(env.render(policy=agent.greedy_policy()))

# Checker: compare against the planner's ground truth on non-terminal floor cells.
V_star, pi_star, _ = value_iteration(env.P, env.observation_space.n, env.action_space.n, gamma=args.gamma)
floor = [s for s in range(env.observation_space.n) if env.cell(s) in ".S"]
v_learned = agent.Q.max(axis=1)
print("\nOptimal policy (value iteration):")
print(env.render(policy=pi_star))
print(f"\nStart-state value  learned={v_learned[env.start_state]:.2f}  optimal={V_star[env.start_state]:.2f}")
print(f"Mean |V_learned - V*| on floor cells: {np.mean(np.abs(v_learned[floor] - V_star[floor])):.2f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    plt.plot(returns, alpha=0.3, label="episode return")
    ma = moving_average(returns, 50)
    plt.plot(np.arange(len(ma)) + 49, ma, label="50-episode average")
    plt.axhline(V_star[env.start_state], ls="--", c="k", label="optimal (value iteration)")
    plt.xlabel("episode"); plt.ylabel("return"); plt.legend(); plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=120)
    print("\nSaved learning_curve.png")
except ImportError:
    print("\n(pip install matplotlib to get a learning-curve plot)")

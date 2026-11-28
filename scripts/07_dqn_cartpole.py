"""Phase 8: Deep Q-Network on CartPole (needs: pip install torch gymnasium).

    python scripts/07_dqn_cartpole.py              # ~1-2 min on a laptop CPU
    python scripts/07_dqn_cartpole.py --double     # Double DQN (Phase 7's idea, with nets)
    python scripts/07_dqn_cartpole.py --watch      # then watch it balance (pip install "gymnasium[classic-control]")
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import gymnasium as gym
    import torch
except ImportError:
    sys.exit('This phase needs PyTorch and Gymnasium:  pip install torch gymnasium')

from rlgym.dqn import DQNAgent
from rlgym.dqn.train import evaluate_dqn, train_dqn

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=80_000)
p.add_argument("--double", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--watch", action="store_true")
args = p.parse_args()

env, eval_env = gym.make("CartPole-v1"), gym.make("CartPole-v1")
agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, double=args.double, seed=args.seed)
print(f"Random play scores ~20. Max possible is 500. Training {'Double ' if args.double else ''}DQN...\n")

out = train_dqn(env, agent, args.steps, seed=args.seed, log_every=5_000,
                eval_env=eval_env, eval_every=5_000)

final = evaluate_dqn(gym.make("CartPole-v1"), agent, episodes=20, seed=5_000)
print(f"\nBest eval during training: {out['best_score']:.1f}")
print(f"Restored best weights -> score on 20 fresh episodes: {final:.1f} / 500")
agent.save("dqn_cartpole.pt")
print("Saved dqn_cartpole.pt")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(*zip(*out["evals"]), marker="o", label="greedy eval (10 eps)")
    ax.axhline(500, ls="--", c="k", label="max (500)")
    ax.set_xlabel("env steps"); ax.set_ylabel("return"); ax.set_ylim(0, 520)
    ax.set_title("DQN on CartPole-v1"); ax.legend(); fig.tight_layout()
    fig.savefig("dqn_cartpole.png", dpi=120)
    print("Saved dqn_cartpole.png")
except ImportError:
    pass

if args.watch:
    try:
        watch_env = gym.make("CartPole-v1", render_mode="human")
        evaluate_dqn(watch_env, agent, episodes=3)
        watch_env.close()
    except Exception as e:  # pygame missing, no display, etc.
        print(f'Could not open a window ({e}). Try: pip install "gymnasium[classic-control]"')

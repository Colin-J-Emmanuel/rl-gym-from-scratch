"""Phase 5: graduate to the real library.

Our Env mirrors Gymnasium's API, so the exact same QLearningAgent and train()
loop run unchanged on Gymnasium's FrozenLake. That's the payoff of matching the
standard interface.

    pip install gymnasium
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import gymnasium as gym
except ImportError:
    sys.exit("This phase needs Gymnasium:  pip install gymnasium")

from rlgym.agents import QLearningAgent
from rlgym.train import evaluate, train

for slippery in (False, True):
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=slippery)
    agent = QLearningAgent(env.observation_space.n, env.action_space.n,
                           alpha=0.1, gamma=0.99, epsilon_decay=0.999, seed=0)
    train(env, agent, episodes=5000 if slippery else 1000, seed=0)
    _, success = evaluate(env, agent, episodes=500)
    print(f"FrozenLake is_slippery={slippery}: greedy success rate {success:.0%}")

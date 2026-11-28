"""Phase 6: SARSA vs Q-learning on the cliff (Sutton & Barto, Example 6.6).

Both agents explore with a FIXED epsilon = 0.1 the whole time, so we can see how
each one copes with its own randomness.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rlgym.agents import QLearningAgent, SarsaAgent
from rlgym.envs import CLIFF_MAP, GridWorld
from rlgym.train import moving_average, run_episode, train

SEEDS = range(10)
EPISODES = 1000
curves = {}

print("Map (S = start, X = cliff, G = goal):")
print(GridWorld(CLIFF_MAP).render(), "\n")

for Cls in (QLearningAgent, SarsaAgent):
    all_returns, path_lengths = [], []
    for seed in SEEDS:
        # Textbook rewards: -1 per step, -100 for falling off, 0 at the goal.
        env = GridWorld(CLIFF_MAP, max_steps=200, pit_reward=-100, goal_reward=0)
        agent = Cls(env.observation_space.n, env.action_space.n, alpha=0.1, gamma=1.0,
                    epsilon=0.1, epsilon_min=0.1, epsilon_decay=1.0, seed=seed)
        all_returns.append(train(env, agent, episodes=EPISODES, seed=seed))
        _, steps, success = run_episode(env, agent, learn=False, greedy=True, seed=0)
        path_lengths.append(steps if success else None)

    returns = np.mean(all_returns, axis=0)
    curves[Cls.__name__] = returns
    print(f"{Cls.__name__}")
    print(f"  avg return while training (last 100 eps, {len(SEEDS)} seeds): {returns[-100:].mean():7.2f}")
    print(f"  greedy path length per seed: {path_lengths}")
    print("  greedy policy (last seed):")
    print("  " + env.render(policy=agent.greedy_policy()).replace("\n", "\n  "), "\n")

print("Q-learning finds the SHORTER path (edge of the cliff) but earns LESS while")
print("training, because epsilon-random steps keep knocking it off. SARSA accounts")
print("for its own exploration and takes the safer route.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    for name, r in curves.items():
        ma = moving_average(r, 20)
        plt.plot(np.arange(len(ma)) + 19, ma, label=name)
    plt.ylim(-100, 0)
    plt.xlabel("episode"); plt.ylabel("return (20-ep avg, 10 seeds)")
    plt.title("Cliff walking: SARSA vs Q-learning"); plt.legend(); plt.tight_layout()
    plt.savefig("sarsa_vs_q.png", dpi=120)
    print("\nSaved sarsa_vs_q.png")
except ImportError:
    pass

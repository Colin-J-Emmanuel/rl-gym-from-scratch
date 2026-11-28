"""Phase 7: maximization bias and the Double Q-learning fix (Sutton & Barto, Example 6.7).

LEFT is the worse choice from A (expected -0.1 vs 0). With epsilon = 0.1 the best
achievable LEFT rate is 5% (half of the random 10%). Watch how far above that each
agent goes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rlgym.agents import DoubleQLearningAgent, QLearningAgent, value_iteration
from rlgym.envs import MaximizationBiasEnv
from rlgym.experiments import left_rate_curve

RUNS, EPISODES = 1000, 300

env = MaximizationBiasEnv()
V, policy, _ = value_iteration(env.P, 3, env.action_space.n, gamma=1.0)
print(f"Ground truth (value iteration): V(A) = {V[0]:.2f}, V(B) = {V[1]:.2f}, "
      f"best move from A = {'LEFT' if env.is_left(policy[0]) else 'RIGHT'}\n")

curves = {}
for Cls in (QLearningAgent, DoubleQLearningAgent):
    c = left_rate_curve(Cls, runs=RUNS, episodes=EPISODES)
    curves[Cls.__name__] = c
    print(f"{Cls.__name__:22s} % LEFT  peak {c.max():5.1%}  |  episodes 10-30 {c[10:30].mean():5.1%}"
          f"  |  last 50 {c[-50:].mean():5.1%}")
print(f"{'optimal (eps=0.1)':22s} % LEFT  5.0%")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    for name, c in curves.items():
        plt.plot(100 * c, label=name)
    plt.axhline(5, ls="--", c="k", label="optimal (5%)")
    plt.xlabel("episode"); plt.ylabel(f"% LEFT from A ({RUNS} runs)")
    plt.title("Maximization bias: Q-learning vs Double Q-learning"); plt.legend(); plt.tight_layout()
    plt.savefig("double_q.png", dpi=120)
    print("\nSaved double_q.png")
except ImportError:
    pass

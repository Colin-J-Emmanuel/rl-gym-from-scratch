"""Phase 2: watch a random agent stumble around. This is the number to beat."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rlgym.agents import RandomAgent
from rlgym.envs import GridWorld
from rlgym.train import evaluate

env = GridWorld()
agent = RandomAgent(env.action_space.n, seed=0)

print("The world:\n")
print(env.render(), "\n")

# One episode, step by step, so you can see the loop.
obs, info = env.reset(seed=0)
for t in range(8):
    action = agent.act(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"t={t} action={action} -> state={obs} reward={reward:+.0f} terminated={terminated}")
    if terminated or truncated:
        break

mean_ret, success = evaluate(env, agent, episodes=500)
print(f"\nRandom agent over 500 episodes: avg return {mean_ret:.2f}, reached goal {success:.0%}")

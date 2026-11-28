"""Phase 3: solve the world exactly, using the transition model P."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rlgym.agents import value_iteration
from rlgym.envs import GridWorld

for slip in (0.0, 0.2):
    env = GridWorld(slip_prob=slip)
    V, policy, iters = value_iteration(env.P, env.observation_space.n, env.action_space.n, gamma=0.99)
    print(f"\nslip_prob={slip}  (converged in {iters} sweeps)")
    print("Optimal policy:")
    print(env.render(policy=policy))
    print("State values:")
    print(np.round(V.reshape(env.n_rows, env.n_cols), 1))

"""Phase 3 — Value iteration (planning: we KNOW the rules of the world).

The Bellman optimality equation says the value of a state is the best you can do
from it:

    V(s) = max_a  sum_{s'} P(s'|s,a) * [ r(s,a,s') + gamma * V(s') * (not terminal) ]

Value iteration just applies that update to every state over and over until the
numbers stop changing (change < theta). Then the optimal policy is "pick the
action that achieves the max".

Why include a planner in an RL project? Because it gives us the *ground truth*
optimal policy. Phase 4's Q-learning never sees P — it only gets (s, a, r, s')
samples — so we can measure how close learning-from-experience gets to the answer
computed with full knowledge. That's your checker for the maker.
"""
from __future__ import annotations

import numpy as np


def q_from_v(P, V: np.ndarray, s: int, n_actions: int, gamma: float) -> np.ndarray:
    q = np.zeros(n_actions)
    for a in range(n_actions):
        for prob, ns, reward, terminated in P[s][a]:
            q[a] += prob * (reward + gamma * V[ns] * (not terminated))
    return q


def value_iteration(P, n_states: int, n_actions: int, gamma: float = 0.99,
                    theta: float = 1e-8, max_iters: int = 10_000):
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    V = np.zeros(n_states)
    for i in range(max_iters):
        delta = 0.0
        for s in range(n_states):
            best = q_from_v(P, V, s, n_actions, gamma).max()
            delta = max(delta, abs(best - V[s]))
            V[s] = best  # in-place ("Gauss-Seidel") update: converges faster
        if delta < theta:
            break
    else:
        raise RuntimeError(f"value iteration did not converge in {max_iters} iterations")

    policy = np.array([int(np.argmax(q_from_v(P, V, s, n_actions, gamma))) for s in range(n_states)])
    return V, policy, i + 1

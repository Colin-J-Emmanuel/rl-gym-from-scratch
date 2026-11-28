"""Phase 6 checks: SARSA's update rule, the on-policy loop wiring, and the cliff result."""
import numpy as np
import pytest

from rlgym.agents import QLearningAgent, SarsaAgent
from rlgym.envs import CLIFF_MAP, GridWorld
from rlgym.envs.gridworld import RIGHT, UP
from rlgym.train import run_episode, train


# ---------- update rule ----------
def test_sarsa_bootstraps_from_taken_action_not_max():
    ag = SarsaAgent(2, 2, alpha=0.5, gamma=0.9, seed=0)
    ag.Q[1] = [2.0, 4.0]
    ag.update(0, 0, r=1.0, s_next=1, terminated=False, next_action=0)
    # target = 1 + 0.9 * Q[1, 0] = 2.8 (Q-learning would use max = 4 -> 4.6)
    assert ag.Q[0, 0] == pytest.approx(0.5 * 2.8)


def test_sarsa_and_q_differ_only_when_next_action_is_not_greedy():
    q, s = QLearningAgent(2, 2, alpha=0.5, gamma=0.9), SarsaAgent(2, 2, alpha=0.5, gamma=0.9)
    for ag in (q, s):
        ag.Q[1] = [2.0, 4.0]
        ag.update(0, 0, 1.0, 1, False, next_action=1)  # greedy a' -> same target
    assert q.Q[0, 0] == pytest.approx(s.Q[0, 0])


def test_sarsa_terminal_ignores_future():
    ag = SarsaAgent(2, 2, alpha=0.5, gamma=0.9)
    ag.Q[1] = [100.0, 100.0]
    ag.update(0, 1, r=10.0, s_next=1, terminated=True, next_action=None)
    assert ag.Q[0, 1] == pytest.approx(5.0)


def test_sarsa_requires_next_action_when_not_terminal():
    with pytest.raises(ValueError):
        SarsaAgent(2, 2).update(0, 0, -1.0, 1, terminated=False, next_action=None)


# ---------- loop wiring ----------
class SpyAgent:
    """Scripted agent that records what the loop passes to update()."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = []

    def act(self, obs, greedy=False):
        return self.actions.pop(0)

    def update(self, s, a, r, s_next, terminated, next_action):
        self.calls.append((a, terminated, next_action))


def test_loop_passes_the_action_actually_taken_next():
    env = GridWorld(["S.G"])
    spy = SpyAgent([RIGHT, UP, RIGHT, RIGHT])
    run_episode(env, spy, seed=0)
    taken = [a for a, _, _ in spy.calls]
    passed_next = [na for _, _, na in spy.calls]
    assert passed_next[:-1] == taken[1:]       # a' handed to update == next action executed
    assert spy.calls[-1][1:] == (True, None)  # no a' after a true terminal


def test_truncated_step_still_gets_next_action():
    env = GridWorld(["S.G"], max_steps=1)
    spy = SpyAgent([UP, UP])
    run_episode(env, spy, seed=0)
    (_, terminated, next_action), = spy.calls
    assert not terminated and next_action == UP


def test_configurable_rewards_and_success_flag():
    env = GridWorld(["SG"], goal_reward=0.0)
    env.reset(seed=0)
    _, r, terminated, _, info = env.step(RIGHT)
    assert r == 0.0 and terminated and info["is_success"]


# ---------- the cliff result (Sutton & Barto, Example 6.6) ----------
def _cliff_run(Cls, seed):
    env = GridWorld(CLIFF_MAP, max_steps=200, pit_reward=-100, goal_reward=0)
    ag = Cls(env.observation_space.n, 4, alpha=0.1, gamma=1.0, epsilon=0.1,
             epsilon_min=0.1, epsilon_decay=1.0, seed=seed)
    returns = train(env, ag, episodes=1000, seed=seed)
    _, steps, success = run_episode(env, ag, learn=False, greedy=True, seed=0)
    return returns[-100:].mean(), steps, success


def test_cliff_q_learning_hugs_edge_sarsa_plays_safe():
    q_ret, q_steps, q_ok = _cliff_run(QLearningAgent, seed=0)
    s_ret, s_steps, s_ok = _cliff_run(SarsaAgent, seed=0)
    assert q_ok and s_ok
    assert q_steps == 9                # the optimal edge path: 1 up, 7 right, 1 down
    assert s_steps > q_steps           # SARSA's greedy route keeps distance from the cliff
    assert s_ret > q_ret               # ...and earns more while exploring

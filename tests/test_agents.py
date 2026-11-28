"""Phases 3-4 checks: the planner finds the known answer, and Q-learning learns it."""
import numpy as np
import pytest

from rlgym.agents import QLearningAgent, RandomAgent, value_iteration
from rlgym.envs import GridWorld
from rlgym.envs.gridworld import GOAL_REWARD, STEP_REWARD
from rlgym.train import evaluate, train


def solve(env, gamma=1.0):
    return value_iteration(env.P, env.observation_space.n, env.action_space.n, gamma=gamma)


# ---------- value iteration ----------
def test_value_iteration_matches_hand_computed_value():
    # Shortest path is 6 moves: 5 steps of -1 then +10 on the 6th. Undiscounted value = 5.
    env = GridWorld()
    V, policy, _ = solve(env, gamma=1.0)
    assert V[env.start_state] == pytest.approx(5 * STEP_REWARD + GOAL_REWARD)


def test_value_iteration_policy_reaches_goal():
    env = GridWorld()
    _, policy, _ = solve(env, gamma=0.99)
    obs, _ = env.reset(seed=0)
    for _ in range(20):
        obs, r, terminated, truncated, _ = env.step(int(policy[obs]))
        if terminated:
            break
    assert env.cell(obs) == "G"


def test_value_iteration_rejects_bad_gamma():
    env = GridWorld()
    with pytest.raises(ValueError):
        value_iteration(env.P, env.observation_space.n, 4, gamma=1.5)


def test_value_iteration_reports_non_convergence():
    env = GridWorld()
    with pytest.raises(RuntimeError):
        value_iteration(env.P, env.observation_space.n, 4, gamma=0.99, max_iters=1)


# ---------- Q-learning update rule (deterministic unit tests) ----------
def test_q_update_nonterminal_bootstraps():
    ag = QLearningAgent(2, 2, alpha=0.5, gamma=0.9, seed=0)
    ag.Q[1] = [2.0, 4.0]
    td = ag.update(0, 0, r=1.0, s_next=1, terminated=False)
    # target = 1 + 0.9 * 4 = 4.6 ; Q = 0 + 0.5 * 4.6
    assert td == pytest.approx(4.6)
    assert ag.Q[0, 0] == pytest.approx(2.3)


def test_q_update_terminal_ignores_future():
    ag = QLearningAgent(2, 2, alpha=0.5, gamma=0.9, seed=0)
    ag.Q[1] = [100.0, 100.0]  # must be ignored
    ag.update(0, 1, r=10.0, s_next=1, terminated=True)
    assert ag.Q[0, 1] == pytest.approx(5.0)


def test_epsilon_decays_to_floor():
    ag = QLearningAgent(1, 2, epsilon=1.0, epsilon_min=0.1, epsilon_decay=0.5)
    for _ in range(20):
        ag.end_episode()
    assert ag.epsilon == pytest.approx(0.1)


def test_greedy_ties_are_broken_randomly():
    ag = QLearningAgent(1, 4, seed=0)
    picks = {ag.act(0, greedy=True) for _ in range(200)}
    assert picks == {0, 1, 2, 3}


@pytest.mark.parametrize("kwargs", [{"alpha": 0}, {"gamma": 1.1}, {"epsilon": 0.01, "epsilon_min": 0.1}])
def test_q_agent_rejects_bad_hyperparams(kwargs):
    with pytest.raises(ValueError):
        QLearningAgent(4, 4, **kwargs)


# ---------- end-to-end: does it actually learn? ----------
def test_q_learning_beats_random_and_matches_optimal():
    env = GridWorld()
    agent = QLearningAgent(env.observation_space.n, env.action_space.n, alpha=0.2, gamma=0.99, seed=0)
    train(env, agent, episodes=800, seed=0)

    learned_return, learned_success = evaluate(env, agent, episodes=20)
    random_return, _ = evaluate(env, RandomAgent(4, seed=0), episodes=200)

    assert learned_success == 1.0
    assert learned_return == pytest.approx(5 * STEP_REWARD + GOAL_REWARD)  # the shortest path
    assert learned_return > random_return


def test_q_learning_on_slippery_world_mostly_succeeds():
    env = GridWorld(slip_prob=0.2)
    agent = QLearningAgent(env.observation_space.n, env.action_space.n, alpha=0.1, gamma=0.99,
                           epsilon_decay=0.998, seed=0)
    train(env, agent, episodes=3000, seed=0)
    _, success = evaluate(env, agent, episodes=300)
    assert success > 0.8

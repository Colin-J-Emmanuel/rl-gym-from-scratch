"""Phase 7 checks: the bias env, Double Q's update rule, and the bias result itself."""
import numpy as np
import pytest

from rlgym import EnvStateError
from rlgym.agents import DoubleQLearningAgent, QLearningAgent, value_iteration
from rlgym.envs import MaximizationBiasEnv
from rlgym.envs.maximization_bias import A, B, END
from rlgym.experiments import left_rate_curve

RIGHT, LEFT = 0, 9  # with 10 actions: 0-4 mean RIGHT, 5-9 mean LEFT in state A


# ---------- environment ----------
def test_right_ends_immediately_with_zero():
    env = MaximizationBiasEnv()
    env.reset(seed=0)
    obs, r, terminated, _, info = env.step(RIGHT)
    assert (obs, r, terminated, info["went_left"]) == (END, 0.0, True, False)


def test_left_goes_to_b_then_noisy_terminal_reward():
    env = MaximizationBiasEnv()
    env.reset(seed=0)
    obs, r, terminated, _, _ = env.step(LEFT)
    assert (obs, r, terminated) == (B, 0.0, False)
    _, r, terminated, _, _ = env.step(3)
    assert terminated and r != 0.0
    with pytest.raises(EnvStateError):
        env.step(0)


def test_b_rewards_have_the_advertised_mean_and_are_seeded():
    def rewards(seed, n=4000):
        env = MaximizationBiasEnv()
        env.reset(seed=seed)
        out = []
        for _ in range(n):
            env.reset()
            env.step(LEFT)
            out.append(env.step(0)[1])
        return np.array(out)

    r = rewards(0)
    assert r.mean() == pytest.approx(-0.1, abs=0.05)
    assert np.array_equal(r, rewards(0))


def test_value_iteration_says_right_is_optimal():
    env = MaximizationBiasEnv()
    V, policy, _ = value_iteration(env.P, 3, env.action_space.n, gamma=1.0)
    assert V[A] == pytest.approx(0.0) and V[B] == pytest.approx(-0.1)
    assert not env.is_left(int(policy[A]))


@pytest.mark.parametrize("kwargs", [{"n_actions": 1}, {"n_actions": 7}, {"std": -1}])
def test_bad_params_rejected(kwargs):
    with pytest.raises(ValueError):
        MaximizationBiasEnv(**kwargs)


# ---------- Double Q update rule ----------
@pytest.mark.parametrize("seed", range(6))  # several seeds -> both coin-flip branches get exercised
def test_double_q_one_table_picks_the_other_scores(seed):
    ag = DoubleQLearningAgent(2, 2, alpha=1.0, gamma=1.0, seed=seed)
    ag.QA[1] = [10.0, 0.0]  # QA's favourite next action is 0
    ag.QB[1] = [1.0, 5.0]   # QB's favourite next action is 1
    ag.update(0, 0, r=1.0, s_next=1, terminated=False)
    changed_a, changed_b = ag.QA[0, 0] != 0, ag.QB[0, 0] != 0
    assert changed_a != changed_b                 # exactly one table learned
    if changed_a:
        assert ag.QA[0, 0] == pytest.approx(2.0)  # QA picks a*=0, QB scores it: 1 + QB[1,0] = 2
    else:
        assert ag.QB[0, 0] == pytest.approx(1.0)  # QB picks a*=1, QA scores it: 1 + QA[1,1] = 1
    # plain Q-learning would have used max(QA[1]) = 10 -> 11: the inflated target we're avoiding
    assert np.allclose(ag.Q[0], (ag.QA[0] + ag.QB[0]) / 2)


def test_both_branches_occur_across_seeds():
    hit = set()
    for seed in range(6):
        ag = DoubleQLearningAgent(2, 2, alpha=1.0, seed=seed)
        ag.update(0, 0, r=1.0, s_next=1, terminated=True)
        hit.add("A" if ag.QA[0, 0] else "B")
    assert hit == {"A", "B"}


def test_double_q_terminal_ignores_future():
    ag = DoubleQLearningAgent(2, 2, alpha=0.5, gamma=1.0, seed=0)
    ag.QA[1] = ag.QB[1] = [100.0, 100.0]
    ag.update(0, 0, r=4.0, s_next=1, terminated=True)
    assert max(ag.QA[0, 0], ag.QB[0, 0]) == pytest.approx(2.0)


def test_double_q_coin_flip_is_fair():
    ag = DoubleQLearningAgent(2, 2, alpha=0.5, seed=0)
    for _ in range(2000):
        ag.update(0, 0, r=1.0, s_next=1, terminated=True)
    # both tables converge toward 1 only if both get updated regularly
    assert ag.QA[0, 0] == pytest.approx(1.0, abs=1e-6) and ag.QB[0, 0] == pytest.approx(1.0, abs=1e-6)


# ---------- the result ----------
def test_double_q_reduces_maximization_bias():
    q = left_rate_curve(QLearningAgent, runs=300, episodes=150)
    dq = left_rate_curve(DoubleQLearningAgent, runs=300, episodes=150)
    assert q[10:30].mean() > 0.75             # Q-learning is lured LEFT
    assert dq[10:30].mean() < 0.65            # Double Q is not
    assert dq[-50:].mean() < q[-50:].mean()   # and ends closer to the 5% optimum

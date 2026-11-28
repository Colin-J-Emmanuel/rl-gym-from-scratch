"""Phases 1-2 checks: spaces, Env contract, GridWorld dynamics. Happy paths AND failure paths."""
import pytest

from rlgym import Discrete, EnvStateError
from rlgym.envs import GridWorld
from rlgym.envs.gridworld import DOWN, GOAL_REWARD, LEFT, PIT_REWARD, RIGHT, STEP_REWARD, UP


# ---------- spaces ----------
def test_discrete_contains_and_sample():
    sp = Discrete(4)
    sp.seed(0)
    assert all(sp.contains(sp.sample()) for _ in range(100))
    assert not sp.contains(4) and not sp.contains(-1)
    assert not sp.contains(1.0) and not sp.contains(True)


@pytest.mark.parametrize("bad", [0, -3, 2.5])
def test_discrete_rejects_bad_n(bad):
    with pytest.raises(ValueError):
        Discrete(bad)


# ---------- Env contract ----------
def test_step_before_reset_raises():
    with pytest.raises(EnvStateError):
        GridWorld().step(RIGHT)


def test_invalid_action_raises():
    env = GridWorld()
    env.reset(seed=0)
    for bad in (4, -1, "up", 1.5):
        with pytest.raises(ValueError):
            env.step(bad)


def test_step_after_terminated_raises():
    env = GridWorld(["SG"])
    env.reset(seed=0)
    _, r, terminated, _, _ = env.step(RIGHT)
    assert terminated and r == GOAL_REWARD
    with pytest.raises(EnvStateError):
        env.step(RIGHT)


def test_reset_returns_start_and_info():
    env = GridWorld()
    obs, info = env.reset(seed=0)
    assert obs == env.start_state == 0 and info == {}


# ---------- GridWorld dynamics ----------
def test_walls_and_edges_block_movement():
    env = GridWorld()
    env.reset(seed=0)
    obs, r, *_ = env.step(UP)  # off the top edge
    assert obs == 0 and r == STEP_REWARD
    obs, *_ = env.step(LEFT)  # off the left edge
    assert obs == 0
    env.step(RIGHT)  # (0,1)
    obs, *_ = env.step(DOWN)  # (1,1) is a wall
    assert obs == env.to_state(0, 1)


def test_optimal_path_reaches_goal():
    env = GridWorld()
    env.reset(seed=0)
    total = 0.0
    for a in (RIGHT, RIGHT, DOWN, DOWN, RIGHT, DOWN):
        obs, r, terminated, truncated, _ = env.step(a)
        total += r
    assert terminated and not truncated and env.cell(obs) == "G"
    assert total == 5 * STEP_REWARD + GOAL_REWARD


def test_pit_terminates_with_penalty():
    env = GridWorld()
    env.reset(seed=0)
    for a in (DOWN, DOWN):
        env.step(a)
    obs, r, terminated, _, _ = env.step(DOWN)  # (3,0) is a pit
    assert terminated and r == PIT_REWARD and env.cell(obs) == "X"


def test_time_limit_truncates_not_terminates():
    env = GridWorld(max_steps=3)
    env.reset(seed=0)
    for _ in range(2):
        _, _, term, trunc, _ = env.step(UP)
        assert not term and not trunc
    _, _, term, trunc, _ = env.step(UP)
    assert trunc and not term


def test_seeded_slippery_env_is_reproducible():
    def rollout(seed):
        env = GridWorld(slip_prob=0.3)
        env.reset(seed=seed)
        return [env.step(RIGHT)[0] for _ in range(10) if not env._needs_reset]

    assert rollout(42) == rollout(42)


def test_transition_model_probabilities_sum_to_one():
    env = GridWorld(slip_prob=0.2)
    for s in env.P:
        for a in env.P[s]:
            assert sum(p for p, *_ in env.P[s][a]) == pytest.approx(1.0)


@pytest.mark.parametrize("grid", [
    [],
    ["S.", "."],        # ragged rows
    ["S.Z", "..G"],     # unknown char
    ["...", "..G"],     # no start
    ["SS", ".G"],       # two starts
    ["S.", ".."],       # no goal
])
def test_bad_grids_rejected(grid):
    with pytest.raises(ValueError):
        GridWorld(grid)


@pytest.mark.parametrize("kwargs", [{"slip_prob": 1.0}, {"slip_prob": -0.1}, {"max_steps": 0}])
def test_bad_params_rejected(kwargs):
    with pytest.raises(ValueError):
        GridWorld(**kwargs)

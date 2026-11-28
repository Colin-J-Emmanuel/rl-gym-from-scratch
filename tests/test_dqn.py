"""Phase 8 checks. Skipped automatically if PyTorch / Gymnasium aren't installed.

The full "does it reach 500?" run takes ~1 min, so it's opt-in:
    RUN_SLOW=1 pytest tests/test_dqn.py -q
"""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gym = pytest.importorskip("gymnasium")

from rlgym.dqn import DQNAgent, ReplayBuffer, compute_targets  # noqa: E402
from rlgym.dqn.train import evaluate_dqn, train_dqn  # noqa: E402


# ---------- replay buffer ----------
def test_buffer_ring_overwrites_oldest():
    buf = ReplayBuffer(capacity=3, obs_dim=1, seed=0)
    for i in range(5):
        buf.add([i], 0, float(i), [i + 1], False)
    assert len(buf) == 3
    assert sorted(buf.rewards.tolist()) == [2.0, 3.0, 4.0]  # 0 and 1 were overwritten


def test_buffer_sample_shapes_and_dtypes():
    buf = ReplayBuffer(100, obs_dim=4, seed=0)
    for i in range(10):
        buf.add(np.ones(4) * i, i % 2, 1.0, np.ones(4), i == 9)
    b = buf.sample(8)
    assert b["obs"].shape == (8, 4) and b["obs"].dtype == np.float32
    assert b["actions"].shape == (8,) and b["actions"].dtype == np.int64
    assert set(np.unique(b["terminated"])) <= {0.0, 1.0}


def test_buffer_seeded_sampling_is_reproducible():
    def draw():
        buf = ReplayBuffer(50, 1, seed=7)
        for i in range(50):
            buf.add([i], 0, float(i), [i], False)
        return buf.sample(10)["rewards"]

    assert np.array_equal(draw(), draw())


def test_buffer_failure_paths():
    with pytest.raises(ValueError):
        ReplayBuffer(0, 4)
    buf = ReplayBuffer(10, 1)
    buf.add([0], 0, 0.0, [0], False)
    with pytest.raises(ValueError):
        buf.sample(2)


# ---------- TD targets (hand-computed) ----------
R = torch.tensor([1.0, 1.0])
DONE = torch.tensor([0.0, 1.0])
Q_TARGET = torch.tensor([[2.0, 5.0], [9.0, 9.0]])
Q_ONLINE = torch.tensor([[7.0, 0.0], [0.0, 0.0]])  # online prefers action 0 in row 0


def test_vanilla_target_uses_max_of_target_net():
    t = compute_targets(R, DONE, Q_TARGET, None, gamma=0.5)
    assert t.tolist() == [1.0 + 0.5 * 5.0, 1.0]  # row 1 terminated -> no future


def test_double_target_online_picks_target_scores():
    t = compute_targets(R, DONE, Q_TARGET, Q_ONLINE, gamma=0.5)
    assert t.tolist() == [1.0 + 0.5 * 2.0, 1.0]  # online picks a*=0, target scores it: 2, not max 5


# ---------- agent mechanics ----------
def _agent(**kw):
    defaults = dict(learning_starts=32, batch_size=32, eps_decay_steps=100, seed=0)
    defaults.update(kw)
    return DQNAgent(4, 2, **defaults)


def test_epsilon_decays_linearly_then_holds():
    ag = _agent(eps_start=1.0, eps_end=0.1, eps_decay_steps=100)
    assert ag.epsilon == pytest.approx(1.0)
    ag.steps = 50
    assert ag.epsilon == pytest.approx(0.55)
    ag.steps = 10_000
    assert ag.epsilon == pytest.approx(0.1)


def test_target_net_frozen_until_sync():
    ag = _agent(target_sync=10_000)
    for _ in range(40):
        ag.buffer.add(np.random.rand(4), 1, 1.0, np.random.rand(4), False)
    before = [p.clone() for p in ag.target.parameters()]
    for _ in range(5):
        ag.learn()
    assert all(torch.equal(a, b) for a, b in zip(before, ag.target.parameters()))
    assert not all(torch.equal(a, b) for a, b in zip(ag.online.parameters(), ag.target.parameters()))
    ag.sync_target()
    assert all(torch.equal(a, b) for a, b in zip(ag.online.parameters(), ag.target.parameters()))


def test_learning_reduces_loss_on_a_fixed_problem():
    ag = _agent(lr=1e-3)
    rng = np.random.default_rng(0)
    for _ in range(64):  # one-step episodes with reward 1: true Q(s,a) = 1
        ag.buffer.add(rng.random(4), int(rng.integers(2)), 1.0, rng.random(4), True)
    first = np.mean([ag.learn() for _ in range(5)])
    for _ in range(300):
        ag.learn()
    last = np.mean([ag.learn() for _ in range(5)])
    assert last < first * 0.1


def test_save_load_roundtrip(tmp_path):
    a, b = _agent(seed=0), _agent(seed=1)
    a.save(tmp_path / "m.pt")
    b.load(tmp_path / "m.pt")
    x = torch.rand(5, 4)
    assert torch.allclose(a.online(x), b.online(x)) and torch.allclose(b.online(x), b.target(x))


@pytest.mark.parametrize("kw", [{"gamma": 1.5}, {"learning_starts": 10, "batch_size": 64},
                                {"target_sync": 0}, {"train_every": 0}])
def test_agent_rejects_bad_params(kw):
    with pytest.raises(ValueError):
        _agent(**kw)


# ---------- training loop ----------
def test_train_smoke_run():
    env = gym.make("CartPole-v1")
    ag = _agent()
    out = train_dqn(env, ag, 600, seed=0, eval_env=gym.make("CartPole-v1"), eval_every=300, eval_episodes=2)
    assert len(out["returns"]) > 0 and np.isfinite(out["losses"]).all()
    assert [t for t, _ in out["evals"]] == [300, 600]
    assert out["best_score"] == max(s for _, s in out["evals"])


def test_eval_every_without_eval_env_raises():
    with pytest.raises(ValueError):
        train_dqn(gym.make("CartPole-v1"), _agent(), 10, eval_every=5)


@pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="slow: set RUN_SLOW=1")
def test_dqn_solves_cartpole():
    torch.set_num_threads(1)
    ag = DQNAgent(4, 2, seed=0)
    train_dqn(gym.make("CartPole-v1"), ag, 80_000, seed=0,
              eval_env=gym.make("CartPole-v1"), eval_every=5_000)
    assert evaluate_dqn(gym.make("CartPole-v1"), ag, episodes=20, seed=5_000) >= 475

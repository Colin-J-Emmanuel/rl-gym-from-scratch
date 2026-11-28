"""Phase 8b — Deep Q-Network (DQN).

The jump from tables to networks. CartPole's state is 4 real numbers (cart
position, cart velocity, pole angle, pole angular velocity). There are infinitely
many states, so a Q-table is impossible. Instead a small neural net maps
state -> [Q(s, left), Q(s, right)], and similar states share what they've learned.

Same TD idea as Phase 4, written as a regression loss:

    target = r + gamma * max_a' Q_target(s', a') * (1 - terminated)
    loss   = Huber( Q_online(s, a) - target )

Naively plugging a network into Q-learning diverges. DQN (Mnih et al., 2015)
added two stabilizers, and both are here:

  1. Experience replay  -> see replay_buffer.py
  2. A target network   -> a frozen copy of the online net used to compute targets.
     Without it, every gradient step moves the target you're regressing toward
     ("chasing your own tail"). We copy online -> target every `target_sync` steps.

Plus `double=True` turns on Double DQN (van Hasselt et al., 2015), which is
Phase 7's fix applied to networks: the ONLINE net picks a*, the TARGET net scores it.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from .replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_targets(rewards: torch.Tensor, terminated: torch.Tensor,
                    q_next_target: torch.Tensor, q_next_online: torch.Tensor | None,
                    gamma: float) -> torch.Tensor:
    """Pure function (no nets, no state) so it can be unit-tested with hand-made numbers.

    vanilla DQN: future = max_a' Q_target(s', a')
    Double DQN:  a* = argmax_a' Q_online(s', a');  future = Q_target(s', a*)
    """
    if q_next_online is None:
        future = q_next_target.max(dim=1).values
    else:
        a_star = q_next_online.argmax(dim=1, keepdim=True)
        future = q_next_target.gather(1, a_star).squeeze(1)
    return rewards + gamma * future * (1.0 - terminated)


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, *, gamma: float = 0.99, lr: float = 1e-3,
                 buffer_size: int = 50_000, batch_size: int = 128, learning_starts: int = 1_000,
                 train_every: int = 4, target_sync: int = 500, eps_start: float = 1.0,
                 eps_end: float = 0.05, eps_decay_steps: int = 10_000, hidden: int = 256,
                 double: bool = False, seed: int | None = None):
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if learning_starts < batch_size:
            raise ValueError("learning_starts must be >= batch_size")
        if target_sync <= 0 or train_every <= 0 or eps_decay_steps <= 0:
            raise ValueError("target_sync, train_every and eps_decay_steps must be positive")

        if seed is not None:
            torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions
        self.gamma, self.batch_size = gamma, batch_size
        self.learning_starts, self.train_every, self.target_sync = learning_starts, train_every, target_sync
        self.eps_start, self.eps_end, self.eps_decay_steps = eps_start, eps_end, eps_decay_steps
        self.double = double

        self.online = QNetwork(obs_dim, n_actions, hidden)
        self.target = copy.deepcopy(self.online)
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, seed=seed)
        self.steps = 0

    @property
    def epsilon(self) -> float:
        """Linear decay from eps_start to eps_end over eps_decay_steps env steps."""
        frac = min(1.0, self.steps / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, obs, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            q = self.online(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def step(self, obs, action, reward, next_obs, terminated) -> float | None:
        """Store one transition, maybe train, maybe sync. Returns the loss if it trained."""
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.steps += 1
        loss = None
        if self.steps >= self.learning_starts and self.steps % self.train_every == 0:
            loss = self.learn()
        if self.steps % self.target_sync == 0:
            self.sync_target()
        return loss

    def learn(self) -> float:
        b = {k: torch.as_tensor(v) for k, v in self.buffer.sample(self.batch_size).items()}
        q_sa = self.online(b["obs"]).gather(1, b["actions"].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next_target = self.target(b["next_obs"])
            q_next_online = self.online(b["next_obs"]) if self.double else None
            targets = compute_targets(b["rewards"], b["terminated"], q_next_target, q_next_online, self.gamma)
        # Huber loss: quadratic for small errors, linear for big ones, so one wild
        # target can't produce a huge gradient.
        loss = nn.functional.smooth_l1_loss(q_sa, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def state(self) -> dict:
        """Snapshot of the online net's weights (a copy, safe to keep while training continues)."""
        return copy.deepcopy(self.online.state_dict())

    def restore(self, state: dict) -> None:
        self.online.load_state_dict(state)
        self.sync_target()

    def save(self, path) -> None:
        torch.save(self.online.state_dict(), path)

    def load(self, path) -> None:
        self.online.load_state_dict(torch.load(path, weights_only=True))
        self.sync_target()

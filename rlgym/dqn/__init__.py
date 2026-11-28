"""Phase 8: deep RL. Needs PyTorch (pip install torch)."""
from .agent import DQNAgent, QNetwork, compute_targets
from .replay_buffer import ReplayBuffer

__all__ = ["DQNAgent", "QNetwork", "ReplayBuffer", "compute_targets"]

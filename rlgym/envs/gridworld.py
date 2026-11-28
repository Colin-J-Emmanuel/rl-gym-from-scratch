"""Phase 2 — GridWorld, our first environment.

Map legend:
    S  start        .  empty floor
    #  wall         X  pit   (episode terminates, big penalty)
    G  goal         (episode terminates, big reward)

Rewards (the "what", not the "how" — the agent must discover the how):
    every step:   -1    (pushes the agent toward SHORT paths)
    reach goal:  +10
    fall in pit: -10

slip_prob > 0 makes the world stochastic: with that probability the agent moves
in a random *perpendicular* direction instead of the one it chose. This is what
makes RL interesting — the safest path is no longer necessarily the shortest one.

Design decision: the env also exposes `P`, the full transition model
(P[s][a] = list of (prob, next_state, reward, terminated)). Real-world envs
almost never give you this. We expose it so Phase 3 (value iteration, which
NEEDS the model) can be compared against Phase 4 (Q-learning, which learns
purely from experience). Gymnasium's FrozenLake exposes the same `P` attribute.
"""
from __future__ import annotations

from ..spaces import Discrete
from ..core import Env

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTION_NAMES = {UP: "UP", RIGHT: "RIGHT", DOWN: "DOWN", LEFT: "LEFT"}
ARROWS = {UP: "^", RIGHT: ">", DOWN: "v", LEFT: "<"}
_DELTAS = {UP: (-1, 0), RIGHT: (0, 1), DOWN: (1, 0), LEFT: (0, -1)}
_PERPENDICULAR = {UP: (LEFT, RIGHT), DOWN: (LEFT, RIGHT), LEFT: (UP, DOWN), RIGHT: (UP, DOWN)}

DEFAULT_MAP = [
    "S...",
    ".#.X",
    "....",
    "X#.G",
]

# Phase 6: Sutton & Barto's "cliff walking" (Example 6.6). The shortest route hugs
# a row of pits; a safer route goes around. Used to contrast SARSA vs Q-learning.
CLIFF_MAP = [
    "........",
    "........",
    "........",
    "SXXXXXXG",
]

STEP_REWARD = -1.0
GOAL_REWARD = 10.0
PIT_REWARD = -10.0


class GridWorld(Env):
    def __init__(self, grid: list[str] | None = None, slip_prob: float = 0.0, max_steps: int = 100,
                 step_reward: float = STEP_REWARD, goal_reward: float = GOAL_REWARD,
                 pit_reward: float = PIT_REWARD):
        super().__init__()
        self.step_reward, self.goal_reward, self.pit_reward = step_reward, goal_reward, pit_reward
        # `grid or DEFAULT_MAP` would silently swap an empty grid for the default — a bug
        # the failure-path test caught. Only fall back when nothing was passed.
        self.grid = [list(row) for row in (DEFAULT_MAP if grid is None else grid)]
        self._validate_grid()
        if not 0.0 <= slip_prob < 1.0:
            raise ValueError(f"slip_prob must be in [0, 1), got {slip_prob}")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self.n_rows = len(self.grid)
        self.n_cols = len(self.grid[0])
        self.slip_prob = slip_prob
        self.max_steps = max_steps

        self.observation_space = Discrete(self.n_rows * self.n_cols)
        self.action_space = Discrete(4)
        self.start_state = self._find("S")
        self.P = self._build_transition_model()

        self.state = self.start_state
        self.steps = 0

    # --- helpers ----------------------------------------------------------
    def _validate_grid(self) -> None:
        if not self.grid or not self.grid[0]:
            raise ValueError("grid must be non-empty")
        width = len(self.grid[0])
        if any(len(r) != width for r in self.grid):
            raise ValueError("all grid rows must have the same length")
        cells = [c for r in self.grid for c in r]
        bad = set(cells) - set("S.#XG")
        if bad:
            raise ValueError(f"unknown map characters: {sorted(bad)}")
        if cells.count("S") != 1:
            raise ValueError("grid needs exactly one start cell 'S'")
        if cells.count("G") < 1:
            raise ValueError("grid needs at least one goal cell 'G'")

    def to_state(self, row: int, col: int) -> int:
        return row * self.n_cols + col

    def to_pos(self, state: int) -> tuple[int, int]:
        return divmod(state, self.n_cols)

    def cell(self, state: int) -> str:
        r, c = self.to_pos(state)
        return self.grid[r][c]

    def _find(self, ch: str) -> int:
        for r, row in enumerate(self.grid):
            for c, v in enumerate(row):
                if v == ch:
                    return self.to_state(r, c)
        raise ValueError(f"{ch!r} not found")

    def is_terminal(self, state: int) -> bool:
        return self.cell(state) in ("G", "X")

    def _move(self, state: int, action: int) -> int:
        """Deterministic movement. Walls and edges = stay in place."""
        r, c = self.to_pos(state)
        dr, dc = _DELTAS[action]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.n_rows and 0 <= nc < self.n_cols):
            return state
        if self.grid[nr][nc] == "#":
            return state
        return self.to_state(nr, nc)

    def _outcome(self, next_state: int) -> tuple[float, bool]:
        ch = self.cell(next_state)
        if ch == "G":
            return self.goal_reward, True
        if ch == "X":
            return self.pit_reward, True
        return self.step_reward, False

    def _build_transition_model(self):
        P = {}
        for s in range(self.observation_space.n):
            P[s] = {}
            for a in range(4):
                if self.cell(s) == "#" or self.is_terminal(s):
                    P[s][a] = [(1.0, s, 0.0, True)]  # absorbing; never actually visited
                    continue
                outcomes = [(1.0 - self.slip_prob, a)]
                if self.slip_prob > 0:
                    for side in _PERPENDICULAR[a]:
                        outcomes.append((self.slip_prob / 2, side))
                entries = []
                for prob, actual in outcomes:
                    ns = self._move(s, actual)
                    reward, term = self._outcome(ns)
                    entries.append((prob, ns, reward, term))
                P[s][a] = entries
        return P

    # --- Env hooks --------------------------------------------------------
    def _reset(self, options):
        self.state = self.start_state
        self.steps = 0
        return self.state, {}

    def _step(self, action):
        actual = action
        slipped = False
        if self.slip_prob > 0 and self.np_random.random() < self.slip_prob:
            actual = _PERPENDICULAR[action][int(self.np_random.integers(2))]
            slipped = True

        self.state = self._move(self.state, actual)
        self.steps += 1
        reward, terminated = self._outcome(self.state)
        truncated = (not terminated) and self.steps >= self.max_steps
        info = {"slipped": slipped, "steps": self.steps, "is_success": self.cell(self.state) == "G"}
        return self.state, reward, terminated, truncated, info

    def render(self, policy=None) -> str:
        """ASCII picture. Pass a policy (list/array of actions per state) to draw arrows."""
        lines = []
        for r, row in enumerate(self.grid):
            out = []
            for c, ch in enumerate(row):
                s = self.to_state(r, c)
                if s == self.state and policy is None:
                    out.append("A")
                elif policy is not None and ch in ".S":
                    out.append(ARROWS[int(policy[s])])
                else:
                    out.append(ch)
            lines.append(" ".join(out))
        return "\n".join(lines)

# rl-gym-from-scratch — Reinforcement Learning from scratch

A tiny, fully hand-built RL "gym": an environment with a Gymnasium-compatible API,
a planner that solves it exactly, and an agent that learns to solve it from
experience alone — then the same agent running unchanged on Gymnasium's FrozenLake.

Pure Python + NumPy. No deep learning, no magic. Every line is meant to be explainable.

```
Learned policy (Q-learning)      Optimal policy (value iteration)
v > v <                          > > v <
v # v X                          v # v X
> > > v                          > > > v
X # > G                          X # > G
```
(The top-left differs only because RIGHT-first and DOWN-first are equally short — a tie.)

---

## 1. Concepts first

**The loop.** An *agent* observes a *state*, picks an *action*, and the *environment*
returns the next state and a *reward*. Repeat until the episode ends. That's all of RL:

```python
obs, info = env.reset(seed=0)
while True:
    action = agent.act(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

**The goal.** Maximize *return* = the sum of rewards, with future rewards discounted
by `gamma` (0.99 → "a reward 100 steps away is worth ~37% of one now").

**MDP.** Formally the world is a Markov Decision Process: states, actions,
transition probabilities `P(s'|s,a)`, rewards. "Markov" = the current state is all
you need; history doesn't matter.

**Value.** `V(s)` = expected return from state `s` if you act optimally.
`Q(s,a)` = expected return if you take `a` first, then act optimally. If you know
`Q`, the policy is trivial: pick `argmax_a Q(s,a)`.

**Planning vs learning** — the key distinction this project is built around:

| | Value iteration (Phase 3) | Q-learning (Phase 4) |
|---|---|---|
| Knows the rules `P`? | Yes | No — only sees `(s, a, r, s')` samples |
| How | Sweep Bellman equation over all states | Nudge a Q-table after every step |
| Real-world analogy | Solving chess with the rulebook | Learning chess by playing |
| Role here | **Ground truth (the checker)** | **The learner (the maker)** |

**Exploration vs exploitation.** An agent that always picks its current best guess
never finds anything better. Epsilon-greedy: act randomly with probability ε, decay
ε over time.

**terminated vs truncated.** `terminated` = the world ended (goal/pit), future value
is 0. `truncated` = we hit a time limit; the world didn't end, so learning must still
bootstrap from the next state. Mixing these up is a classic silent bug.

---

## 2. Build log (brick by brick)

| Phase | Brick | File | Verified by |
|---|---|---|---|
| 1a | `Discrete` space | `rlgym/spaces.py` | `test_env.py` — sampling, bounds, rejects floats/bools |
| 1b | `Env` contract + guard rails | `rlgym/core.py` | step-before-reset, step-after-done, invalid action all raise |
| 2 | `GridWorld` (walls, pits, slip, time limit, transition model `P`) | `rlgym/envs/gridworld.py` | edges/walls, goal/pit rewards, truncation, seeded reproducibility, `P` rows sum to 1, malformed maps rejected |
| 2b | `RandomAgent` baseline | `rlgym/agents/random_agent.py` | `scripts/01_random_agent.py` — 11% success, avg return −27 |
| 3 | Value iteration | `rlgym/agents/value_iteration.py` | start value = hand-computed 5.0 (5×−1 + 10); bad gamma & non-convergence raise |
| 4 | Q-learning agent | `rlgym/agents/q_learning.py` | hand-computed TD updates, terminal ignores future, ε floor, random tie-breaking |
| 4b | Train / evaluate loops | `rlgym/train.py` | end-to-end: learned policy = shortest path, 100% success; >80% on slippery world |
| 5 | Same agent on Gymnasium | `scripts/04_frozenlake.py` | FrozenLake 100% (deterministic), ~73% (slippery; optimal is ~74–82%) |
| 6 | SARSA (on-policy) + cliff map + configurable rewards | `rlgym/agents/sarsa.py`, `scripts/05_sarsa_vs_q.py` | `test_sarsa.py` — uses `Q(s',a')` not max, loop hands `update()` the action really taken next, truncation still gets `a'`, cliff result below |
| 7 | Double Q-learning + maximization-bias MDP | `rlgym/agents/double_q.py`, `rlgym/envs/maximization_bias.py`, `scripts/06_double_q.py` | `test_double_q.py` — one table picks / the other scores (both coin-flip branches), env rewards seeded with mean −0.1, value iteration says RIGHT, bias result below |

Bug caught by a failure-path test: `GridWorld([])` used to silently load the default
map because of `grid or DEFAULT_MAP` (an empty list is falsy). Fixed with `is None`.

---

## 3. Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
which python && which pip          # confirm you're in the venv
pip install -r requirements.txt

pytest -q                          # 61 tests

python scripts/01_random_agent.py      # Phase 2: the baseline to beat
python scripts/02_value_iteration.py   # Phase 3: the exact answer
python scripts/03_q_learning.py        # Phase 4: learn it -> learning_curve.png
python scripts/03_q_learning.py --slip 0.2 --episodes 3000
python scripts/04_frozenlake.py        # Phase 5: real Gymnasium
python scripts/05_sarsa_vs_q.py        # Phase 6: on-policy vs off-policy -> sarsa_vs_q.png
python scripts/06_double_q.py          # Phase 7: maximization bias -> double_q.png
```

---

## 4. Design decisions (the why)

- **Mirror Gymnasium's API** (`reset → (obs, info)`, `step → 5-tuple`) so the agent
  ports to the real library with zero changes — Phase 5 proves it.
- **Expose the transition model `P`** even though real envs don't. It lets a planner
  produce ground truth, so learning can be *verified*, not eyeballed.
- **Loop lives outside agent and env.** Same `train()` works for any agent × any env.
- **Random tie-breaking in argmax.** A zero-initialized Q-table + `np.argmax` always
  picks action 0, biasing early exploration toward UP.
- **Step penalty of −1** so "shortest path" is what's optimal; without it, wandering is free.
- **Loud failures over silent garbage.** Invalid actions and out-of-order calls raise.

## 5. Things to notice (and talk about in interviews)

- **The slippery world changes the optimal policy.** With `slip_prob=0.2` the start
  action flips from a RIGHT/DOWN tie to strictly DOWN: the top route passes (1,2),
  where a sideways slip drops you into the pit at (1,3). The left route is equally
  short and has no pit-adjacent cells — when the world is noisy, risk matters, not just distance.
- **One seed is an anecdote, not a result.** An earlier version of this README said
  Q-learning overestimates the slippery map's start value (2.2 vs optimal 1.3). That
  was a single run. Averaged over 10 seeds there was no overestimate — the grid's
  noise is too mild. Phase 7 uses an environment built to expose the bias instead.
- **Learning curve** plateaus just under the optimal line because ε never goes
  below 0.05 during training; greedy evaluation hits optimal exactly.

## 6. Phase 6 — SARSA vs Q-learning (on-policy vs off-policy)

The only code difference is one line of the update target:

```
Q-learning:  r + gamma * max_a' Q(s', a')    # value of acting PERFECTLY from here
SARSA:       r + gamma * Q(s', a')           # value of what I'll ACTUALLY do (exploration included)
```

On the cliff map (Sutton & Barto, Example 6.6; −1 per step, −100 for falling,
fixed ε = 0.1, 10 seeds):

| | Greedy path | Avg return while training |
|---|---|---|
| Q-learning | 9 steps, right along the cliff edge | ≈ −26 (keeps falling off while exploring) |
| SARSA | 11–13 steps, one or two rows up | ≈ −15 |

Q-learning learned the better *final* policy; SARSA earned more *while learning*.
Which one you want depends on whether mistakes during training are expensive —
the core idea behind "safe RL" (think a robot that can actually break).

Supporting changes:
- `run_episode` now picks the next action *before* updating, so SARSA learns from
  the action it really takes. After truncation it still picks `a'` (the world didn't end).
- `GridWorld` rewards are configurable, and `info["is_success"]` reports reaching the goal
  (a Gymnasium convention) so "success" no longer assumes a positive goal reward.

Lesson learned while tuning: with α = 0.5 some SARSA runs ended with a greedy policy
that walked in circles. A big learning rate makes Q-values in rarely-visited states
noisy, and greedy extraction can form loops. α = 0.1 over 1000 episodes fixed every seed.

## 7. Phase 7 — Double Q-learning (maximization bias)

**The bug in Q-learning's target.** `max_a' Q(s', a')` uses the *same* noisy numbers to
pick the best action and to score it. Whatever noise made an action look best also
made its score look high, so the max is biased upward — and that inflation spreads
backward to earlier states.

**The fix.** Two tables. One picks the action, the other scores it:

```
coin flip -> update QA:   a* = argmax QA(s', ·)     target = r + gamma * QB(s', a*)
             (or the same with QA and QB swapped)
act on QA + QB
```

The two tables' noise is independent, so a lucky-looking pick doesn't also get a
lucky score.

**The trap** (Sutton & Barto, Example 6.7): from A, RIGHT ends with 0; LEFT leads to B,
whose 10 actions all pay Normal(−0.1, 1). LEFT is worse, but some of B's noisy
estimates look positive and Q-learning's max finds them.

1000 runs, ε = 0.1 (so the best possible LEFT rate is 5%):

| | Peak % LEFT | Episodes 10–30 | Last 50 episodes |
|---|---|---|---|
| Q-learning | 95% | 93% | 15% |
| Double Q-learning | 62% | 54% | 7% |

Double Q never falls for it; random exploration alone is 50%, and it heads to the
optimum from there. This is the same fix DeepMind applied to DQN ("Double DQN",
2015) — worth knowing for exercise 6.

Testing note: the first version of the update-rule test passed `r = 0`, where one
branch's correct answer is also 0, so "did this table change?" couldn't tell. Using
`r = 1` and several seeds forces both coin-flip branches to be checked.

## 8. Exercises (next bricks)

1. ~~**SARSA**~~ — done in Phase 6. Bonus: try it on the slippery `DEFAULT_MAP`.
2. **Hyperparameter sweep** — alpha ∈ {0.01, 0.1, 0.5}, gamma ∈ {0.9, 0.99}. Plot curves.
3. ~~**Double Q-learning**~~ — done in Phase 7.
4. **Policy iteration** — the other classic planner; compare sweeps to converge.
5. **Bigger map / your own map** — pass `GridWorld(["S..#..", ...])`.
6. **Deep Q-Network (DQN)** — replace the table with a small PyTorch net and run
   `CartPole-v1`, where states are continuous and a table can't work. This is the
   bridge to deep RL.

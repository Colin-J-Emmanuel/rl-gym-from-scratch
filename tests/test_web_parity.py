"""Phase 9 checks: the browser playground (docs/index.html) must behave like the Python package.

The JS core lives between `// BEGIN RLCORE` and `// END RLCORE` in the page. We cut that
block out, run it in Node, and compare against rlgym:
  * the transition model P, cell by cell, for several maps and slip values
  * value iteration's V* and optimal policy
  * the Q-learning / SARSA / Double Q update rules on hand-computed numbers
  * an end-to-end learning run

Random streams differ between JS and NumPy, so stochastic runs are compared by
outcome, not step-by-step. Skipped if Node.js isn't installed.
"""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rlgym.agents import value_iteration
from rlgym.envs import CLIFF_MAP, DEFAULT_MAP, GridWorld

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js not installed")

PAGE = Path(__file__).resolve().parents[1] / "docs" / "index.html"
MAZE = ["S.#...", ".##.#.", "....#.", "#.#.#.", "..#...", "X...#G"]
CASES = [(DEFAULT_MAP, 0.0, 0.99), (DEFAULT_MAP, 0.2, 0.99), (CLIFF_MAP, 0.0, 1.0),
         (CLIFF_MAP, 0.1, 0.9), (MAZE, 0.3, 0.95)]


def run_js(body: str):
    html = PAGE.read_text()
    core = html[html.index("// BEGIN RLCORE"):html.index("// END RLCORE")]
    script = core + "\nconst out = (() => {" + body + "})();\nconsole.log(JSON.stringify(out));"
    res = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def test_page_has_core_markers():
    html = PAGE.read_text()
    assert html.count("// BEGIN RLCORE") == 1 and html.count("// END RLCORE") == 1


@pytest.mark.parametrize("grid,slip,gamma", CASES)
def test_transition_model_and_value_iteration_match_python(grid, slip, gamma):
    js = run_js(f"""
        const env = new RL.GridWorld({json.dumps(grid)}, {{slip: {slip}}});
        const vi = RL.valueIteration(env.P, env.nS, 4, {gamma});
        return {{P: env.P, V: vi.V, policy: vi.policy}};
    """)
    env = GridWorld(grid, slip_prob=slip)
    for s in range(env.observation_space.n):
        for a in range(4):
            py = [[p, ns, r, t] for p, ns, r, t in env.P[s][a]]
            assert len(py) == len(js["P"][s][a])
            for (pp, pns, pr, pt), (jp, jns, jr, jt) in zip(py, js["P"][s][a]):
                assert (pns, pr, pt) == (jns, jr, jt) and pp == pytest.approx(jp)

    V, policy, _ = value_iteration(env.P, env.observation_space.n, 4, gamma=gamma)
    np.testing.assert_allclose(js["V"], V, atol=1e-9)
    assert js["policy"] == policy.tolist()


def test_update_rules_match_hand_computed_values():
    js = run_js("""
        const q = new RL.TabularAgent("q", 2, 2, {alpha: 0.5, gamma: 0.9});
        q.Q[1] = [2, 4]; q.update(0, 0, 1, 1, false, 0);
        const sa = new RL.TabularAgent("sarsa", 2, 2, {alpha: 0.5, gamma: 0.9});
        sa.Q[1] = [2, 4]; sa.update(0, 0, 1, 1, false, 0);
        const term = new RL.TabularAgent("q", 2, 2, {alpha: 0.5, gamma: 0.9});
        term.Q[1] = [100, 100]; term.update(0, 1, 10, 1, true, null);
        let sarsaThrows = false;
        try { new RL.TabularAgent("sarsa", 2, 2).update(0, 0, -1, 1, false, null); } catch (e) { sarsaThrows = true; }
        const dq = [];
        for (let seed = 0; seed < 6; seed++) {
            const d = new RL.TabularAgent("double", 2, 2, {alpha: 1, gamma: 1}, RL.mulberry32(seed));
            d.QA[1] = [10, 0]; d.QB[1] = [1, 5]; d.update(0, 0, 1, 1, false);
            dq.push([d.QA[0][0], d.QB[0][0], d.Q[0][0]]);
        }
        return {q: q.Q[0][0], sarsa: sa.Q[0][0], term: term.Q[0][1], sarsaThrows, dq};
    """)
    assert js["q"] == pytest.approx(2.3)        # same numbers as tests/test_agents.py
    assert js["sarsa"] == pytest.approx(1.4)    # same numbers as tests/test_sarsa.py
    assert js["term"] == pytest.approx(5.0)
    assert js["sarsaThrows"]
    branches = set()
    for qa, qb, avg in js["dq"]:                 # same numbers as tests/test_double_q.py
        assert (qa, qb) in {(2.0, 0.0), (0.0, 1.0)}
        assert avg == pytest.approx((qa + qb) / 2)
        branches.add(qa != 0)
    assert branches == {True, False}


@pytest.mark.parametrize("kind", ["q", "sarsa", "double"])
def test_js_agents_learn_the_classic_map(kind):
    js = run_js(f"""
        const rng = RL.mulberry32(0);
        const env = new RL.GridWorld({json.dumps(DEFAULT_MAP)}, {{}}, rng);
        const agent = new RL.TabularAgent("{kind}", env.nS, 4, {{alpha: 0.3, gamma: 0.99, epsilon: 0.1}}, rng);
        const run = RL.makeRunner(env, agent);
        let episodes = 0;
        while (episodes < 500) if (run.step(true)) episodes++;
        let s = env.reset(), total = 0;
        for (;;) {{ const o = env.step(agent.argmaxRandom(agent.Q[s])); total += o.reward;
                   if (o.terminated || o.truncated) return {{total, success: o.isSuccess}}; s = o.obs; }}
    """)
    assert js["success"] and js["total"] == 5.0   # the 6-move shortest path, as in Python


def test_runner_hands_update_the_action_taken_next():
    js = run_js("""
        const env = new RL.GridWorld(["S.G"]);
        const script = [1, 0, 1, 1], calls = [];
        const agent = { act: () => script.shift(),
                        update: (s, a, r, s2, t, a2) => calls.push([a, t, a2]) };
        const run = RL.makeRunner(env, agent);
        while (!run.step(true)) {}
        return calls;
    """)
    taken = [a for a, _, _ in js]
    assert [na for _, _, na in js][:-1] == taken[1:]
    assert js[-1][1:] == [True, None]


def test_invalid_maps_rejected_like_python():
    js = run_js("""
        const bad = [["..", ".G"], ["SS", ".G"], ["S.", ".."]];
        return bad.map(g => { try { new RL.GridWorld(g); return false; } catch (e) { return true; } });
    """)
    assert js == [True, True, True]

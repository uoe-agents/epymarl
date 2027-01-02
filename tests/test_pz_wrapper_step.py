"""Tests for the end of an episode in the PettingZoo wrapper.

On the final step of an episode, PettingZoo has already removed all agents from
`env.agents`, but still returns their final observations, rewards,
terminations and truncations. The wrapper must report these, and must not
report a time-limit truncation as a termination.
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mpe2")
gym = pytest.importorskip("gymnasium")

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from envs.pz_wrapper import PZ_ENV_ID  # noqa: E402

MAX_CYCLES = 25


def test_truncation_is_not_reported_as_termination():
    from mpe2 import simple_spread_v4

    raw = simple_spread_v4.parallel_env(max_cycles=MAX_CYCLES)
    raw.reset(seed=0)
    env = gym.make(
        PZ_ENV_ID,
        module="mpe2.simple_spread_v4",
        max_cycles=MAX_CYCLES,
        disable_env_checker=True,
    ).unwrapped
    env.reset(seed=0)
    n_agents = env.n_agents

    for t in range(1, MAX_CYCLES + 1):
        _, raw_rewards, *_ = raw.step({agent: 0 for agent in raw.agents})
        obs, rewards, terminated, truncated, _ = env.step([0] * n_agents)
        if t < MAX_CYCLES:
            assert not terminated and not truncated

    # the final step is a time-limit truncation, not a termination
    assert terminated is False
    assert truncated is True
    # the final observations and rewards are reported, not dropped
    assert len(obs) == n_agents
    assert rewards == pytest.approx(list(raw_rewards.values()))
    assert any(r != 0 for r in rewards)


class _LeavingAgentsEnv:
    """Parallel env in which agents leave as given by `ends`.

    `ends[agent]` is (last step of the agent, "terminated" or "truncated").
    """

    def __init__(self, ends):
        self.ends = ends
        self.observation_spaces = {
            agent: gym.spaces.Box(0, 100, (2,), np.float32) for agent in ends
        }
        self.action_spaces = {agent: gym.spaces.Discrete(10) for agent in ends}

    @property
    def num_agents(self):
        return len(self.agents)

    def _obs(self):
        return {a: np.array([self.t, int(a)], np.float32) for a in self.agents}

    def reset(self, seed=None, options=None):
        self.t = 0
        self.agents = list(self.ends)
        return self._obs(), {agent: {} for agent in self.agents}

    def step(self, actions):
        assert set(actions) == set(self.agents)
        self.t += 1
        obs = self._obs()
        # the reward shows whose action was used for which agent
        rewards = {agent: float(actions[agent]) for agent in self.agents}
        terminated = {a: self.ends[a] == (self.t, "terminated") for a in self.agents}
        truncated = {a: self.ends[a] == (self.t, "truncated") for a in self.agents}
        infos = {agent: {} for agent in self.agents}
        self.agents = [a for a in self.agents if not (terminated[a] or truncated[a])]
        return obs, rewards, terminated, truncated, infos


@pytest.mark.parametrize(
    "ends, expected",
    [
        # (terminated, truncated) of the whole episode
        ([(3, "terminated")] * 3, (True, False)),
        ([(3, "truncated")] * 3, (False, True)),
        ([(3, "terminated"), (3, "truncated"), (3, "truncated")], (False, True)),
        ([(1, "terminated"), (2, "terminated"), (3, "terminated")], (True, False)),
        ([(1, "terminated"), (3, "truncated"), (3, "truncated")], (False, True)),
        ([(3, "truncated"), (1, "terminated"), (3, "terminated")], (False, True)),
        ([(3, "terminated"), (3, "terminated"), (1, "truncated")], (False, True)),
    ],
)
def test_agents_leave_before_the_end(monkeypatch, ends, expected):
    ends = {str(i): end for i, end in enumerate(ends)}
    module = SimpleNamespace(parallel_env=lambda: _LeavingAgentsEnv(ends))
    monkeypatch.setitem(sys.modules, "leaving_agents_env", module)
    env = gym.make(
        PZ_ENV_ID, module="leaving_agents_env", disable_env_checker=True
    ).unwrapped

    for _ in range(2):  # the second episode starts with all agents again
        obs, _ = env.reset()
        assert len(obs) == 3
        for t in range(1, 4):
            obs, rewards, terminated, truncated, _ = env.step([1, 2, 3])
            active = [t <= last_step for last_step, _ in ends.values()]
            assert rewards == [i + 1 if active[i] else 0 for i in range(3)]
            np.testing.assert_array_equal(
                obs, [[t, i] if active[i] else [0, 0] for i in range(3)]
            )
            assert (terminated, truncated) == (expected if t == 3 else (False, False))


class _FlagsBeforeLeavingEnv(_LeavingAgentsEnv):
    """Flags agent i as terminated at step i + 1, but keeps every agent until step 4."""

    def step(self, actions):
        assert set(actions) == set(self.agents)
        self.t += 1
        obs = self._obs()
        rewards = {agent: float(actions[agent]) for agent in self.agents}
        terminated = {a: self.t in (int(a) + 1, 4) for a in self.agents}
        truncated = {a: False for a in self.agents}
        infos = {agent: {} for agent in self.agents}
        if self.t == 4:
            self.agents = []
        return obs, rewards, terminated, truncated, infos


def test_episode_ends_when_the_agents_leave(monkeypatch):
    ends = {str(i): (4, "terminated") for i in range(3)}
    module = SimpleNamespace(parallel_env=lambda: _FlagsBeforeLeavingEnv(ends))
    monkeypatch.setitem(sys.modules, "flags_before_leaving_env", module)
    env = gym.make(
        PZ_ENV_ID, module="flags_before_leaving_env", disable_env_checker=True
    ).unwrapped

    env.reset()
    for t in range(1, 5):
        _, _, terminated, truncated, _ = env.step([1, 2, 3])
        assert (terminated, truncated) == ((True, False) if t == 4 else (False, False))

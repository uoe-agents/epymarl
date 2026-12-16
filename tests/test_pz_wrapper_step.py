"""Tests for the end of an episode in the PettingZoo wrapper.

On the final step of an episode, PettingZoo has already removed all agents from
`env.agents`, but still returns their final observations, rewards,
terminations and truncations. The wrapper must report these, and must not
report a time-limit truncation as a termination.
"""

from pathlib import Path
import sys

import pytest

pytest.importorskip("pettingzoo")
gym = pytest.importorskip("gymnasium")

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import envs.pz_wrapper  # noqa: E402,F401  (registers the pz-* envs)

MAX_CYCLES = 25


def test_truncation_is_not_reported_as_termination():
    from pettingzoo.mpe import simple_spread_v3

    raw = simple_spread_v3.parallel_env(max_cycles=MAX_CYCLES)
    raw.reset(seed=0)
    env = gym.make(
        "pz-mpe-simple-spread-v3",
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

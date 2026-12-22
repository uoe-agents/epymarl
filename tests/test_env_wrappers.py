"""Tests for the environment wrappers, built through EPyMARL's env registry as
the runners do."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from envs import REGISTRY as env_REGISTRY  # noqa: E402


def make_gymma(key, time_limit=25, pretrained_wrapper=None, **env_args):
    return env_REGISTRY["gymma"](
        key=key,
        time_limit=time_limit,
        pretrained_wrapper=pretrained_wrapper,
        seed=0,
        common_reward=True,
        reward_scalarisation="sum",
        **env_args,
    )


def _assert_rgb_frame(frame):
    assert isinstance(frame, np.ndarray)
    assert frame.ndim == 3 and frame.shape[2] == 3


def test_vmas_render_rgb_array():
    pytest.importorskip("vmas")
    env = make_gymma("vmas-navigation", render_mode="rgb_array")
    env.reset()
    _assert_rgb_frame(env.render())
    env.close()


def test_pettingzoo_render_rgb_array():
    pytest.importorskip("mpe2")
    env = make_gymma("pz:mpe2.simple_spread_v4", render_mode="rgb_array")
    env.reset()
    _assert_rgb_frame(env.render())
    env.close()


def test_pettingzoo_legacy_key_makes_same_env():
    pytest.importorskip("mpe2")
    with pytest.warns(FutureWarning):
        legacy = make_gymma("pz-mpe-simple-spread-v3")
    env = make_gymma("pz:mpe2.simple_spread_v4")
    assert legacy.n_agents == env.n_agents
    assert np.array_equal(legacy.reset(seed=0)[0], env.reset(seed=0)[0])
    legacy.close()
    env.close()


@pytest.mark.parametrize(
    "key,wrapper,n_agents",
    [
        ("pz:mpe2.simple_tag_v4", "PretrainedTag", 3),
        ("pz:mpe2.simple_adversary_v3", "PretrainedAdversary", 2),
    ],
)
def test_pretrained_wrapper_loads_and_steps(key, wrapper, n_agents):
    # The pretrained agent's checkpoint is loaded and it is removed from the
    # agents that EPyMARL controls
    pytest.importorskip("mpe2")
    env = make_gymma(key, pretrained_wrapper=wrapper)
    assert env.n_agents == n_agents
    obs, _ = env.reset(seed=0)
    assert len(obs) == n_agents
    for _ in range(3):
        obs, reward, *_ = env.step([0] * n_agents)
        assert len(obs) == n_agents
        assert np.isfinite(reward)
    env.close()


def test_gymma_get_obs_agent_matches_get_obs():
    pytest.importorskip("lbforaging")
    env = make_gymma("lbforaging:Foraging-8x8-2p-2f-coop-v3", time_limit=50)
    env.reset()
    for agent_id in range(env.n_agents):
        assert np.array_equal(env.get_obs_agent(agent_id), env.get_obs()[agent_id])
    env.close()


def test_smaclite_reset_returns_obs_and_info():
    pytest.importorskip("smaclite")
    env = env_REGISTRY["smaclite"](
        map_name="2s3z",
        seed=0,
        time_limit=120,
        common_reward=True,
        reward_scalarisation="sum",
    )
    obs, info = env.reset()
    assert isinstance(info, dict)
    assert len(obs) == env.n_agents
    for agent_obs, expected in zip(obs, env.get_obs()):
        assert np.array_equal(agent_obs, expected)
    env.close()

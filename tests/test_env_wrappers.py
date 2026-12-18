"""Tests for the environment wrappers, built through EPyMARL's env registry as
the runners do."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from envs import REGISTRY as env_REGISTRY  # noqa: E402


def make_gymma(key, time_limit=25, **env_args):
    return env_REGISTRY["gymma"](
        key=key,
        time_limit=time_limit,
        pretrained_wrapper=None,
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
    pytest.importorskip("pettingzoo.mpe")
    env = make_gymma("pz-mpe-simple-spread-v3", render_mode="rgb_array")
    env.reset()
    _assert_rgb_frame(env.render())
    env.close()

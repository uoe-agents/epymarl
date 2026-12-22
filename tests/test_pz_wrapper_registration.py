"""Tests for selecting PettingZoo environments with `pz:<module>` keys and the
deprecated `pz-<lib>-<env-name>` keys.

See https://github.com/uoe-agents/epymarl/issues/78 for the multi-digit versions.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

gym = pytest.importorskip("gymnasium")

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from envs.pz_wrapper import PZ_ENV_ID, pettingzoo_module  # noqa: E402


def test_module_key_is_used_as_is():
    assert pettingzoo_module("pz:mpe2.simple_spread_v4") == "mpe2.simple_spread_v4"
    assert (
        pettingzoo_module("pz:pettingzoo.sisl.multiwalker_v9")
        == "pettingzoo.sisl.multiwalker_v9"
    )


def test_other_keys_are_not_pettingzoo():
    assert pettingzoo_module("lbforaging:Foraging-8x8-2p-2f-coop-v3") is None
    assert pettingzoo_module("vmas-balance") is None


@pytest.mark.parametrize(
    "key,module",
    [
        ("pz-mpe-simple-spread-v3", "mpe2.simple_spread_v4"),
        ("pz-mpe-simple-tag-v3", "mpe2.simple_tag_v4"),
        ("pz-mpe-simple-speaker-listener-v4", "mpe2.simple_speaker_listener_v4"),
        ("pz-sisl-multiwalker-v9", "pettingzoo.sisl.multiwalker_v9"),
        # Issue #78: multi-digit versions must be kept
        (
            "pz-butterfly-knights-archers-zombies-v10",
            "pettingzoo.butterfly.knights_archers_zombies_v10",
        ),
    ],
)
def test_legacy_key_is_translated_with_warning(key, module):
    with pytest.warns(FutureWarning, match=f"pz:{module}"):
        assert pettingzoo_module(key) == module


@pytest.mark.parametrize(
    "key",
    ["pz-mpe-simple-spread-v3", "pz-mpe-simple-tag-v3", "pz-mpe-simple-adversary-v3"],
)
def test_legacy_mpe_keys_point_at_real_modules(key):
    pytest.importorskip("mpe2")
    with pytest.warns(FutureWarning):
        module = pettingzoo_module(key)
    assert importlib.util.find_spec(module) is not None, module


def test_mpe2_env_can_be_made_and_stepped():
    # End to end through the real entry point (envs.pz_wrapper:PettingZooWrapper)
    pytest.importorskip("mpe2")
    env = gym.make(PZ_ENV_ID, module="mpe2.simple_spread_v4", disable_env_checker=True)
    try:
        obs, _ = env.reset(seed=0)
        n_agents = env.unwrapped.n_agents
        assert len(obs) == n_agents
        actions = env.unwrapped.action_space.sample()
        obs, rewards, *_ = env.step(actions)
        assert len(obs) == n_agents
        assert len(rewards) == n_agents
    finally:
        env.close()


def test_missing_module_gives_helpful_error():
    with pytest.raises(ImportError, match="Could not import the PettingZoo"):
        gym.make(PZ_ENV_ID, module="no_such_package.some_env_v0")

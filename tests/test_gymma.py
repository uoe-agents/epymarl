import os
import sys

import gymnasium as gym
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from envs.gymma import GymmaWrapper  # noqa: E402


class _MultiDiscreteEnv(gym.Env):
    """Two agents: one with a MultiDiscrete([5, 2, 2]) and one with a Discrete(3) action space."""

    def __init__(self):
        self.n_agents = 2
        self.action_space = gym.spaces.Tuple(
            (gym.spaces.MultiDiscrete([5, 2, 2]), gym.spaces.Discrete(3))
        )
        self.observation_space = gym.spaces.Tuple(
            2 * (gym.spaces.Box(0, 1, (2,), dtype=np.float32),)
        )
        self.last_actions = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return tuple(np.zeros(2, dtype=np.float32) for _ in range(2)), {}

    def step(self, actions):
        self.last_actions = actions
        obs = tuple(np.zeros(2, dtype=np.float32) for _ in range(2))
        return obs, [0.0, 0.0], False, False, {}


gym.register("MultiDiscreteTest-v0", entry_point=_MultiDiscreteEnv)


@pytest.fixture
def env():
    env = GymmaWrapper(
        "MultiDiscreteTest-v0",
        time_limit=10,
        pretrained_wrapper=None,
        seed=0,
        common_reward=False,
        reward_scalarisation="sum",
    )
    env.reset()
    return env


def test_multidiscrete_is_flattened(env):
    assert env.get_total_actions() == 20
    assert env.get_avail_agent_actions(0) == 20 * [1]
    assert env.get_avail_agent_actions(1) == 3 * [1] + 17 * [0]


@pytest.mark.parametrize("flat_action", [0, 7, 19])
def test_multidiscrete_action_is_decoded(env, flat_action):
    env.step([flat_action, 2])
    decoded, discrete = env._env.unwrapped.last_actions

    assert list(decoded) == list(np.unravel_index(flat_action, (5, 2, 2)))
    assert discrete == 2

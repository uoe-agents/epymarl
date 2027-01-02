import importlib
import warnings

import gymnasium as gym
from gymnasium.spaces import Tuple
import numpy as np

# PettingZoo environments are selected with `env_args.key="pz:<module>"`, where
# `<module>` is the import path of any module with a PettingZoo `parallel_env`,
# e.g. "pz:mpe2.simple_spread_v4" or "pz:pettingzoo.sisl.multiwalker_v9".
PZ_KEY_PREFIX = "pz:"
# All PettingZoo environments are made through this one Gymnasium ID, with the
# module passed as a keyword argument
PZ_ENV_ID = "epymarl/PettingZoo-v0"

# Packages that the legacy keys `pz-<lib>-<env-name>` refer to. The multi-agent
# particle environments (MPE) moved from `pettingzoo.mpe` into the mpe2 package.
_LEGACY_PACKAGES = {"mpe": "mpe2"}
# Legacy MPE environments that mpe2 1.2 released under a new version. With their
# default arguments, the new versions behave exactly like the old ones.
_LEGACY_MODULES = {
    "mpe2.simple_spread_v3": "mpe2.simple_spread_v4",
    "mpe2.simple_tag_v3": "mpe2.simple_tag_v4",
}


def pettingzoo_module(key):
    """Returns the module path of a PettingZoo environment key, or None if the key
    does not refer to a PettingZoo environment.

    Supports `pz:<module>` keys and, with a deprecation warning, the legacy
    `pz-<lib>-<env-name>` keys (e.g. "pz-mpe-simple-spread-v3").
    """
    if key.startswith(PZ_KEY_PREFIX):
        return key[len(PZ_KEY_PREFIX) :]
    if key.startswith("pz-"):
        lib, _, env_name = key[len("pz-") :].partition("-")
        package = _LEGACY_PACKAGES.get(lib, f"pettingzoo.{lib}")
        module = f"{package}.{env_name.replace('-', '_')}"
        module = _LEGACY_MODULES.get(module, module)
        warnings.warn(
            f"The environment key '{key}' is deprecated, use '{PZ_KEY_PREFIX}{module}' instead",
            FutureWarning,
        )
        return module
    return None


def _zeros_like(obs):
    if isinstance(obs, dict):
        return {key: _zeros_like(value) for key, value in obs.items()}
    return np.zeros_like(obs)


class PettingZooWrapper(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 5,
    }

    def __init__(self, module, **kwargs):
        try:
            env = importlib.import_module(module)
        except ImportError as e:
            raise ImportError(
                f"Could not import the PettingZoo environment module '{module}': {e}. "
                "Is the package that provides it installed (e.g. `pip install mpe2` for MPE)?"
            ) from e
        self._env = env.parallel_env(**kwargs)
        self._env.reset()

        # All agents in a fixed order. `self._env.agents` only holds those that are
        # still in the episode
        self.agents = list(self._env.agents)
        self.n_agents = len(self.agents)
        self.last_obs = None
        self.terminated_agents = set()

        self.action_space = Tuple(
            tuple([self._env.action_spaces[k] for k in self.agents])
        )
        self.observation_space = Tuple(
            tuple([self._env.observation_spaces[k] for k in self.agents])
        )

    def reset(self, *args, **kwargs):
        obs, info = self._env.reset(*args, **kwargs)
        obs = tuple([obs[k] for k in self.agents])
        self.last_obs = obs
        self.terminated_agents = set()
        return obs, info

    def render(self):
        # PettingZoo envs take no arguments in render(), the render mode is set
        # on construction (e.g. by adding `render_mode` to `env_args`)
        return self._env.render()

    def step(self, actions):
        # Index the step results by the agents that acted in this step. On the
        # final step of an episode, PettingZoo has already removed all agents
        # from `self._env.agents`, but the returned dicts still hold their final
        # observations, rewards, terminations and truncations.
        acting_agents = list(self._env.agents)
        # An agent can leave before the episode ends (e.g. a killed archer). Its
        # actions are dropped, and it gets zero observations and rewards from then on.
        dict_actions = {
            agent: action
            for agent, action in zip(self.agents, actions)
            if agent in acting_agents
        }
        observations, rewards, dones, truncated, infos = self._env.step(dict_actions)
        obs = tuple(
            [
                observations[k] if k in acting_agents else _zeros_like(last_obs)
                for k, last_obs in zip(self.agents, self.last_obs)
            ]
        )
        rewards = [rewards[k] if k in acting_agents else 0.0 for k in self.agents]

        # The episode is over once no agent is left. It is a termination if every
        # agent terminated, in this step or before, and a truncation otherwise.
        self.terminated_agents.update(k for k in acting_agents if dones[k])
        episode_over = all(dones[k] or truncated[k] for k in acting_agents)
        done = episode_over and len(self.terminated_agents) == self.n_agents
        truncated = episode_over and (
            not done or all(truncated[k] for k in acting_agents)
        )
        info = {
            f"{k}_{key}": value
            for k in acting_agents
            for key, value in infos[k].items()
        }
        self.last_obs = obs
        return obs, rewards, done, truncated, info

    def close(self):
        return self._env.close()


gym.register(PZ_ENV_ID, entry_point="envs.pz_wrapper:PettingZooWrapper")

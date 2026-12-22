import importlib
import warnings

import gymnasium as gym
from gymnasium.spaces import Tuple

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

        self.n_agents = self._env.num_agents
        self.last_obs = None

        self.action_space = Tuple(
            tuple([self._env.action_spaces[k] for k in self._env.agents])
        )
        self.observation_space = Tuple(
            tuple([self._env.observation_spaces[k] for k in self._env.agents])
        )

    def reset(self, *args, **kwargs):
        obs, info = self._env.reset(*args, **kwargs)
        obs = tuple([obs[k] for k in self._env.agents])
        self.last_obs = obs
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
        agents = list(self._env.agents)
        dict_actions = {}
        for agent, action in zip(agents, actions):
            dict_actions[agent] = action

        observations, rewards, dones, truncated, infos = self._env.step(dict_actions)

        obs = tuple([observations[k] for k in agents])
        rewards = [rewards[k] for k in agents]
        done = all([dones[k] for k in agents])
        truncated = all([truncated[k] for k in agents])
        info = {
            f"{k}_{key}": value for k in agents for key, value in infos[k].items()
        }
        self.last_obs = obs
        return obs, rewards, done, truncated, info

    def close(self):
        return self._env.close()


gym.register(PZ_ENV_ID, entry_point="envs.pz_wrapper:PettingZooWrapper")

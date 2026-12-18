from pathlib import Path
import importlib
import re

import gymnasium as gym
from gymnasium.spaces import Tuple

import pettingzoo


class PettingZooWrapper(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 5,
    }

    def __init__(self, lib_name, env_name, **kwargs):
        env = importlib.import_module(f"pettingzoo.{lib_name}.{env_name}")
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


# Import all files within the pettingzoo library that look like environment
# modules (`<name>_v<version>.py`). The version may have several digits, e.g.
# `knights_archers_zombies_v11.py`, so a single-character glob (`*_v?.py`)
# silently dropped these envs.
envs = (
    p
    for p in Path(pettingzoo.__path__[0]).glob("*/*.py")
    if re.search(r"_v\d+\.py$", p.name)
)
for e in envs:
    name = e.stem.replace("_", "-")
    lib = e.parent.stem
    filename = e.stem

    gymkey = f"pz-{lib}-{name}"
    gym.register(
        gymkey,
        entry_point="envs.pz_wrapper:PettingZooWrapper",
        kwargs={
            "lib_name": lib,
            "env_name": filename,
        },
    )

"""Tests for how terminations and truncations end up in the batch and masks.

By default, the episode runner must store only real terminations as
`terminated`, so that time-limit truncations keep their bootstrap. With
`truncation_as_termination=True`, every episode end is stored as terminal.
`build_masks` must turn the stored batch into the masks the learners use.
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from components.transforms import OneHot  # noqa: E402
from envs import REGISTRY as env_REGISTRY  # noqa: E402
from envs.multiagentenv import MultiAgentEnv  # noqa: E402
from runners.episode_runner import EpisodeRunner  # noqa: E402
from utils.rl_utils import build_masks  # noqa: E402

N_AGENTS = 2
N_ACTIONS = 3
EPISODE_LIMIT = 5


class EndingEnv(MultiAgentEnv):
    """Ends after `ep_len` steps in the way given by `ending`."""

    def __init__(self, ep_len, ending, **kwargs):
        self.n_agents = N_AGENTS
        self.episode_limit = EPISODE_LIMIT
        self.ep_len = ep_len
        self.ending = ending
        self.t = 0

    def step(self, actions):
        self.t += 1
        terminated = truncated = False
        info = {}
        if self.t == self.ep_len:
            if self.ending == "terminated":
                terminated = True
            elif self.ending == "truncated":
                truncated = True
            elif self.ending == "both":
                terminated = truncated = True
        return self.get_obs(), 1.0, terminated, truncated, info

    def get_obs(self):
        return [th.full((2,), float(self.t)).numpy() for _ in range(N_AGENTS)]

    def get_obs_size(self):
        return 2

    def get_state(self):
        return th.full((4,), float(self.t)).numpy()

    def get_state_size(self):
        return 4

    def get_avail_actions(self):
        return [[1] * N_ACTIONS for _ in range(N_AGENTS)]

    def get_total_actions(self):
        return N_ACTIONS

    def reset(self, seed=None, options=None):
        self.t = 0
        return self.get_obs(), {}

    def render(self):
        pass

    def close(self):
        pass

    def seed(self, seed=None):
        pass

    def save_replay(self):
        pass


class ZeroMAC:
    action_selector = SimpleNamespace()

    def init_hidden(self, batch_size):
        pass

    def select_actions(self, batch, t_ep, t_env, test_mode=False, bs=slice(None)):
        return th.zeros(1, N_AGENTS, dtype=th.long)


@pytest.fixture(autouse=True)
def register_env():
    env_REGISTRY["ending_env"] = lambda **kwargs: EndingEnv(**kwargs)
    yield
    del env_REGISTRY["ending_env"]


def _run_episode(ep_len, ending, truncation_as_termination=False):
    args = SimpleNamespace(
        batch_size_run=1,
        env="ending_env",
        env_args={"ep_len": ep_len, "ending": ending},
        common_reward=True,
        reward_scalarisation="sum",
        device="cpu",
        render=False,
        test_nepisode=10**9,
        runner_log_interval=10**9,
        truncation_as_termination=truncation_as_termination,
    )
    logger = SimpleNamespace(log_stat=lambda *args, **kwargs: None)
    runner = EpisodeRunner(args, logger)
    scheme = {
        "state": {"vshape": 4},
        "obs": {"vshape": 2, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {
            "vshape": (N_ACTIONS,),
            "group": "agents",
            "dtype": th.int,
        },
        "terminated": {"vshape": (1,), "dtype": th.uint8},
        "reward": {"vshape": (1,)},
    }
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=N_ACTIONS)])}
    runner.setup(scheme, {"agents": N_AGENTS}, preprocess, ZeroMAC())
    return runner.run(test_mode=False)


# (truncation_as_termination, ep_len, ending, stored terminated flag at the last
# transition)
CASES = [
    # default: only real terminations are stored as terminal
    (False, 3, "terminated", 1),
    (False, 3, "truncated", 0),
    (False, EPISODE_LIMIT, "truncated", 0),
    (False, EPISODE_LIMIT, "both", 1),
    # opt-in: every episode end is stored as terminal
    (True, 3, "terminated", 1),
    (True, 3, "truncated", 1),
    (True, EPISODE_LIMIT, "truncated", 1),
    (True, EPISODE_LIMIT, "both", 1),
]


@pytest.mark.parametrize("flag,ep_len,ending,stored", CASES)
def test_runner_stores_terminations(flag, ep_len, ending, stored):
    batch = _run_episode(ep_len, ending, truncation_as_termination=flag)
    terminated = batch["terminated"][0, :, 0].tolist()
    expected = [0] * (EPISODE_LIMIT + 1)
    expected[ep_len - 1] = stored
    assert terminated == expected


@pytest.mark.parametrize("flag,ep_len,ending,stored", CASES)
def test_build_masks_on_runner_batch(flag, ep_len, ending, stored):
    batch = _run_episode(ep_len, ending, truncation_as_termination=flag)
    valid_mask, bootstrap_mask = build_masks(batch)
    assert valid_mask.shape == bootstrap_mask.shape == (1, EPISODE_LIMIT, 1)

    # every transition of the episode is valid, the final-observation slot and
    # padding are not
    expected_valid = [1.0] * ep_len + [0.0] * (EPISODE_LIMIT - ep_len)
    assert valid_mask[0, :, 0].tolist() == expected_valid

    # bootstrap from the next state everywhere except after a real termination
    expected_bootstrap = list(expected_valid)
    if stored:
        expected_bootstrap[ep_len - 1] = 0.0
    assert bootstrap_mask[0, :, 0].tolist() == expected_bootstrap


def test_build_masks_matches_previous_mask_for_terminations():
    # For terminated episodes, valid_mask equals the mask the learners used to
    # compute inline from `filled` and the shifted `terminated` flag.
    batch = _run_episode(3, "terminated")
    terminated = batch["terminated"][:, :-1].float()
    old_mask = batch["filled"][:, :-1].float()
    old_mask[:, 1:] = old_mask[:, 1:] * (1 - terminated[:, :-1])
    valid_mask, _ = build_masks(batch)
    assert th.equal(valid_mask, old_mask)

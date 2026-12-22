"""Tests that the SMAC and SMACv2 wrappers report time-limit cutoffs as truncations.

SMAC has no truncation flag: on reaching its time limit it returns
`terminated=True` and, only with `continuing_episode=True`, also sets
`info["episode_limit"]=True`. The wrappers translate this into Gymnasium's
terminated/truncated semantics. The wrapped SMAC env is replaced by a stub, so
these tests need the smac/smacv2 packages but not StarCraft II.
"""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class StubSMAC:
    """Returns a fixed SMAC-style step result `(reward, terminated, info)`."""

    def __init__(self, terminated, info):
        self.terminated = terminated
        self.info = info

    def step(self, actions):
        return 1.0, self.terminated, dict(self.info)

    def get_obs(self):
        return []


def _wrapper_classes():
    classes = []
    try:
        from envs.smac_wrapper import SMACWrapper

        classes.append(pytest.param(SMACWrapper, id="smac"))
    except ImportError:
        classes.append(
            pytest.param(None, id="smac", marks=pytest.mark.skip("smac missing"))
        )
    try:
        from envs.smacv2_wrapper import SMACv2Wrapper

        classes.append(pytest.param(SMACv2Wrapper, id="smacv2"))
    except ImportError:
        classes.append(
            pytest.param(None, id="smacv2", marks=pytest.mark.skip("smacv2 missing"))
        )
    return classes


# (SMAC terminated, SMAC info, expected terminated, expected truncated)
CASES = [
    pytest.param(False, {}, False, False, id="running"),
    pytest.param(True, {"battle_won": True}, True, False, id="battle_end"),
    # continuing_episode=False (default): the time limit ends the task
    pytest.param(True, {"battle_won": False}, True, False, id="timeout_terminal"),
    # continuing_episode=True: the time limit is a truncation
    pytest.param(
        True,
        {"battle_won": False, "episode_limit": True},
        False,
        True,
        id="timeout_continuing",
    ),
]


@pytest.mark.parametrize("wrapper_cls", _wrapper_classes())
@pytest.mark.parametrize("smac_terminated,info,terminated,truncated", CASES)
def test_smac_wrapper_reports_truncations(
    wrapper_cls, smac_terminated, info, terminated, truncated
):
    wrapper = object.__new__(wrapper_cls)  # skip __init__, which starts SC2
    wrapper.env = StubSMAC(smac_terminated, info)
    _, _, out_terminated, out_truncated, out_info = wrapper.step([0])
    assert out_terminated == terminated
    assert out_truncated == truncated
    assert out_info == info  # info is passed through unchanged

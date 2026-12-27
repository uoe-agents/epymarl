"""Resuming QMIX must not leave the target mixer at its initial weights."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch as th
import yaml

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from controllers import REGISTRY as mac_REGISTRY  # noqa: E402
from learners.q_learner import QLearner  # noqa: E402


@pytest.mark.parametrize("algorithm", ["qmix", "qmix_ns"])
def test_load_models_syncs_targets(tmp_path, algorithm):
    config = yaml.safe_load((SRC / "config/default.yaml").read_text())
    config.update(yaml.safe_load((SRC / f"config/algs/{algorithm}.yaml").read_text()))
    config.update(use_cuda=False, n_agents=2, n_actions=3, state_shape=4)
    args = SimpleNamespace(**config)
    scheme = {"obs": {"vshape": 2}}

    def make_learner():
        mac = mac_REGISTRY[args.mac](scheme, {"agents": args.n_agents}, args)
        return QLearner(mac, scheme, None, args)

    saved = make_learner()
    with th.no_grad():
        for param in saved.params:
            param.fill_(0.5)
    saved.save_models(tmp_path)

    resumed = make_learner()
    resumed.load_models(tmp_path)
    # Online updates must not change either target until the next scheduled sync.
    with th.no_grad():
        for param in resumed.params:
            param.zero_()
    th.testing.assert_close(
        resumed.target_mac.agent.state_dict(), saved.mac.agent.state_dict()
    )
    th.testing.assert_close(resumed.target_mixer.state_dict(), saved.mixer.state_dict())

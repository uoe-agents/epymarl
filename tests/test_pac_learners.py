"""Tests for saving, loading and moving the networks of the PAC learners.

A loaded checkpoint must restore all networks and optimisers, and `cuda()` must
move all networks to the GPU, including the state-value networks.
"""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch as th
import yaml

# All PAC critics are imported together, so both algorithms need these
pytest.importorskip("einops")
pytest.importorskip("torch_scatter")

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from controllers import REGISTRY as mac_REGISTRY  # noqa: E402
from learners import REGISTRY as le_REGISTRY  # noqa: E402

N_AGENTS = 3
N_ACTIONS = 4

NETWORKS = {
    "pac_ns": ["mac", "critic", "target_critic", "state_value"],
    "pac_dcg_ns": [
        "mac",
        "critic",
        "target_critic",
        "state_value",
        "state_value_target",
    ],
}
OPTIMISERS = {
    "pac_ns": ["agent_optimiser", "critic_optimiser"],
    "pac_dcg_ns": ["agent_optimiser", "critic_optimiser", "state_value_optimiser"],
}

all_algs = pytest.mark.parametrize("alg", NETWORKS)


def make_learner(alg, seed):
    config = {}
    for name in ["default", f"algs/{alg}"]:
        config.update(yaml.safe_load((SRC / "config" / f"{name}.yaml").read_text()))
    config.update(n_agents=N_AGENTS, n_actions=N_ACTIONS, use_cuda=False)
    args = SimpleNamespace(**config)
    scheme = {
        "state": {"vshape": 6},
        "obs": {"vshape": 5},
        "actions_onehot": {"vshape": (N_ACTIONS,)},
    }
    th.manual_seed(seed)
    mac = mac_REGISTRY[args.mac](scheme, None, args)
    return le_REGISTRY[args.learner](mac, scheme, Mock(), args)


def parameters(learner, network):
    return list(getattr(learner, network).parameters())


def same_parameters(learner1, network1, learner2, network2):
    params1, params2 = parameters(learner1, network1), parameters(learner2, network2)
    return len(params1) == len(params2) > 0 and all(
        th.equal(p1, p2) for p1, p2 in zip(params1, params2)
    )


def take_optimiser_steps(learner, alg):
    """Takes a step with random gradients, so that the optimisers have a state."""
    for name in OPTIMISERS[alg]:
        optimiser = getattr(learner, name)
        for group in optimiser.param_groups:
            for p in group["params"]:
                p.grad = th.randn_like(p)
        optimiser.step()


@all_algs
def test_checkpoint_restores_networks_and_optimisers(alg, tmp_path):
    saved, loaded = make_learner(alg, seed=0), make_learner(alg, seed=1)
    take_optimiser_steps(saved, alg)
    saved.save_models(tmp_path)
    loaded.load_models(tmp_path)

    for network in NETWORKS[alg]:
        # Target networks are not saved, but restored from the main networks
        source = {
            "target_critic": "critic",
            "state_value_target": "state_value",
        }.get(network, network)
        assert same_parameters(loaded, network, saved, source), network
    for name in OPTIMISERS[alg]:
        saved_state = getattr(saved, name).state_dict()["state"]
        loaded_state = getattr(loaded, name).state_dict()["state"]
        assert saved_state.keys() == loaded_state.keys() != set(), name
        for i in saved_state:
            assert th.equal(saved_state[i]["exp_avg"], loaded_state[i]["exp_avg"]), name
    loaded.logger.console_logger.warning.assert_not_called()


@all_algs
def test_checkpoint_without_state_value_network_loads_with_warning(alg, tmp_path):
    saved, loaded = make_learner(alg, seed=0), make_learner(alg, seed=1)
    saved.save_models(tmp_path)
    for path in tmp_path.glob("state_value*"):
        path.unlink()
    loaded.load_models(tmp_path)

    assert same_parameters(loaded, "mac", saved, "mac")
    assert same_parameters(loaded, "critic", saved, "critic")
    loaded.logger.console_logger.warning.assert_called_once()


@all_algs
def test_hard_target_update_copies_critic(alg):
    learner = make_learner(alg, seed=0)
    take_optimiser_steps(learner, alg)
    assert not same_parameters(learner, "target_critic", learner, "critic")
    learner._update_targets_hard()
    assert same_parameters(learner, "target_critic", learner, "critic")


@all_algs
def test_cuda_moves_all_networks(alg, monkeypatch):
    # Use the meta device in place of the GPU, so that the test runs without one
    monkeypatch.setattr(th.nn.Module, "cuda", lambda self, device=None: self.to("meta"))
    monkeypatch.setattr(th.Tensor, "cuda", lambda self: self.to("meta"))
    learner = make_learner(alg, seed=0)
    learner.cuda()

    for network in NETWORKS[alg]:
        assert all(p.is_meta for p in parameters(learner, network)), network

"""Regression tests for PettingZoo environment registration.

See https://github.com/uoe-agents/epymarl/issues/78
"""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

pettingzoo = pytest.importorskip("pettingzoo")
gym = pytest.importorskip("gymnasium")

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import envs.pz_wrapper  # noqa: E402,F401  (registers the pz-* envs)


def _pz_specs():
    return {
        key: spec
        for key, spec in gym.envs.registry.items()
        if key.startswith("pz-")
    }


def test_multi_digit_version_env_is_registered():
    # Issue #78: `*_v?.py` dropped envs with a multi-digit version suffix.
    # Checked against an independent expectation, not the implementation's glob.
    multi_digit = [
        k for k in _pz_specs()
        if re.fullmatch(r"pz-butterfly-knights-archers-zombies-v\d{2,}", k)
    ]
    assert multi_digit, "knights_archers_zombies (v10+) is not registered"


def test_registered_envs_point_at_real_env_modules():
    # Every registered key must resolve to an importable pettingzoo env module
    # path. Catches wrong `lib_name`s (e.g. nested test/example_envs files) and
    # over-matching of non-env modules (e.g. record_video.py).
    bad = []
    for key, spec in _pz_specs().items():
        kw = spec.kwargs
        assert re.search(r"_v\d+$", kw["env_name"]), key
        module = f"pettingzoo.{kw['lib_name']}.{kw['env_name']}"
        try:
            found = importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:
            found = False
        if not found:
            bad.append(f"{key} -> {module}")
    assert not bad, f"Registered envs with no importable module: {bad}"


def test_multi_digit_env_can_be_made_and_stepped():
    # End to end through the real entry point (envs.pz_wrapper:PettingZooWrapper).
    pytest.importorskip("pygame")
    key = next(
        k for k in sorted(_pz_specs())
        if k.startswith("pz-butterfly-knights-archers-zombies-v")
    )
    env = gym.make(key, disable_env_checker=True)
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

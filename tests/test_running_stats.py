"""Only transitions, including the last one, contribute to running statistics."""

from pathlib import Path
import sys

import pytest
import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from components.standarize_stream import RunningMeanStd  # noqa: E402
from utils.rl_utils import build_masks  # noqa: E402


@pytest.mark.parametrize("features", [1, 2])
@pytest.mark.parametrize("terminal", [False, True])
def test_running_stats_ignore_padding(features, terminal):
    # One transition in the first episode, three in the second.
    batch = {
        "filled": th.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]).unsqueeze(-1),
        "terminated": th.tensor([[terminal, 0, 0, 0], [0, 0, 1, 0]]).unsqueeze(-1),
    }
    mask, _ = build_masks(batch)
    values = th.arange(6 * features, dtype=th.float32).reshape(2, 3, features)
    values[0, 1:] = float("nan")
    expected = RunningMeanStd(shape=(features,))
    actual = RunningMeanStd(shape=(features,))
    for offset in (0, 10):
        expected.update(th.cat([values[0, :1], values[1]]) + offset)
        actual.update(values + offset, mask[..., 0])
        assert actual.count == expected.count
        th.testing.assert_close(actual.mean, expected.mean)
        th.testing.assert_close(actual.var, expected.var)


def test_running_stats_empty_and_singleton():
    stats = RunningMeanStd(shape=(1,))
    values = th.tensor([[7.0], [0.0]])
    count = stats.count
    stats.update(values, th.tensor([0, 0]))
    assert stats.count == count
    stats.update(values, th.tensor([1, 0]))
    assert stats.count == count + 1
    assert th.isfinite(stats.var).all()
    assert stats.mean.item() == pytest.approx(7.0 / (count + 1))

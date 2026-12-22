"""
Taken from: https://github.com/semitable/fast-marl
"""

import torch
from typing import Tuple


class RunningMeanStd(object):
    def __init__(self, epsilon: float = 1e-4, shape: Tuple[int, ...] = (), device="cpu"):
        """
        https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
        """
        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        self.count = epsilon

    def update(self, arr, mask=None):
        """Select valid rows before reducing, keeping the last (feature) axis."""
        if mask is not None:
            arr = arr[mask.bool()]
        arr = arr.reshape(-1, arr.size(-1))
        batch_count = arr.shape[0]
        if batch_count == 0:
            return
        batch_mean = torch.mean(arr, dim=0)
        # A single valid transition has no within-batch variation.
        batch_var = torch.var(arr, dim=0, unbiased=batch_count > 1)
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count: int):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = (
            m_a
            + m_b
            + torch.square(delta)
            * self.count
            * batch_count
            / (self.count + batch_count)
        )
        new_var = m_2 / (self.count + batch_count)

        new_count = batch_count + self.count

        self.mean = new_mean
        self.var = new_var
        self.count = new_count
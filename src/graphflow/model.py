"""Denoisers: estimates of p(z_1^k = 1 | z_t, t, c) for every edge k.

The sampler and the exact Euler chain use a denoiser through two members:
``source``, the source of the path it was trained or built for, and
``posterior(state, time, available, condition)``, which returns the edge
probabilities (n, K) of n graphs at one time. ``EdgeDenoiser`` is the
network. ``IdealDenoiser`` is the exact posterior of known target
distributions, the best that any network trained on them can learn.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .data import Dataset
from .path import check_source, edge_posterior


def network_inputs(state, time, available, condition):
    """Float32 tensors (state, time, available, condition) for the network.

    ``time`` is one value for all rows or one value per row.
    """
    rows = len(state)
    time = np.broadcast_to(np.asarray(time, dtype=np.float32), (rows,))
    return (
        torch.from_numpy(state.astype(np.float32)),
        torch.from_numpy(time.copy()),
        torch.from_numpy(available.astype(np.float32)),
        torch.from_numpy(condition.astype(np.float32)),
    )


class EdgeDenoiser(torch.nn.Module):
    """Multilayer perceptron from (z_t, t, available, c) to K edge logits.

    The inputs are concatenated: the graph and the mask of available edges
    as 0/1 vectors, the time, and the condition standardised with the mean
    and spread of the training conditions (buffers set by
    ``fit_condition_scale``), so callers pass raw features. ``source`` is
    stored because the posterior depends on it: sampling has to start from
    the source that the network was trained with.
    """

    def __init__(self, edges, condition_size, source, hidden=128, layers=2):
        super().__init__()
        self.edges = edges
        self.condition_size = condition_size
        self.source = check_source(source)
        self.register_buffer("condition_mean", torch.zeros(condition_size))
        self.register_buffer("condition_scale", torch.ones(condition_size))
        sizes = [2 * edges + 1 + condition_size] + [hidden] * layers
        blocks = []
        for size_in, size_out in zip(sizes[:-1], sizes[1:]):
            blocks += [torch.nn.Linear(size_in, size_out), torch.nn.ReLU()]
        self.network = torch.nn.Sequential(
            *blocks, torch.nn.Linear(sizes[-1], edges)
        )

    def fit_condition_scale(self, condition):
        """Store the mean and standard deviation of training conditions.

        A constant feature keeps scale 1: it is only centred, because it
        carries no information that a scale could preserve.
        """
        spread = condition.std(axis=0)
        scale = np.where(spread > 0, spread, 1.0)
        self.condition_mean.copy_(torch.from_numpy(condition.mean(axis=0)))
        self.condition_scale.copy_(torch.from_numpy(scale))

    def forward(self, state, time, available, condition):
        """Logits (n, K) from the tensors made by ``network_inputs``."""
        condition = (condition - self.condition_mean) / self.condition_scale
        inputs = torch.cat([state, time[:, None], available, condition], 1)
        return self.network(inputs)

    def posterior(self, state, time, available, condition):
        """Edge probabilities (n, K) as a numpy array, for the sampler.

        Only the network knows its widths: a condition of one column would
        broadcast against a wider scale without an error.
        """
        widths = (state.shape[1], condition.shape[1])
        if widths != (self.edges, self.condition_size):
            raise ValueError(
                f"The network takes {self.edges} edges and conditions of "
                f"size {self.condition_size}, got {widths}"
            )
        with torch.no_grad():
            logits = self(*network_inputs(state, time, available, condition))
        return torch.sigmoid(logits).double().numpy()


@dataclass(frozen=True)
class IdealDenoiser:
    """Exact posterior p(z_1^k = 1 | z_t) for the samples of ``data``.

    A query row is matched to the sample with the same condition vector, so
    the conditions in ``data`` must be distinct. This posterior minimises
    the training loss on these targets: sampling with it shows the error of
    the Euler scheme alone, and comparing it with a trained network shows
    the error of learning.
    """

    data: Dataset
    source: str

    def __post_init__(self):
        if not isinstance(self.data, Dataset):
            raise TypeError("data must be a Dataset")
        check_source(self.source)
        if len(np.unique(self.data.condition, axis=0)) < len(self.data):
            raise ValueError(
                "Conditions of an ideal denoiser must be distinct: a "
                "condition has to select one target distribution"
            )

    def posterior(self, state, time, available, condition):
        """Edge probabilities (n, K) of the samples matched by condition."""
        if condition.shape[1] != self.data.condition_size:
            raise ValueError(
                f"condition must have {self.data.condition_size} columns, "
                f"got {condition.shape[1]}"
            )
        # The sampler repeats a condition for every draw; comparing only the
        # distinct ones keeps memory at (distinct rows) x (known samples).
        unique, inverse = np.unique(condition, axis=0, return_inverse=True)
        known = self.data.condition
        match = np.all(unique[:, None, :] == known[None, :, :], axis=2)
        if not np.all(match.any(axis=1)):
            raise ValueError("A condition is not one of the known samples")
        sample = match.argmax(axis=1)[inverse.reshape(-1)]
        if available.shape != (len(sample), self.data.edges) or np.any(
            available != self.data.available[sample]
        ):
            raise ValueError(
                "Available edges differ from those of the known sample"
            )
        return edge_posterior(
            state,
            time,
            self.data.targets[sample],
            self.data.target_weights[sample],
            available,
            self.source,
        )

"""Training of the network by cross-entropy on points of the path.

A training point is a sample i, a target graph z_1 drawn from its candidate
graphs by their weights, a source graph z_0, a time t ~ U(0, 1) and the
graph z_t of the path between z_0 and z_1. The loss is the cross-entropy of
p_theta(z_1^k = 1 | z_t, t, c_i) against z_1^k, summed over the available
edges; its minimiser is the posterior p(z_1^k = 1 | z_t, t, c_i).

Validation uses path points drawn once, so the validation loss is a fixed
function of the weights and early stopping does not react to new draws.
"""

import copy
from dataclasses import dataclass

import numpy as np
import torch

from .data import Dataset
from .model import EdgeDenoiser, network_inputs
from .path import draw_path, draw_source, draw_targets


@dataclass(frozen=True)
class TrainingSettings:
    """Network size and optimiser settings.

    Training stops after ``epochs`` passes over the samples, or earlier when
    the validation loss has not decreased for ``patience`` epochs. Every
    validation sample contributes ``validation_draws`` fixed path points.
    They have to be many: the loss differs little between late epochs, and
    a noisy estimate picks the kept epoch at random.
    """

    hidden: int = 128
    layers: int = 2
    learning_rate: float = 1e-3
    batch_size: int = 128
    epochs: int = 1000
    patience: int = 50
    validation_draws: int = 64

    def __post_init__(self):
        for name in (
            "hidden",
            "layers",
            "batch_size",
            "epochs",
            "patience",
            "validation_draws",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive int, got {value}")
        if not self.learning_rate > 0:
            raise ValueError("The learning rate must be positive")


@dataclass(frozen=True)
class TrainingResult:
    """The network with its weights after ``best_epoch`` and the mean loss
    of every epoch on the training and validation samples."""

    model: EdgeDenoiser
    train_loss: np.ndarray
    validation_loss: np.ndarray
    best_epoch: int


def denoising_loss(logits, target, available):
    """Cross-entropy summed over available edges and averaged over rows.

    ``logits`` (n, K) are those of p_theta(z_1^k = 1); ``target`` and
    ``available`` are boolean tensors (n, K). An unavailable edge adds
    nothing and gets no gradient: its value is fixed, so it is not learned.
    """
    per_edge = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target.float(), reduction="none"
    )
    return torch.where(available, per_edge, 0.0).sum(dim=1).mean()


def path_points(data, rows, source, rng):
    """Network inputs, z_1 and the mask: one path point per row index."""
    available = data.available[rows]
    target = draw_targets(data.targets[rows], data.target_weights[rows], rng)
    start = draw_source(source, available, rng)
    time = rng.random(len(rows))
    state = draw_path(start, target, time, rng)
    inputs = network_inputs(state, time, available, data.condition[rows])
    return inputs, torch.from_numpy(target), torch.from_numpy(available)


def _loss(model, points):
    inputs, target, available = points
    return denoising_loss(model(*inputs), target, available)


def train_denoiser(
    train, validation, source, settings=TrainingSettings(), seed=0
):
    """Fit an ``EdgeDenoiser`` with Adam on the CPU.

    The returned weights are those of the epoch with the lowest validation
    loss. The seed fixes the initial weights, the order of samples and all
    draws, so the same arguments give the same result.
    """
    for name, data in (("train", train), ("validation", validation)):
        if not isinstance(data, Dataset):
            raise TypeError(f"{name} must be a Dataset")
    if (validation.edges, validation.condition_size) != (
        train.edges,
        train.condition_size,
    ):
        raise ValueError(
            "Training and validation data differ in edges or condition size"
        )
    train_rng, validation_rng = np.random.default_rng(seed).spawn(2)
    # A private copy of torch's generator: the seed fixes the initial
    # weights, and the caller's global generator stays as it was.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = EdgeDenoiser(
            train.edges,
            train.condition_size,
            source,
            settings.hidden,
            settings.layers,
        )
    model.fit_condition_scale(train.condition)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    repeated = np.repeat(np.arange(len(validation)), settings.validation_draws)
    fixed_points = path_points(validation, repeated, source, validation_rng)
    train_loss, validation_loss = [], []
    best_epoch, best_state = 0, None
    for epoch in range(settings.epochs):
        order = train_rng.permutation(len(train))
        total = 0.0
        for first in range(0, len(order), settings.batch_size):
            rows = order[first : first + settings.batch_size]
            loss = _loss(model, path_points(train, rows, source, train_rng))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        train_loss.append(total / len(train))
        with torch.no_grad():
            validation_loss.append(_loss(model, fixed_points).item())
        if epoch == 0 or validation_loss[-1] < validation_loss[best_epoch]:
            best_epoch, best_state = epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= settings.patience:
            break
    model.load_state_dict(best_state)
    return TrainingResult(
        model, np.array(train_loss), np.array(validation_loss), best_epoch
    )

"""Graphs over candidate edges and the samples whose graphs are forecast.

A graph is a boolean vector over K candidate edges. ``available`` marks the
edges that exist for a sample; the other edges are absent in every graph of
that sample. Arrays enter the package through the checks below, so a wrong
type or shape fails at the boundary with a message that names the array.
"""

from dataclasses import dataclass

import numpy as np

# Weights that come from float32 computations sum to one only approximately.
WEIGHT_TOLERANCE = 1e-6


def check_boolean(name, array, ndim):
    """Return ``array`` if it is a boolean numpy array of ``ndim`` dims."""
    if not isinstance(array, np.ndarray) or array.dtype != np.bool_:
        kind = getattr(array, "dtype", type(array).__name__)
        raise TypeError(f"{name} must be a boolean numpy array, got {kind}")
    if array.ndim != ndim:
        raise ValueError(
            f"{name} must have {ndim} dimensions, got shape {array.shape}"
        )
    return array


def check_real(name, array, ndim):
    """Return ``array`` if it is a finite float numpy array of ``ndim`` dims.

    Integer arrays are rejected as well, so that a mask or a graph passed
    in place of real values fails here and not deep inside a computation.
    """
    if not isinstance(array, np.ndarray) or not np.issubdtype(
        array.dtype, np.floating
    ):
        kind = getattr(array, "dtype", type(array).__name__)
        raise TypeError(f"{name} must be a float numpy array, got {kind}")
    if array.ndim != ndim:
        raise ValueError(
            f"{name} must have {ndim} dimensions, got shape {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


@dataclass(frozen=True)
class Dataset:
    """Samples, each with a condition and a distribution over target graphs.

    ``condition`` (N, d) float describes a sample, ``available`` (N, K) bool
    marks its edges, ``targets`` (N, M, K) bool are M candidate graphs and
    ``target_weights`` (N, M) their probabilities, summing to one per
    sample. A known graph is one candidate of weight 1; a posterior over
    graphs is several candidates; an unused slot has weight 0.
    """

    condition: np.ndarray
    available: np.ndarray
    targets: np.ndarray
    target_weights: np.ndarray

    def __post_init__(self):
        condition = check_real("condition", self.condition, 2)
        available = check_boolean("available", self.available, 2)
        targets = check_boolean("targets", self.targets, 3)
        weights = check_real("target_weights", self.target_weights, 2)
        samples, edges = available.shape
        if samples == 0:
            raise ValueError("A dataset needs at least one sample")
        if len(condition) != samples:
            raise ValueError(
                f"condition has {len(condition)} rows, available has {samples}"
            )
        if targets.shape[0] != samples or targets.shape[2] != edges:
            raise ValueError(
                f"targets must have shape ({samples}, M, {edges}), got "
                f"{targets.shape}"
            )
        if weights.shape != targets.shape[:2]:
            raise ValueError(
                f"target_weights must have shape {targets.shape[:2]}, got "
                f"{weights.shape}"
            )
        if np.any(weights < 0):
            raise ValueError("Target weights must be non-negative")
        if np.any(np.abs(weights.sum(axis=1) - 1.0) > WEIGHT_TOLERANCE):
            raise ValueError("Target weights of every sample must sum to one")
        if np.any(targets & ~available[:, None, :]):
            raise ValueError("A target graph contains an unavailable edge")

    def __len__(self):
        return len(self.available)

    @property
    def edges(self):
        return self.available.shape[1]

    @property
    def condition_size(self):
        return self.condition.shape[1]


def _binary_powers(count):
    """Weights of the bits: the first edge is the highest, as in graphmh."""
    return 1 << np.arange(count - 1, -1, -1)


def all_graphs(available):
    """Every graph on the available edges, ordered as binary numbers.

    Graphs with an unavailable edge are left out: no sample produces them,
    and the exact laws of the package are vectors over this list.
    """
    available = check_boolean("available", available, 1)
    count = int(available.sum())
    codes = np.arange(2**count)
    graphs = np.zeros((2**count, len(available)), dtype=bool)
    graphs[:, available] = (codes[:, None] & _binary_powers(count)) > 0
    return graphs


def graph_frequencies(graphs, available):
    """Share of each graph of ``all_graphs(available)`` among the rows."""
    graphs = check_boolean("graphs", graphs, 2)
    available = check_boolean("available", available, 1)
    if graphs.shape[1] != len(available):
        raise ValueError(
            f"graphs have {graphs.shape[1]} edges, available has "
            f"{len(available)}"
        )
    if np.any(graphs & ~available):
        raise ValueError("A graph contains an unavailable edge")
    count = int(available.sum())
    codes = graphs[:, available].astype(int) @ _binary_powers(count)
    return np.bincount(codes, minlength=2**count) / len(graphs)


def total_variation(first, second):
    """Half the L1 distance between two distributions over the same graphs."""
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape:
        raise ValueError(
            f"Distributions have shapes {first.shape} and {second.shape}"
        )
    return 0.5 * float(np.abs(first - second).sum())

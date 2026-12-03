"""Training the flow network on the collection and forecasting graphs.

A configuration fixes the source of the path (full, empty or random),
beta (how often the target is the true graph), the seed, and whether the
condition vector carries the removal gains. A forecast runs D Euler chains
of N steps for a sample: the most frequent final graph is the forecast,
and one whole chain that ends in it is the sequence of forecast graphs.

A sample outside the collection must get the simplest model, not a wild
graph: the fallback rule (``rule_outcome``) returns the empty graph when
the sample is unlike the training samples (novelty) or when the forecast
does not beat the empty graph in J.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from graphflow import most_frequent_graph, sample_trajectories, train_denoiser

from .evaluate import objective, positions
from .features import dataset

# Forecast streams are seeded by (seed, FORECAST, sample), apart from the
# streams that graphflow draws from the training seed.
FORECAST = 1
# Rows of queries per block of the distance matrix, to bound its memory.
DISTANCE_BLOCK = 512


@dataclass(frozen=True)
class Configuration:
    """What a network learns: path source, beta, seed and the condition
    vector (with the removal gains or without).

    beta is the probability that the target of a training point is the
    true graph G° of its sample; otherwise the target is one of the
    sample's stored sampler draws, all draws equally likely. A fresh
    target is drawn for every point (features.training_targets gives
    the probabilities, graphflow's draw_targets draws).
    """

    source: str
    beta: float
    seed: int
    removal: bool = False

    @property
    def name(self):
        gains = " +gains" if self.removal else ""
        return f"{self.source} beta={self.beta:g}{gains}"


@dataclass(frozen=True)
class ForecastSettings:
    steps: int = 32
    draws: int = 200


@dataclass(frozen=True)
class Forecast:
    """Forecasts of n samples: the most frequent final graph (n, K), its
    share among the draws, one chain (n, N + 1, K) that ends in it and the
    final graphs of all draws (n, D, K)."""

    graph: np.ndarray
    frequency: np.ndarray
    chain: np.ndarray
    finals: np.ndarray


def train(
    arrays, conditions, train_rows, validation_rows, configuration, settings
):
    """Network trained on ``train_rows``, stopped early on
    ``validation_rows`` (indices into the collection arrays)."""
    return train_denoiser(
        dataset(arrays, conditions, train_rows, configuration.beta),
        dataset(arrays, conditions, validation_rows, configuration.beta),
        configuration.source,
        settings,
        seed=configuration.seed,
    )


def forecast(model, conditions, available, samples, seed, settings):
    """Forecast of each sample: ``conditions`` (n, d) and ``available``
    (n, K) describe them, ``samples`` are their indices in the collection.

    Each sample draws from its own stream (seed, FORECAST, sample), so its
    forecast does not depend on the samples forecast with it.
    """
    graphs, shares, chains, finals = [], [], [], []
    for condition, mask, sample in zip(conditions, available, samples):
        rng = np.random.default_rng([seed, FORECAST, int(sample)])
        states = sample_trajectories(
            model,
            condition[None],
            mask[None],
            settings.steps,
            settings.draws,
            rng,
        ).states[0]
        graph, share = most_frequent_graph(states[:, -1])
        ending = np.flatnonzero(np.all(states[:, -1] == graph, axis=1))
        graphs.append(graph)
        shares.append(share)
        # Copies, so that the states of every chain are not kept alive.
        chains.append(states[ending[0]].copy())
        finals.append(states[:, -1].copy())
    return Forecast(
        np.array(graphs), np.array(shares), np.array(chains), np.array(finals)
    )


def standard_scale(reference):
    """Mean and standard deviation of the reference rows; a constant
    column keeps the scale 1, as in graphflow's EdgeDenoiser."""
    spread = reference.std(axis=0)
    return reference.mean(axis=0), np.where(spread > 0, spread, 1.0)


def nearest_distances(reference, queries):
    """Euclidean distance from every query to its nearest reference row,
    both standardised with the mean and spread of the reference rows."""
    mean, scale = standard_scale(reference)
    reference = (reference - mean) / scale
    queries = (queries - mean) / scale
    return np.concatenate(
        [
            cdist(queries[first : first + DISTANCE_BLOCK], reference).min(1)
            for first in range(0, len(queries), DISTANCE_BLOCK)
        ]
    )


def rule_outcome(result, rows, arrays, losses):
    """The fallback rule on the samples ``rows`` that the job ``result``
    forecast: both checks and the returned graph, which is the forecast if
    the sample is like the training samples and the forecast beats the
    empty graph in J, the empty graph otherwise. ``losses`` are the tables
    of J (evaluate.py)."""
    at = positions(result.job.forecast, rows)
    graphs = result.forecast.graph[at]
    available = arrays["available"][rows]
    j_forecast = objective(losses[rows], graphs, available)
    j_empty = objective(losses[rows], np.zeros_like(graphs), available)
    novel = result.distances[at] > result.threshold
    beats_empty = j_empty > j_forecast
    return {
        "graph": graphs,
        "frequency": result.forecast.frequency[at],
        "distance": result.distances[at],
        "novel": novel,
        "j_forecast": j_forecast,
        "j_empty": j_empty,
        "beats_empty": beats_empty,
        "returned": np.where((beats_empty & ~novel)[:, None], graphs, False),
    }


def firing(outcome):
    """Shares of samples where each check and the rule fire."""
    return {
        "novel": float(outcome["novel"].mean()),
        "not_beating_empty": float((~outcome["beats_empty"]).mean()),
        "fired": float((outcome["novel"] | ~outcome["beats_empty"]).mean()),
    }

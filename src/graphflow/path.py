"""The mixture probability path from a source graph to a target graph.

Given a source graph z_0 and a target graph z_1, every edge of z_t is taken
from z_1 with probability t and from z_0 otherwise, independently of the
other edges (the mixture path of Gat et al., 2024, with kappa_t = t). At
t = 0 the graph is the source, at t = 1 the target.

Each source draws its edges independently: "full" has every available edge,
"empty" none, "random" each available edge with probability 1/2. Hence the
probability of z_t given z_1 is a product over edges,

    P(z_t = z | z_1 = g) = prod_k [t [z^k = g^k] + (1 - t) P(z_0^k = z^k)],

which gives the exact law of z_t and, by Bayes' rule over the candidate
target graphs, the exact posterior p(z_1^k = 1 | z_t) that the network
learns.
"""

import numpy as np

from .data import all_graphs, check_boolean, check_real

SOURCES = ("full", "empty", "random")
_SOURCE_EDGE_PROBABILITY = {"full": 1.0, "empty": 0.0, "random": 0.5}


def check_source(source):
    """Return ``source`` if it names one of ``SOURCES``."""
    if source not in _SOURCE_EDGE_PROBABILITY:
        raise ValueError(f"Unknown source {source!r}; use one of {SOURCES}")
    return source


def check_time(time):
    """Return ``time`` as an array if every value lies in [0, 1]."""
    time = np.asarray(time, dtype=float)
    if not np.all((time >= 0) & (time <= 1)):
        raise ValueError(f"Time must lie in [0, 1], got {time}")
    return time


def source_edge_probability(source, available):
    """Probability that the source graph has an edge; 0 where unavailable."""
    probability = _SOURCE_EDGE_PROBABILITY[check_source(source)]
    return np.where(available, probability, 0.0)


def draw_source(source, available, rng):
    """One source graph z_0 per row of ``available`` (n, K)."""
    edge_probability = source_edge_probability(source, available)
    # rng.random() lies in [0, 1): "full" always passes, "empty" never.
    return rng.random(available.shape) < edge_probability


def draw_targets(targets, weights, rng):
    """One target graph per row: candidate m with probability weights[m].

    ``targets`` (n, M, K) are the candidates and ``weights`` (n, M) their
    probabilities, as in ``Dataset``.
    """
    cumulative = np.cumsum(weights, axis=1)
    # Scaling by the row total keeps the point below the last boundary, so a
    # rounding error in the total cannot select a candidate of weight zero.
    point = rng.random(len(weights)) * cumulative[:, -1]
    choice = (point[:, None] >= cumulative).sum(axis=1)
    return targets[np.arange(len(targets)), choice]


def draw_path(start, target, time, rng):
    """z_t: every edge from ``target`` with probability t, else from ``start``.

    ``start`` and ``target`` are (n, K); ``time`` is one value or one per row.
    """
    from_target = rng.random(start.shape) < np.reshape(time, (-1, 1))
    return np.where(from_target, target, start)


def path_likelihood(state, time, targets, edge_probability):
    """P(z_t = state | z_1 = candidate) for every row and candidate.

    ``state`` (n, K), ``targets`` (n, M, K) and the source's
    ``edge_probability`` (n, K); leading dimensions of size one broadcast.
    """
    source_value = np.where(state, edge_probability, 1.0 - edge_probability)
    factors = (
        time * (state[:, None, :] == targets)
        + (1.0 - time) * source_value[:, None, :]
    )
    return factors.prod(axis=2)


def source_distribution(source, available):
    """Exact law of the source graph over ``all_graphs(available)``."""
    graphs = all_graphs(available)
    edge_probability = source_edge_probability(source, available)
    return np.where(graphs, edge_probability, 1.0 - edge_probability).prod(1)


def path_distribution(time, targets, weights, available, source):
    """Exact law of z_t over ``all_graphs(available)`` for one sample.

    ``targets`` (M, K) and ``weights`` (M,) give the target distribution.
    The vector has 2^(number of available edges) entries: small K only.
    """
    time = float(check_time(time))
    graphs = all_graphs(available)
    edge_probability = source_edge_probability(source, available)
    likelihood = path_likelihood(
        graphs, time, targets[None], edge_probability[None]
    )
    return likelihood @ weights


def edge_posterior(state, time, targets, weights, available, source):
    """Exact p(z_1^k = 1 | z_t = state) for every row and edge.

    ``state`` (n, K) holds the graphs z_t, ``targets`` (n, M, K) and
    ``weights`` (n, M) the target distribution of each row, ``available``
    (n, K) its edges. Bayes' rule gives p(g | z_t) as proportional to
    weight(g) P(z_t | z_1 = g); summing it over the candidates g that have
    edge k gives the result.

    The full and empty sources cannot produce every graph, yet an Euler step
    can reach such a graph, because it draws the edges independently. There
    the posterior is taken as the limit for a source that is replaced by
    the random one with probability eps -> 0. The limit equals the usual
    posterior where z_t has positive probability, and the random-source
    posterior where it has none.
    """
    state = check_boolean("state", state, 2)
    available = check_boolean("available", available, 2)
    targets = check_boolean("targets", targets, 3)
    weights = check_real("weights", weights, 2)
    if available.shape != state.shape or targets.shape[2] != state.shape[1]:
        raise ValueError(
            f"state {state.shape}, available {available.shape} and targets "
            f"{targets.shape} must agree in the number of edges and rows"
        )
    if np.any(state & ~available):
        raise ValueError("A graph contains an unavailable edge")
    if np.any(targets & ~available[:, None, :]):
        raise ValueError("A target graph contains an unavailable edge")
    time = float(check_time(time))
    joint = weights * path_likelihood(
        state, time, targets, source_edge_probability(source, available)
    )
    random_joint = weights * path_likelihood(
        state, time, targets, source_edge_probability("random", available)
    )
    unreachable = joint.sum(axis=1) == 0
    joint = np.where(unreachable[:, None], random_joint, joint)
    total = joint.sum(axis=1)
    # Only at t = 1 is a graph outside the targets impossible for every
    # source: the target law has no mass on it, so no posterior exists.
    if np.any(total == 0):
        graph = state[np.argmax(total == 0)].astype(int)
        raise ValueError(
            f"Graph {graph} has probability 0 at t = {time}; it is not one "
            "of the target graphs, so the posterior is undefined"
        )
    return np.einsum("nm,nmk->nk", joint / total[:, None], targets)

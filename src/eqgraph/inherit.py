"""Weights along a sequence of graphs that keep the values of persisting
edges: L* = data error + a regulariser towards the previous weights.

Step n fits the graph G_n of the sequence, child by child:

    w_n = argmin over w on the edges of G_n of
          ||y - X w||^2 / s^2 + strength * ||w - w_{n-1}||^2,

where w_{n-1} holds the weights of the previous step; an edge that appears
starts from zero and an absent edge has weight zero. The first term is
chi2 of the graph, as in J. Setting the gradient to zero gives

    (X'X / s^2 + strength I) w = X'y / s^2 + strength w_{n-1}.

The first graph has nothing to inherit and gets least squares. strength = 0
gives the least-squares weights of every graph; a large strength keeps the
weights of persisting edges and holds new ones near zero. While the graph
stays the same, every step moves the weights towards least squares again.
"""

import numpy as np

from .library import CHILDREN, child_edges
from .scoring import TARGET


def regression_moments(rows, variance):
    """Gram matrices [X y]'[X y] of the children in the slots of the
    cosine features (six terms, then the target), and s^2 of each child.

    ``rows`` and ``variance`` are those of a ``SampleScorer``; a child that
    the sample lacks keeps zeros.
    """
    gram = np.zeros((len(CHILDREN), TARGET + 1, TARGET + 1))
    noise = np.zeros(len(CHILDREN))
    for index, child in enumerate(CHILDREN):
        if child not in rows:
            continue
        part = rows[child]
        slots = [child_edges(child).index(edge) for edge in part.edges]
        slots.append(TARGET)
        columns = np.column_stack([part.X, part.y])
        gram[index][np.ix_(slots, slots)] = columns.T @ columns
        noise[index] = variance[child]
    return gram, noise


def inherited_weights(chain, gram, variance, strength):
    """Weights (len(chain), K) of every graph of ``chain`` (len(chain), K).

    ``gram`` and ``variance`` come from ``regression_moments``.
    """
    if not strength >= 0:
        raise ValueError(f"The strength must be non-negative, got {strength}")
    chain = np.asarray(chain, dtype=bool)
    weights = np.zeros(chain.shape)
    previous = np.zeros(chain.shape[1])
    for step, graph in enumerate(chain):
        for index, child in enumerate(CHILDREN):
            edges = child_edges(child)
            slots = [slot for slot, edge in enumerate(edges) if graph[edge]]
            if not slots:
                continue
            if not variance[index] > 0:
                raise ValueError(
                    f"The graph enters {child}_t; the sample lacks it"
                )
            present = [edges[slot] for slot in slots]
            moments = gram[index] / variance[index]
            pull = strength if step > 0 else 0.0
            matrix = moments[np.ix_(slots, slots)] + pull * np.eye(len(slots))
            vector = moments[slots, TARGET] + pull * previous[present]
            weights[step, present] = np.linalg.solve(matrix, vector)
        previous = weights[step]
    return weights


def least_squares_weights(graph, gram, variance):
    """Least-squares weights of one graph from the same moments."""
    return inherited_weights(np.asarray(graph)[None], gram, variance, 0.0)[0]


def relative_change(weights, reference):
    """||weights - reference|| / ||reference||; zero when both vanish."""
    scale = np.linalg.norm(reference)
    change = np.linalg.norm(np.asarray(weights) - reference)
    if scale == 0:
        return 0.0 if change == 0 else np.inf
    return float(change / scale)


def strength_curve(chains, moments, strengths):
    """For every strength, the relative change of the final weights of each
    chain from least squares: median, 90th percentile and maximum.
    ``moments`` holds a (gram, variance) pair per chain."""
    curve = []
    for strength in strengths:
        changes = np.array(
            [
                relative_change(
                    inherited_weights(chain, gram, variance, strength)[-1],
                    least_squares_weights(chain[-1], gram, variance),
                )
                for chain, (gram, variance) in zip(chains, moments)
            ]
        )
        curve.append(
            {
                "strength": strength,
                "median": float(np.median(changes)),
                "p90": float(np.quantile(changes, 0.9)),
                "max": float(changes.max()),
            }
        )
    return curve


def choose_strength(curve, limit, statistic="max"):
    """The largest strength whose ``statistic`` of the change of the final
    weights stays below ``limit``."""
    allowed = [
        point["strength"] for point in curve if point[statistic] < limit
    ]
    if not allowed:
        raise ValueError(f"No strength keeps the final weights within {limit}")
    return max(allowed)

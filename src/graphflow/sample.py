"""Euler sampling of the jump process that carries the source to the target.

With the posterior p(z_1^k | z_t), edge k jumps with the velocity
u_t^k(x | z) = (p(z_1^k = x | z) - [z^k = x]) / (1 - t) (Gat et al., 2024).
One Euler step of size h gives edge k the law [z^k = x] + h u_t^k(x | z):
with probability h / (1 - t) the edge is redrawn from p(z_1^k | z_t), and
otherwise it keeps its value, independently of the other edges. With
t_n = n / N and h = 1 / N this probability is 1 / (N - n); at the last
step it is exactly 1: every edge is redrawn independently from its
posterior marginal.

``sample_trajectories`` runs the chain on random draws.
``euler_distributions`` propagates the exact law of the same chain over all
graphs, for small K. Both take the step from ``euler_schedule`` and the
denoiser output from ``_checked_posterior``, so they apply one scheme.
"""

from dataclasses import dataclass

import numpy as np

from .data import all_graphs, check_boolean, check_real
from .path import draw_source, source_distribution


def euler_schedule(steps):
    """Times t_n = n / N for n = 0..N and redraw probabilities for n < N.

    The probability h / (1 - t_n) is written as 1 / (N - n): the last one is
    exactly 1 and no step divides by 1 - t = 0.
    """
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    index = np.arange(steps + 1)
    return index / steps, 1.0 / (steps - index[:-1])


@dataclass(frozen=True)
class Trajectories:
    """Euler chains: ``states[i, j, n]`` is draw j of sample i at
    ``times[n]``."""

    times: np.ndarray
    states: np.ndarray


def _checked_posterior(denoiser, state, time, available, condition):
    """The denoiser's edge probabilities, checked, zero on unavailable edges.

    Both the sampler and the exact chain call this function, so the zeroing
    here keeps unavailable edges absent whatever the denoiser returns.
    """
    posterior = np.asarray(
        denoiser.posterior(state, time, available, condition), dtype=float
    )
    if posterior.shape != state.shape:
        raise ValueError(
            f"The denoiser returned shape {posterior.shape}, expected "
            f"{state.shape}"
        )
    # The comparisons are False for NaN, so NaN is rejected as well.
    if not np.all((posterior >= 0) & (posterior <= 1)):
        raise ValueError("The denoiser returned probabilities outside [0, 1]")
    return np.where(available, posterior, 0.0)


def sample_trajectories(denoiser, condition, available, steps, draws, rng):
    """Run ``draws`` Euler chains for every sample and keep every state.

    ``condition`` (B, d) and ``available`` (B, K) describe B samples. The
    chains start from source graphs of the denoiser's source.
    """
    condition = check_real("condition", condition, 2)
    available = check_boolean("available", available, 2)
    if len(condition) != len(available):
        raise ValueError(
            f"condition has {len(condition)} rows, available has "
            f"{len(available)}"
        )
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError(f"draws must be a positive integer, got {draws!r}")
    times, jumps = euler_schedule(steps)
    samples, edges = available.shape
    rows_available = np.repeat(available, draws, axis=0)
    rows_condition = np.repeat(condition, draws, axis=0)
    states = np.empty((samples * draws, steps + 1, edges), dtype=bool)
    states[:, 0] = draw_source(denoiser.source, rows_available, rng)
    for step, jump in enumerate(jumps):
        state = states[:, step]
        posterior = _checked_posterior(
            denoiser, state, times[step], rows_available, rows_condition
        )
        redraw = rng.random(state.shape) < jump
        drawn = rng.random(state.shape) < posterior
        states[:, step + 1] = np.where(redraw, drawn, state)
    return Trajectories(
        times, states.reshape(samples, draws, steps + 1, edges)
    )


def euler_matrix(graphs, posterior, jump):
    """Transition probabilities of one Euler step between all ``graphs``.

    ``graphs`` (S, K) and ``posterior`` (S, K), the edge probabilities at
    each graph. Edge k keeps its value with probability 1 - jump and is
    drawn from Bernoulli(posterior[k]) with probability jump, independently
    over edges, so each entry is a product over edges.
    """
    # Axis 0 is the current graph, axis 1 the next one, axis 2 the edge.
    keep = graphs[:, None, :] == graphs[None, :, :]
    one = posterior[:, None, :]
    drawn = np.where(graphs[None, :, :], one, 1.0 - one)
    return np.prod((1.0 - jump) * keep + jump * drawn, axis=2)


def euler_distributions(denoiser, condition, available, steps):
    """Exact law of the Euler chain of one sample at every time n / N.

    ``condition`` (d,) and ``available`` (K,) describe the sample. Returns
    (N + 1, S) over ``all_graphs(available)``: the source law, then the law
    after each step. Each step builds an S x S matrix with S = 2^(number of
    available edges) from an S x S x K array: 8 K 4^K bytes, 80 MB at
    K = 10. The function is meant for small K.
    """
    condition = check_real("condition", condition, 1)
    available = check_boolean("available", available, 1)
    graphs = all_graphs(available)
    rows_available = np.broadcast_to(available, graphs.shape)
    rows_condition = np.broadcast_to(condition, (len(graphs), len(condition)))
    times, jumps = euler_schedule(steps)
    laws = [source_distribution(denoiser.source, available)]
    for time, jump in zip(times, jumps):
        posterior = _checked_posterior(
            denoiser, graphs, time, rows_available, rows_condition
        )
        laws.append(laws[-1] @ euler_matrix(graphs, posterior, jump))
    return np.array(laws)


def most_frequent_graph(graphs):
    """The most frequent row of ``graphs`` (D, K) and its share.

    Ties go to the graph that comes first in binary order.
    """
    graphs = check_boolean("graphs", graphs, 2)
    unique, counts = np.unique(graphs, axis=0, return_counts=True)
    best = int(np.argmax(counts))
    return unique[best], counts[best] / len(graphs)

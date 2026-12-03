"""Exact checks of the method on the cube {0,1}^3: no draws, no network.

The probability path, the posterior and the Euler chain are compared with
independent computations: Bayes' rule summed over every source and target
graph, the forward equation of the jump process, and the target law.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pytest

from graphflow import (
    SOURCES,
    Dataset,
    IdealDenoiser,
    all_graphs,
    edge_posterior,
    euler_distributions,
    euler_matrix,
    euler_schedule,
    path_distribution,
    total_variation,
)

ALL = np.ones(3, dtype=bool)
# Mass on 000 and 111 only: the edges are as dependent as they can be, and
# a sampler that treats them independently lands on the six other graphs.
TWINS = np.array([[0, 0, 0], [1, 1, 1]], dtype=bool), np.array([0.5, 0.5])
# Three graphs with two edges each: the full source cannot reach graphs
# with fewer than two edges, the empty source cannot reach 111.
PAIRS = (
    np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=bool),
    np.array([0.2, 0.3, 0.5]),
)
CONDITION = np.zeros(1)


def ideal(target, source, available=ALL):
    graphs, weights = target
    data = Dataset(
        CONDITION[None], available[None], graphs[None], weights[None]
    )
    return IdealDenoiser(data, source)


def posterior_at_every_graph(target, source, time):
    graphs, weights = target
    states = all_graphs(ALL)
    rows = len(states)
    return edge_posterior(
        states,
        time,
        np.broadcast_to(graphs, (rows, *graphs.shape)),
        np.broadcast_to(weights, (rows, len(weights))),
        np.broadcast_to(ALL, states.shape),
        source,
    )


def final_distances(denoiser, target, counts):
    exact = path_distribution(1.0, *target, ALL, denoiser.source)
    return np.array(
        [
            total_variation(
                euler_distributions(denoiser, CONDITION, ALL, steps)[-1],
                exact,
            )
            for steps in counts
        ]
    )


def test_schedule_ends_with_a_certain_redraw_and_never_divides_by_zero():
    # With N = 3, h / (1 - t) rounds the last probability below 1.
    with np.errstate(all="raise"):
        for steps in (1, 3, 32, 2000):
            times, jumps = euler_schedule(steps)
            assert times[0] == 0 and times[-1] == 1
            assert jumps[-1] == 1.0
            assert np.all((jumps > 0) & (jumps <= 1))
            np.testing.assert_allclose(
                jumps, (1 / steps) / (1 - times[:-1]), rtol=1e-12
            )
    for steps in (0, -3, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            euler_schedule(steps)


def test_euler_matrix_entries_by_hand():
    graphs = all_graphs(np.ones(2, dtype=bool))
    posterior = np.tile([0.3, 0.8], (4, 1))
    matrix = euler_matrix(graphs, posterior, 0.5)
    # From 00, edge 1 stays 0 with probability 0.5 + 0.5 * 0.7 and edge 2
    # with probability 0.5 + 0.5 * 0.2.
    assert matrix[0, 0] == pytest.approx(0.85 * 0.6)
    assert matrix[0, 3] == pytest.approx(0.15 * 0.4)
    # From 11: edge 1 drops to 0 only when redrawn, w.p. 0.5 * 0.7.
    assert matrix[3, 1] == pytest.approx(0.35 * 0.9)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("target", [TWINS, PAIRS], ids=["twins", "pairs"])
def test_path_runs_from_the_source_to_the_target(source, target):
    start = path_distribution(0.0, *target, ALL, source)
    end = path_distribution(1.0, *target, ALL, source)
    edge = {"full": 1.0, "empty": 0.0, "random": 0.5}[source]
    expected_start = np.where(all_graphs(ALL), edge, 1 - edge).prod(axis=1)
    expected_end = np.zeros(8)
    np.add.at(expected_end, target[0] @ [4, 2, 1], target[1])
    np.testing.assert_allclose(start, expected_start)
    np.testing.assert_allclose(end, expected_end)
    for time in (0.1, 0.5, 0.9):
        law = path_distribution(time, *target, ALL, source)
        assert law.min() >= 0 and law.sum() == pytest.approx(1.0)


def bayes_posterior(state, time, target, source_law):
    """p(z_1^k = 1 | z_t = state), summed over every pair (z_0, z_1)."""
    numerator, total = np.zeros(3), 0.0
    for start, start_weight in zip(all_graphs(ALL), source_law):
        for graph, weight in zip(*target):
            from_target = np.where(state == graph, time, 0.0)
            from_start = np.where(state == start, 1 - time, 0.0)
            joint = start_weight * weight * np.prod(from_target + from_start)
            numerator += joint * graph
            total += joint
    return numerator / total


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("target", [TWINS, PAIRS], ids=["twins", "pairs"])
def test_posterior_is_bayes_rule_over_sources_and_targets(source, target):
    """Graphs that the source cannot reach get the eps -> 0 limit of a
    source replaced by the random one with probability eps."""
    eps = 1e-12
    law = {
        "full": np.eye(8)[7],
        "empty": np.eye(8)[0],
        "random": np.full(8, 1 / 8),
    }[source]
    law = (1 - eps) * law + eps / 8
    for time in (0.0, 0.3, 0.7, 0.95):
        posterior = posterior_at_every_graph(target, source, time)
        expected = [
            bayes_posterior(state, time, target, law)
            for state in all_graphs(ALL)
        ]
        np.testing.assert_allclose(posterior, expected, atol=1e-8)


def rate_matrix(posterior, time):
    """Jump rates u_t^k(x | z) = (p(z_1^k = x | z) - [z^k = x]) / (1 - t)."""
    graphs = all_graphs(ALL)
    rates = np.zeros((8, 8))
    for row, col in product(range(8), repeat=2):
        changed = np.flatnonzero(graphs[row] != graphs[col])
        if len(changed) == 1:
            edge = changed[0]
            value = posterior[row, edge]
            to_one = graphs[col, edge]
            rates[row, col] = (value if to_one else 1 - value) / (1 - time)
    rates[np.diag_indices(8)] = -rates.sum(axis=1)
    return rates


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("target", [TWINS, PAIRS], ids=["twins", "pairs"])
def test_posterior_velocity_generates_the_path(source, target):
    """Forward equation d p_t / dt = p_t Q_t at intermediate times.

    p_t is a polynomial of degree 3 in t, so a central difference with
    step 1e-5 is exact up to about 1e-10.
    """
    delta = 1e-5
    for time in (0.2, 0.5, 0.9):
        law = path_distribution(time, *target, ALL, source)
        rates = rate_matrix(
            posterior_at_every_graph(target, source, time), time
        )
        derivative = (
            path_distribution(time + delta, *target, ALL, source)
            - path_distribution(time - delta, *target, ALL, source)
        ) / (2 * delta)
        np.testing.assert_allclose(law @ rates, derivative, atol=1e-7)


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("target", [TWINS, PAIRS], ids=["twins", "pairs"])
def test_euler_chain_follows_the_path_at_half_time(source, target):
    halfway = path_distribution(0.5, *target, ALL, source)
    denoiser = ideal(target, source)
    distances = np.array(
        [
            total_variation(
                euler_distributions(denoiser, CONDITION, ALL, steps)[
                    steps // 2
                ],
                halfway,
            )
            for steps in (16, 64, 256, 1024)
        ]
    )
    # First order: four times more steps, about four times less error.
    assert np.all(distances[1:] < 0.3 * distances[:-1])
    assert distances[-1] < 1e-3


@pytest.mark.parametrize("source", SOURCES)
def test_euler_chain_with_exact_posterior_reaches_dependent_target(source):
    counts = np.array([1, 4, 16, 64, 256])
    distances = final_distances(ideal(TWINS, source), TWINS, counts)
    assert np.all(np.diff(distances) < 0)
    # O(1/N) or faster: TV(4N) <= 0.3 TV(N) once the steps are small.
    assert np.all(distances[3:] <= 0.3 * distances[2:-1])
    assert np.all(counts[1:] * distances[1:] < 0.7)
    assert distances[-1] < 2e-3


@dataclass(frozen=True)
class MarginalDenoiser:
    """A "posterior" that ignores z_t: the marginals of the target."""

    marginals: np.ndarray
    source: str

    def posterior(self, state, time, available, condition):
        return np.broadcast_to(self.marginals, state.shape)


@pytest.mark.parametrize("source", SOURCES)
def test_posterior_that_ignores_the_graph_does_not_converge(source):
    marginals = TWINS[1] @ TWINS[0]
    denoiser = MarginalDenoiser(marginals, source)
    distances = final_distances(denoiser, TWINS, [1, 4, 16, 64, 256])
    # The last step draws every edge independently from 1/2: the uniform
    # law on 8 graphs, at distance 3/4 from the target for every N.
    np.testing.assert_allclose(distances, 0.75)


@dataclass(frozen=True)
class AllEdgesDenoiser:
    """Claims every edge is present, including unavailable ones."""

    source: str

    def posterior(self, state, time, available, condition):
        return np.ones(state.shape)


@pytest.mark.parametrize("source", SOURCES)
def test_exact_chain_keeps_unavailable_edges_absent(source):
    available = np.array([True, True, False, True])
    graphs = np.array([[0, 0, 0, 0], [1, 1, 0, 1]], dtype=bool)
    target = graphs, np.array([0.4, 0.6])
    greedy = euler_distributions(
        AllEdgesDenoiser(source), CONDITION, available, 64
    )
    exact = euler_distributions(
        ideal(target, source, available), CONDITION, available, 64
    )
    # The laws live on the 8 graphs without the unavailable edge, so any
    # probability of switching it on would be missing from the sums.
    for laws in (greedy, exact):
        assert laws.shape == (65, 8)
        np.testing.assert_allclose(laws.sum(axis=1), 1.0)
    target_law = path_distribution(1.0, *target, available, source)
    assert total_variation(exact[-1], target_law) < 0.02


def test_posterior_is_undefined_only_off_the_targets_at_time_one():
    states = all_graphs(ALL)
    graphs = np.broadcast_to(TWINS[0], (8, 2, 3))
    weights = np.broadcast_to(TWINS[1], (8, 2))
    available = np.broadcast_to(ALL, (8, 3))
    on_target = [0, 7]
    posterior = edge_posterior(
        states[on_target], 1.0, graphs[:2], weights[:2], available[:2], "full"
    )
    np.testing.assert_array_equal(posterior, TWINS[0])
    with pytest.raises(ValueError, match="not one of the target graphs"):
        edge_posterior(states, 1.0, graphs, weights, available, "full")


def test_posterior_rejects_unavailable_edges_in_graphs_and_targets():
    states = all_graphs(ALL)
    graphs = np.broadcast_to(TWINS[0], (8, 2, 3))
    weights = np.broadcast_to(TWINS[1], (8, 2))
    without_second = np.broadcast_to([True, False, True], (8, 3))
    with pytest.raises(ValueError, match="A graph contains an unavailable"):
        edge_posterior(states, 0.5, graphs, weights, without_second, "random")
    # Graphs without the second edge pass; the target 111 still has it.
    rows = ~states[:, 1]
    with pytest.raises(ValueError, match="A target graph contains an"):
        edge_posterior(
            states[rows],
            0.5,
            graphs[rows],
            weights[rows],
            without_second[rows],
            "random",
        )

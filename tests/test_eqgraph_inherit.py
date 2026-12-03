"""Weights along a chain of graphs: least squares at strength 0, inherited
weights at a large strength, moments that agree with the features."""

import numpy as np
import pytest

from eqgraph.collection import make_samples
from eqgraph.config import DEFAULT_CONFIG
from eqgraph.evaluate import scorer_of
from eqgraph.inherit import (
    choose_strength,
    inherited_weights,
    least_squares_weights,
    regression_moments,
    relative_change,
    strength_curve,
)
from eqgraph.library import mask_of
from eqgraph.scoring import TARGET

# u_t <- v, u_t <- u (child u); v_t <- u, v_t <- v (child v).
FIRST = mask_of(["u_t <- v", "v_t <- u"])
BOTH = mask_of(["u_t <- v", "u_t <- u", "v_t <- u"])


def moments(seed=0, rows=80):
    """Gram matrices and s^2 of a random regression with all twelve terms."""
    rng = np.random.default_rng(seed)
    gram = np.zeros((2, TARGET + 1, TARGET + 1))
    columns = []
    for child in range(2):
        X = rng.normal(size=(rows, TARGET))
        y = X @ rng.normal(size=TARGET) + 0.3 * rng.normal(size=rows)
        data = np.column_stack([X, y])
        gram[child] = data.T @ data
        columns.append((X, y))
    return gram, np.array([0.09, 0.04]), columns


def lstsq_weights(graph, columns, children=(0, 1)):
    weights = np.zeros(12)
    for child in children:
        X, y = columns[child]
        present = np.flatnonzero(graph[6 * child : 6 * child + 6])
        if len(present):
            fitted = np.linalg.lstsq(X[:, present], y, rcond=None)[0]
            weights[6 * child + present] = fitted
    return weights


def test_strength_zero_gives_least_squares_of_every_graph():
    gram, variance, columns = moments()
    chain = np.array([FIRST, BOTH, FIRST, np.zeros(12, bool)])
    weights = inherited_weights(chain, gram, variance, 0.0)
    for graph, step in zip(chain, weights):
        np.testing.assert_allclose(step, lstsq_weights(graph, columns))
        np.testing.assert_allclose(
            least_squares_weights(graph, gram, variance), step
        )
        assert not step[~graph].any()


def test_large_strength_keeps_persisting_weights_and_holds_new_ones():
    gram, variance, _ = moments()
    chain = np.array([FIRST, BOTH])
    weights = inherited_weights(chain, gram, variance, 1e9)
    plain = inherited_weights(chain, gram, variance, 0.0)
    persisting = FIRST
    np.testing.assert_allclose(
        weights[1, persisting], weights[0, persisting], rtol=1e-5
    )
    assert not np.allclose(plain[1, persisting], plain[0, persisting])
    new = BOTH & ~FIRST
    assert np.abs(weights[1, new]).max() < 1e-5 * np.abs(plain[1, new]).max()


def test_the_step_minimises_chi2_plus_the_pull_to_the_previous_weights():
    gram, variance, columns = moments(seed=1)
    previous = inherited_weights(FIRST[None], gram, variance, 0.0)[0]
    strength = 50.0
    step = inherited_weights(np.array([FIRST, BOTH]), gram, variance, strength)

    def objective(weights):
        total = 0.0
        for child in range(2):
            X, y = columns[child]
            part = weights[6 * child : 6 * child + 6]
            total += np.sum((y - X @ part) ** 2) / variance[child]
        return total + strength * np.sum((weights - previous)[BOTH] ** 2)

    best = objective(step[1])
    rng = np.random.default_rng(2)
    for _ in range(20):
        moved = step[1] + 1e-3 * rng.normal(size=12) * BOTH
        assert objective(moved) > best


def test_repeated_steps_on_one_graph_return_to_least_squares():
    gram, variance, _ = moments(seed=3)
    chain = np.array([FIRST] + [BOTH] * 40)
    weights = inherited_weights(chain, gram, variance, 10.0)
    target = least_squares_weights(BOTH, gram, variance)
    assert relative_change(weights[1], target) > 1e-3
    assert relative_change(weights[-1], target) < 1e-8


def test_the_curve_measures_how_far_the_final_weights_inherit():
    """A final graph that persists returns to least squares; one that
    appears at the last step keeps much of the previous weights."""
    gram, variance, _ = moments(seed=4)
    settled = np.array([FIRST] + [BOTH] * 31)
    late = np.array([FIRST] * 31 + [BOTH])
    curve = strength_curve(
        [settled, late], [(gram, variance)] * 2, (0.0, 10.0)
    )
    assert curve[0] == {"strength": 0.0, "median": 0.0, "p90": 0.0, "max": 0.0}
    changes = [
        relative_change(
            inherited_weights(chain, gram, variance, 10.0)[-1],
            least_squares_weights(chain[-1], gram, variance),
        )
        for chain in (settled, late)
    ]
    assert changes[0] < 1e-6 < 1e-3 < changes[1]
    assert curve[1]["max"] == changes[1]
    assert curve[1]["median"] == pytest.approx(np.mean(changes))
    limits = [
        {"strength": 0.0, "max": 0.0, "p90": 0.0},
        {"strength": 1.0, "max": 0.005, "p90": 0.001},
        {"strength": 10.0, "max": 0.02, "p90": 0.005},
    ]
    assert choose_strength(limits, 0.01) == 1.0
    assert choose_strength(limits, 0.01, "p90") == 10.0
    with pytest.raises(ValueError, match="No strength"):
        choose_strength(limits[2:], 0.01)


def test_moments_give_the_cosines_and_signal_of_the_features():
    key = ("synthetic", 5, 0)
    sample = make_samples(key, DEFAULT_CONFIG)[2][0]
    scorer, _ = scorer_of(sample, key, 0, DEFAULT_CONFIG)
    gram, variance = regression_moments(scorer.rows, scorer.variance)
    features = scorer.features()
    norms = np.sqrt(np.einsum("cii->ci", gram))
    outer = norms[:, :, None] * norms[:, None, :]
    cosines = np.divide(gram, outer, out=np.zeros_like(gram), where=outer > 0)
    np.testing.assert_allclose(cosines, features.cosines, atol=1e-12)
    np.testing.assert_allclose(
        gram[:, TARGET, TARGET] / variance, features.signal, rtol=1e-12
    )
    graph = features.available
    np.testing.assert_allclose(
        least_squares_weights(graph, gram, variance),
        scorer.fit(graph),
        rtol=1e-8,
    )


def test_errors_and_relative_change():
    gram, variance, _ = moments()
    with pytest.raises(ValueError, match="non-negative"):
        inherited_weights(FIRST[None], gram, variance, -1.0)
    with pytest.raises(ValueError, match="lacks"):
        inherited_weights(FIRST[None], gram, np.array([0.1, 0.0]), 1.0)
    assert relative_change([0.0, 0.0], np.zeros(2)) == 0.0
    assert relative_change([1.0, 0.0], np.zeros(2)) == np.inf
    assert relative_change([1.1, 0.0], np.array([1.0, 0.0])) == pytest.approx(
        0.1
    )

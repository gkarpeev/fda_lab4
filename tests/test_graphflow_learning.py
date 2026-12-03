"""Draws, loss, training and the sampler, checked against the exact laws.

Monte Carlo bounds use two facts about the total variation (TV) between an
empirical law of n draws and the true law over S graphs: its mean is at
most 0.5 sqrt(S / n), and one draw moves it by at most 1 / n, so by
McDiarmid's inequality it exceeds the mean by e with probability at most
exp(-2 n e^2). ``bound`` returns the mean plus the e of probability 1e-3.
"""

from dataclasses import dataclass, replace

import numpy as np
import pytest
import torch

from graphflow import (
    SOURCES,
    Dataset,
    EdgeDenoiser,
    IdealDenoiser,
    TrainingSettings,
    all_graphs,
    denoising_loss,
    draw_path,
    draw_source,
    draw_targets,
    edge_posterior,
    euler_distributions,
    graph_frequencies,
    most_frequent_graph,
    path_distribution,
    sample_trajectories,
    total_variation,
    train_denoiser,
)

ALL = np.ones(3, dtype=bool)
CONDITION = np.zeros(1)
TWINS = np.array([[0, 0, 0], [1, 1, 1]], dtype=bool), np.array([0.5, 0.5])
# Same marginals as TWINS (1/2 on every edge) but other graphs: only the
# condition together with z_t can tell the two targets apart.
SHIFTED = np.array([[1, 0, 0], [0, 1, 1]], dtype=bool), np.array([0.5, 0.5])
PAIRS = (
    np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=bool),
    np.array([0.2, 0.3, 0.5]),
)


def bound(graphs, draws, level=1e-3):
    """Mean TV plus the deviation that has probability at most ``level``."""
    deviation = np.sqrt(np.log(1 / level) / (2 * draws))
    return 0.5 * np.sqrt(graphs / draws) + deviation


def one_sample(target):
    graphs, weights = target
    return Dataset(CONDITION[None], ALL[None], graphs[None], weights[None])


def two_conditions(copies):
    """One-hot conditions: TWINS for the first, SHIFTED for the second."""
    targets = np.stack([TWINS[0], SHIFTED[0]])
    return Dataset(
        np.repeat(np.eye(2), copies, axis=0),
        np.ones((2 * copies, 3), dtype=bool),
        np.repeat(targets, copies, axis=0),
        np.full((2 * copies, 2), 0.5),
    )


@pytest.mark.parametrize("source", SOURCES)
def test_path_draws_follow_the_exact_law_of_the_path(source):
    available = np.array([True, False, True, True])
    graphs = np.array([[0, 0, 0, 0], [1, 0, 1, 0], [1, 0, 1, 1]], dtype=bool)
    weights = np.array([0.5, 0.2, 0.3])
    rows, rng = 100_000, np.random.default_rng(1)
    target = draw_targets(
        np.broadcast_to(graphs, (rows, 3, 4)),
        np.broadcast_to(weights, (rows, 3)),
        rng,
    )
    start = draw_source(source, np.broadcast_to(available, (rows, 4)), rng)
    times = np.repeat([0.2, 0.8], rows // 2)
    state = draw_path(start, target, times, rng)
    for time, half in zip((0.2, 0.8), np.split(state, 2)):
        # graph_frequencies fails on a graph with the unavailable edge.
        empirical = graph_frequencies(half, available)
        exact = path_distribution(time, graphs, weights, available, source)
        assert total_variation(empirical, exact) < bound(8, rows // 2)


def test_target_draws_follow_the_weights_and_skip_zero_weights():
    graphs = all_graphs(np.ones(2, dtype=bool))
    weights = np.array([0.0, 0.25, 0.0, 0.75])
    rows = 40_000
    drawn = draw_targets(
        np.broadcast_to(graphs, (rows, 4, 2)),
        np.broadcast_to(weights, (rows, 4)),
        np.random.default_rng(2),
    )
    shares = graph_frequencies(drawn, np.ones(2, dtype=bool))
    assert shares[0] == 0 and shares[2] == 0
    standard_error = np.sqrt(0.25 * 0.75 / rows)
    assert shares[1] == pytest.approx(0.25, abs=5 * standard_error)


@dataclass(frozen=True)
class LargestDraw:
    """A generator whose every draw is the largest double below 1."""

    def random(self, size):
        return np.full(size, 1 - 2.0**-53)


def test_target_draw_is_safe_when_weights_sum_below_one():
    # Rounding left the total 1e-12 short of 1, and the last slot is unused.
    weights = np.array([[0.6, 0.4 - 1e-12, 0.0]])
    graphs = np.array([[[0, 0], [0, 1], [1, 1]]], dtype=bool)
    drawn = draw_targets(graphs, weights, LargestDraw())
    np.testing.assert_array_equal(drawn, [[0, 1]])


def test_source_graphs_use_only_available_edges():
    available = np.tile([True, False, True], (20_000, 1))
    rng = np.random.default_rng(3)
    np.testing.assert_array_equal(
        draw_source("full", available, rng), available
    )
    assert not draw_source("empty", available, rng).any()
    random = draw_source("random", available, rng)
    assert not random[:, 1].any()
    np.testing.assert_allclose(random[:, [0, 2]].mean(axis=0), 0.5, atol=0.02)


def test_loss_is_cross_entropy_over_available_edges_only():
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(6, 3, generator=generator, requires_grad=True)
    target = torch.rand(6, 3, generator=generator) < 0.5
    available = torch.tensor([[True, False, True]] * 6)
    loss = denoising_loss(logits, target, available)
    probability = torch.sigmoid(logits.detach())
    by_hand = -torch.where(target, probability.log(), (1 - probability).log())
    expected = by_hand[:, [0, 2]].sum(dim=1).mean()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    loss.backward()
    assert torch.all(logits.grad[:, 1] == 0)
    assert torch.all(logits.grad[:, [0, 2]] != 0)
    flipped = target.clone()
    flipped[:, 1] = ~flipped[:, 1]
    assert denoising_loss(logits, flipped, available).item() == loss.item()


@pytest.mark.parametrize("source", SOURCES)
def test_sampler_follows_the_exact_euler_chain(source):
    """20000 chains of 4 steps against the exact law after every step.

    With the full or empty source the chains also visit graphs that the
    source cannot produce, where the posterior uses its limit rule.
    """
    denoiser = IdealDenoiser(one_sample(PAIRS), source)
    laws = euler_distributions(denoiser, CONDITION, ALL, 4)
    draws = 20_000
    chains = sample_trajectories(
        denoiser,
        CONDITION[None],
        ALL[None],
        4,
        draws,
        np.random.default_rng(4),
    )
    for step in range(5):
        empirical = graph_frequencies(chains.states[0, :, step], ALL)
        assert total_variation(empirical, laws[step]) < bound(8, draws)


def test_sampler_keeps_every_sample_with_its_own_edges_and_target():
    available = np.array([[True, True, False], [False, True, True]])
    targets = np.array(
        [[[0, 0, 0], [1, 1, 0]], [[0, 1, 1], [0, 0, 1]]], dtype=bool
    )
    data = Dataset(np.eye(2), available, targets, np.array([[0.3, 0.7]] * 2))
    denoiser = IdealDenoiser(data, "random")
    draws = 20_000
    chains = sample_trajectories(
        denoiser, np.eye(2), available, 3, draws, np.random.default_rng(8)
    )
    for row in range(2):
        laws = euler_distributions(denoiser, np.eye(2)[row], available[row], 3)
        # graph_frequencies fails if a chain used an unavailable edge.
        final = graph_frequencies(chains.states[row, :, -1], available[row])
        assert total_variation(final, laws[-1]) < bound(4, draws)


def test_sampler_records_times_and_states():
    denoiser = IdealDenoiser(one_sample(TWINS), "random")
    chains = sample_trajectories(
        denoiser, CONDITION[None], ALL[None], 6, 50, np.random.default_rng(5)
    )
    assert chains.states.shape == (1, 50, 7, 3)
    np.testing.assert_allclose(chains.times, np.arange(7) / 6)


@dataclass(frozen=True)
class FlipDenoiser:
    """Certain that every edge, available or not, should change its value."""

    source: str

    def posterior(self, state, time, available, condition):
        return (~state).astype(float)


def test_last_step_redraws_every_edge_and_unavailable_edges_stay_off():
    available = np.array([[True, False, True]])
    chains = sample_trajectories(
        FlipDenoiser("random"),
        np.zeros((1, 1)),
        available,
        5,
        200,
        np.random.default_rng(6),
    )
    before, after = chains.states[0, :, -2], chains.states[0, :, -1]
    np.testing.assert_array_equal(after[:, [0, 2]], ~before[:, [0, 2]])
    assert not chains.states[..., 1].any()


def test_sampler_is_deterministic_for_a_seed():
    denoiser = IdealDenoiser(one_sample(PAIRS), "random")
    runs = [
        sample_trajectories(
            denoiser,
            CONDITION[None],
            ALL[None],
            8,
            100,
            np.random.default_rng(seed),
        ).states
        for seed in (9, 9, 10)
    ]
    np.testing.assert_array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0], runs[2])


def test_ideal_denoiser_answers_only_for_its_own_samples():
    data = two_conditions(1)
    denoiser = IdealDenoiser(data, "empty")
    state = np.zeros((2, 3), dtype=bool)
    available = np.ones((2, 3), dtype=bool)
    # Rows are matched by condition: row 0 asks about the second sample.
    posterior = denoiser.posterior(state, 0.5, available, np.eye(2)[::-1])
    expected = edge_posterior(
        state, 0.5, data.targets[::-1], data.target_weights, available, "empty"
    )
    np.testing.assert_allclose(posterior, expected)
    assert not np.allclose(posterior[0], posterior[1])
    with pytest.raises(ValueError, match="not one of the known samples"):
        denoiser.posterior(state, 0.5, available, np.ones((2, 2)))
    with pytest.raises(ValueError, match="Available edges differ"):
        denoiser.posterior(
            state, 0.5, available & [[True, False, True]], np.eye(2)
        )
    with pytest.raises(ValueError, match="distinct"):
        IdealDenoiser(two_conditions(2), "empty")


# 32 validation samples x 1024 draws: with few draws the kept epoch is
# chosen by noise.
TRAINING = TrainingSettings(
    hidden=64,
    learning_rate=3e-3,
    batch_size=128,
    epochs=1000,
    patience=100,
    validation_draws=1024,
)


@pytest.fixture(scope="module", params=SOURCES)
def trained(request):
    return train_denoiser(
        two_conditions(128), two_conditions(16), request.param, TRAINING
    )


def test_trained_network_reproduces_two_dependent_targets(trained):
    """The bound 0.1 is far below what wrong networks reach: one that
    ignores the condition mixes the targets (TV 1/2), one that ignores z_t
    draws edges independently (TV 3/4, as in the negative control).

    The exact law of the network's Euler chain has no sampling error; the
    4000 sampled chains must match it within the Monte Carlo bound.
    """
    model, steps, draws = trained.model, 32, 4000
    chains = sample_trajectories(
        model,
        np.eye(2),
        np.ones((2, 3), dtype=bool),
        steps,
        draws,
        np.random.default_rng(7),
    )
    for row, target in enumerate((TWINS, SHIFTED)):
        exact = path_distribution(1.0, *target, ALL, model.source)
        law = euler_distributions(model, np.eye(2)[row], ALL, steps)[-1]
        assert total_variation(law, exact) < 0.1
        final = chains.states[row, :, -1]
        empirical = graph_frequencies(final, ALL)
        assert total_variation(empirical, law) < bound(8, draws)
        # Within TV 0.1 of a 1/2-1/2 target, the mode has mass 0.4 to 0.6;
        # 0.05 more covers the sampling error of a share.
        graph, share = most_frequent_graph(final)
        assert (graph == target[0]).all(axis=1).any()
        assert 0.35 < share < 0.65


# A fast learning rate and a short patience: training stops early.
SHORT = TrainingSettings(
    hidden=16,
    learning_rate=1e-2,
    batch_size=64,
    epochs=300,
    patience=5,
    validation_draws=8,
)


def test_training_is_deterministic_and_leaves_global_torch_state():
    data, held_out = two_conditions(32), two_conditions(8)
    torch.manual_seed(123)
    expected_next = torch.rand(3)
    torch.manual_seed(123)
    first = train_denoiser(data, held_out, "random", SHORT, seed=3)
    assert torch.equal(torch.rand(3), expected_next)
    again = train_denoiser(data, held_out, "random", SHORT, seed=3)
    other = train_denoiser(data, held_out, "random", SHORT, seed=4)
    np.testing.assert_array_equal(first.train_loss, again.train_loss)
    np.testing.assert_array_equal(first.validation_loss, again.validation_loss)
    for name, value in first.model.state_dict().items():
        assert torch.equal(value, again.model.state_dict()[name])
    assert not np.array_equal(first.train_loss, other.train_loss)


def test_training_returns_the_weights_of_the_best_validation_epoch():
    data, held_out = two_conditions(32), two_conditions(8)
    result = train_denoiser(data, held_out, "random", SHORT, seed=5)
    best, epochs = result.best_epoch, len(result.validation_loss)
    assert result.validation_loss[best] == result.validation_loss.min()
    # Stopped by patience, and the best epoch is not the last one, so the
    # comparison below would see the difference if the weights were not
    # restored.
    assert epochs == best + 1 + SHORT.patience < SHORT.epochs
    replay = train_denoiser(
        data, held_out, "random", replace(SHORT, epochs=best + 1), seed=5
    )
    for name, value in result.model.state_dict().items():
        assert torch.equal(value, replay.model.state_dict()[name])
    np.testing.assert_array_equal(
        replay.validation_loss, result.validation_loss[: best + 1]
    )


def test_validation_loss_is_a_fixed_function_of_the_weights():
    """With a vanishing learning rate the weights stay put, so the fixed
    validation points give the same loss in every epoch. The training loss
    shows the noise that points drawn anew would add."""
    still = replace(SHORT, learning_rate=1e-12, epochs=8, patience=8)
    result = train_denoiser(
        two_conditions(32), two_conditions(8), "random", still, seed=0
    )
    np.testing.assert_allclose(
        result.validation_loss, result.validation_loss[0], rtol=1e-6
    )
    assert np.ptp(result.train_loss) > 1e-3


def test_network_standardises_conditions_with_training_statistics():
    model = EdgeDenoiser(3, 2, "full")
    model.fit_condition_scale(np.array([[1.0, 5.0], [5.0, 5.0]]))
    np.testing.assert_allclose(model.condition_mean, [3.0, 5.0])
    # The constant second feature is only centred.
    np.testing.assert_allclose(model.condition_scale, [2.0, 1.0])


def test_graphs_are_listed_in_binary_order_without_unavailable_edges():
    available = np.array([True, False, True])
    np.testing.assert_array_equal(
        all_graphs(available), [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1]]
    )
    graphs = np.array([[1, 0, 1], [0, 0, 1], [1, 0, 1], [0, 0, 0]], bool)
    np.testing.assert_allclose(
        graph_frequencies(graphs, available), [0.25, 0.25, 0, 0.5]
    )
    graph, share = most_frequent_graph(graphs)
    np.testing.assert_array_equal(graph, [1, 0, 1])
    assert share == 0.5
    tie = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
    np.testing.assert_array_equal(most_frequent_graph(tie)[0], [0, 1, 1])
    with pytest.raises(ValueError, match="unavailable edge"):
        graph_frequencies(np.array([[0, 1, 0]], dtype=bool), available)


@dataclass(frozen=True)
class BrokenDenoiser:
    """Returns ``value`` for every edge."""

    value: float
    shape_change: int = 0
    source: str = "random"

    def posterior(self, state, time, available, condition):
        rows, edges = state.shape
        return np.full((rows, edges + self.shape_change), self.value)


def test_wrong_types_and_shapes_fail_with_clear_messages():
    graphs, weights = TWINS
    good = {
        "condition": np.zeros((1, 1)),
        "available": ALL[None],
        "targets": graphs[None],
        "target_weights": weights[None],
    }
    errors = [
        (TypeError, "targets must be a boolean", "targets", graphs[None] * 1),
        (TypeError, "condition must be a float", "condition", [[0.0]]),
        (ValueError, "must have shape", "targets", graphs[None, :, :2]),
        (ValueError, "sum to one", "target_weights", np.array([[0.5, 0.4]])),
        (ValueError, "must be finite", "condition", np.full((1, 1), np.nan)),
        (ValueError, "unavailable", "available", np.array([[1, 0, 1]]) > 0),
    ]
    for error, message, name, value in errors:
        with pytest.raises(error, match=message):
            Dataset(**{**good, name: value})
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="Unknown source"):
        draw_source("half", ALL[None], rng)
    with pytest.raises(ValueError, match="Time must lie"):
        path_distribution(1.5, graphs, weights, ALL, "random")
    with pytest.raises(ValueError, match="condition has 2 rows"):
        sample_trajectories(
            BrokenDenoiser(0.5), np.zeros((2, 1)), ALL[None], 4, 10, rng
        )
    for denoiser, message in (
        (BrokenDenoiser(np.nan), "outside"),
        (BrokenDenoiser(1.5), "outside"),
        (BrokenDenoiser(0.5, shape_change=1), "returned shape"),
    ):
        with pytest.raises(ValueError, match=message):
            euler_distributions(denoiser, CONDITION, ALL, 4)
    model = EdgeDenoiser(3, 1, "empty")
    four_edges = np.zeros((2, 4), dtype=bool)
    with pytest.raises(ValueError, match="takes 3 edges"):
        model.posterior(four_edges, 0.5, ~four_edges, np.zeros((2, 1)))
    with pytest.raises(TypeError, match="validation must be a Dataset"):
        train_denoiser(two_conditions(1), [], "full")
    with pytest.raises(ValueError, match="epochs must be a positive"):
        TrainingSettings(epochs=0)

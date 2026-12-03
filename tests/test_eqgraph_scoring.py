"""The objective J(G): agreement with laboratories 2 and 3, calibration."""

from dataclasses import replace

import numpy as np
import pytest

from emlab.intervention import Regression, conditional_noise
from emlab.intervention import residual_bootstrap as lab2_bootstrap
from emlab.lab2_data import Dataset
from emlab.lab3_config import DEFAULT_CONFIG as LAB3_CONFIG
from emlab.lab3_graphs import Edge, GraphProblem
from emlab.lab3_scoring import GraphScorer
from eqgraph.config import DEFAULT_CONFIG
from eqgraph.equations import EQUATIONS
from eqgraph.library import CHILDREN, child_edges
from eqgraph.operators import child, derivative, field, laplacian
from eqgraph.regression import (
    fit,
    instability,
    residual_bootstrap,
    residual_sum,
    stability_ratio,
)
from eqgraph.sample import Sample
from eqgraph.scoring import TARGET, SampleScorer, chi2_from_features
from eqgraph.simulate import measure, simulate
from eqgraph.synthetic import make_setup
from eqgraph.table import table_sample
from eqgraph.targets import embed
from eqgraph.weakform import rows, tiling
from graphmh import all_masks

# Fewer bootstrap draws keep the tests fast; the arithmetic is the same.
FAST = replace(DEFAULT_CONFIG, bootstrap_replicates=40)


def noisy_sample(number, seed=0):
    """Setup, noise-free table and measured sample of an equation."""
    rng = np.random.default_rng([seed, number])
    setup = make_setup(EQUATIONS[number - 1], rng, DEFAULT_CONFIG)
    clean = simulate(setup)
    table = measure(clean, DEFAULT_CONFIG.noise_fraction, rng)
    return setup, clean, table_sample(table, DEFAULT_CONFIG)


@pytest.fixture(scope="module")
def wave():
    """Damped wave: both children, ten available edges."""
    setup, _, sample = noisy_sample(8)
    return setup, SampleScorer(sample, FAST, np.random.default_rng(1))


def lab3_scorer(X, y, scale, config):
    """The laboratory 3 scorer of the regression y = X w, every weight an
    edge whose ablation value is zero."""
    count = X.shape[1]
    model = Regression(
        x=np.arange(len(y)),
        y=y,
        scale=np.full(len(y), scale),
        names=tuple(f"w{j}" for j in range(count)),
        predict=lambda index, theta: X[index] @ theta,
        initial=np.zeros(count),
        bounds=(np.full(count, -np.inf), np.full(count, np.inf)),
    )
    dataset = Dataset(
        "weak form",
        model,
        model.x,
        y,
        0.0,
        dict.fromkeys(range(count), 0.0),
        {},
    )
    edges = tuple(
        Edge(name, name, "term", "child", "term", 0.0, False)
        for name in model.names
    )
    problem = GraphProblem("weak form", "", dataset, edges, {}, (), "", "")
    return GraphScorer(problem, config)


def test_linear_bootstrap_equals_the_laboratory_2_refits():
    _, _, sample = noisy_sample(8)
    part = rows(sample)["v"]
    X, y = part.X[:, [0, 1, 3]], part.y
    scale = np.sqrt(residual_sum(X, y) / (len(y) - 3))
    indices = np.random.default_rng(2).integers(0, len(y), (30, len(y)))
    model = lab3_scorer(X, y, scale, LAB3_CONFIG).problem.dataset.model
    expected, point, _ = lab2_bootstrap(model, y, indices)
    draws = residual_bootstrap(X, y, indices)
    np.testing.assert_allclose(fit(X, y), point, rtol=1e-6)
    # Laboratory 2 stops its optimiser at a relative tolerance of 1e-8 in
    # the cost; near-zero draws need an absolute bound on that scale.
    np.testing.assert_allclose(
        draws, expected, rtol=1e-6, atol=1e-6 * np.abs(expected).max()
    )


def test_stability_and_chi2_equal_the_laboratory_3_scorer():
    """Same rows, same bootstrap plan, same noise in y as laboratory 3."""
    _, _, sample = noisy_sample(8)
    part = rows(sample)["v"]
    X, y = part.X, part.y
    scale = np.sqrt(residual_sum(X, y) / (len(y) - X.shape[1]))
    config = replace(
        LAB3_CONFIG, bootstrap_replicates=30, intervention_repeats=2
    )
    scorer = lab3_scorer(X, y, scale, config)
    # Truth {u_xx, v}, the truth plus u, and a graph without the truth.
    for mask in ((False, True, False, True), (True, True, False, True),
                 (True, False, True, False)):  # fmt: skip
        present = np.array(mask)
        baseline = residual_bootstrap(X[:, present], y, scorer.indices)
        moved = [
            residual_bootstrap(
                X[:, present],
                conditional_noise(y, scale, config.intervention_alpha, noise),
                scorer.indices,
            )
            for noise in scorer.noise
        ]
        expected = scorer.stability(mask)
        np.testing.assert_allclose(
            stability_ratio(baseline, moved),
            expected.ratio[present],
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            instability(baseline, moved),
            expected.instability[present],
            rtol=1e-5,
        )
        assert residual_sum(X[:, present], y) / scale**2 == pytest.approx(
            scorer.fit(mask).chi2, rel=1e-7
        )


def test_chi2_of_a_graph_sums_the_laboratory_3_chi2_of_both_children(wave):
    _, scorer = wave
    per_child = {
        child: lab3_scorer(
            part.X, part.y, np.sqrt(scorer.variance[child]), LAB3_CONFIG
        )
        for child, part in scorer.rows.items()
    }
    rng = np.random.default_rng(4)
    for _ in range(5):
        mask = scorer.available & (rng.uniform(size=12) < 0.5)
        expected = sum(
            per_child[child]
            .fit(tuple(bool(mask[e]) for e in scorer.rows[child].edges))
            .chi2
            for child in CHILDREN
        )
        assert scorer.chi2(mask) == pytest.approx(expected, rel=1e-7)


def test_stability_ratio_is_the_shift_over_the_distance_to_zero():
    baseline = np.array([[1.0, -2.0], [3.0, 2.0], [2.0, 0.0]])
    moved = [baseline + [0.5, 1.0], baseline - [1.5, 1.0]]
    # Shift 1 in both, removal distances mean|w| = 2 and 4/3.
    np.testing.assert_allclose(stability_ratio(baseline, moved), [0.5, 0.75])
    frozen = np.array([[1.0, 5.0], [1.0, 6.0]])
    np.testing.assert_array_equal(instability(frozen, [frozen + 10]), [1, 1])


@pytest.mark.parametrize("number", [1, 5, 8, 9, 11])
def test_chi2_is_calibrated_by_the_actual_noise_of_the_rows(number):
    """s^2 matches the variance of the rows at the true weights, measured
    over fresh noise, and the true graph leaves only noise: chi2/dof ~ 1.

    Over 40 realisations the ratio is known to about 0.5 %; dropping the
    degrees of freedom of the full graph from s^2 would move it by 3-6 %."""
    rng = np.random.default_rng([7, number])
    setup = make_setup(EQUATIONS[number - 1], rng, DEFAULT_CONFIG)
    clean = simulate(setup)
    config = replace(FAST, bootstrap_replicates=2, intervention_repeats=1)
    estimated, actual, per_dof = [], [], []
    for _ in range(40):
        table = measure(clean, config.noise_fraction, rng)
        scorer = SampleScorer(table_sample(table, config), config, rng)
        for name, part in scorer.rows.items():
            residual = part.y - part.X @ setup.weights[list(part.edges)]
            actual.append(np.mean(residual**2))
            estimated.append(scorer.variance[name])
        free = sum(scorer.counts.values()) - setup.graph.sum()
        per_dof.append(scorer.chi2(setup.graph) / free)
    ratio = np.mean(np.array(estimated) / np.array(actual))
    assert 0.975 < ratio < 1.025
    assert 0.95 < np.mean(per_dof) < 1.05


@pytest.mark.parametrize("number", [3, 8, 9])
def test_features_give_chi2_of_every_subgraph(number):
    _, _, sample = noisy_sample(number)
    scorer = SampleScorer(sample, FAST, np.random.default_rng(5))
    features = scorer.features()
    for sub in all_masks(int(scorer.available.sum())):
        mask = embed(scorer.available, sub)
        assert chi2_from_features(features, mask) == pytest.approx(
            scorer.chi2(mask), rel=1e-9
        )
    # Unit columns: the diagonal of every present slot is one.
    for index, name in enumerate(CHILDREN):
        slots = [
            slot
            for slot, e in enumerate(child_edges(name))
            if features.available[e]
        ]
        if name in scorer.rows:
            diagonal = np.diag(features.cosines[index])[slots + [TARGET]]
            np.testing.assert_allclose(diagonal, 1.0)


def test_objective_adds_accuracy_complexity_and_stability(wave):
    setup, scorer = wave
    mask = setup.graph.copy()
    mask[1] = True  # u_t <- u, absent from the truth
    # Both children have one row per window, hence one price per edge.
    assert scorer.counts["u"] == scorer.counts["v"] == 128
    price = 0.5 * np.log(128)
    parts = scorer.parts(mask, weight=2.0)
    assert parts.accuracy == pytest.approx(0.5 * scorer.chi2(mask))
    assert parts.complexity == pytest.approx(price * mask.sum())
    assert parts.stability == pytest.approx(
        2.0 * price * scorer.instability(mask).sum()
    )
    assert scorer.loss(2.0)(mask) == pytest.approx(parts.total)
    assert scorer.instability(mask)[~mask].sum() == 0


def test_without_stability_no_intervention_is_evaluated():
    _, _, sample = noisy_sample(9)
    scorer = SampleScorer(sample, FAST, np.random.default_rng(3))
    scorer.loss(0.0)(scorer.available)
    assert scorer._fits and not scorer._instability


def test_the_loss_is_a_function_of_the_graph_and_the_seed():
    _, _, sample = noisy_sample(9)
    first = SampleScorer(sample, FAST, np.random.default_rng(3))
    second = SampleScorer(sample, FAST, np.random.default_rng(3))
    other = SampleScorer(sample, FAST, np.random.default_rng(4))
    masks = [embed(first.available, sub) for sub in all_masks(4)]
    values = [first.loss()(mask) for mask in masks]
    assert values == [first.loss()(mask) for mask in masks]
    assert values == [second.loss()(mask) for mask in masks]
    assert values != [other.loss()(mask) for mask in masks]


def test_invalid_graphs_and_noise_free_tables_are_errors(wave):
    _, scorer = wave
    with pytest.raises(ValueError, match="not available"):
        scorer.chi2(np.ones(12, dtype=bool))
    _, clean, _ = noisy_sample(9)
    with pytest.raises(ValueError, match="positive conditional scales"):
        SampleScorer(
            table_sample(clean, DEFAULT_CONFIG), FAST, np.random.default_rng(0)
        )


def test_children_with_different_row_counts_pay_their_own_price():
    """A vector child u (two blocks of rows) and a scalar child v (one
    block): each edge costs ln(m) / 2 with the m of its own child, and
    each child resamples its own rows."""
    rng = np.random.default_rng(6)
    t, x = np.linspace(0, 1, 33), 2 * np.pi * np.arange(32) / 32
    T, X, Y = np.meshgrid(t, x, x, indexing="ij")
    fields = {
        "u0": np.sin(X + Y - T) + 0.01 * rng.standard_normal(T.shape),
        "u1": np.cos(X - 2 * Y) + 0.01 * rng.standard_normal(T.shape),
        "v": np.sin(2 * X + T) + 0.01 * rng.standard_normal(T.shape),
    }
    vector, scalar = field(("u0", "u1"), 2), field(("v",), 2)
    recipe = {
        "u": child(
            derivative(vector, 0),
            {"u_t <- u": vector, "u_t <- u_xx": laplacian(vector)},
        ),
        "v": child(
            derivative(scalar, 0),
            {
                "v_t <- v": scalar,
                "v_t <- u_x": derivative(field(("u0",), 2), 1),
            },
        ),
    }
    sample = Sample(
        axes=(t, x, x),
        periods=(None, 2 * np.pi, 2 * np.pi),
        fields=fields,
        noise=dict.fromkeys(fields, 0.01),
        known={},
        recipe=recipe,
        windows=(
            tiling(t, 4),
            tiling(x, 4, 2 * np.pi),
            tiling(x, 4, 2 * np.pi),
        ),
        power=4,
    )
    scorer = SampleScorer(sample, FAST, rng)
    assert scorer.counts == {"u": 128, "v": 64}
    assert sorted(scorer.indices) == [64, 128]
    mask = scorer.available.copy()
    parts = scorer.parts(mask, weight=1.0)
    prices = {
        name: 0.5 * np.log(count) for name, count in scorer.counts.items()
    }
    assert parts.complexity == pytest.approx(2 * prices["u"] + 2 * prices["v"])
    unstable = scorer.instability(mask)
    assert parts.stability == pytest.approx(
        prices["u"] * unstable[[1, 3]].sum()
        + prices["v"] * unstable[[7, 8]].sum()
    )

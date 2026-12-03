"""Tables of J rebuilt from seeds, metrics of hand-made forecasts, tables
over seeds and the choices made on validation."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from eqgraph.collection import build_base, make_samples
from eqgraph.config import DEFAULT_CONFIG
from eqgraph.cost import (
    CountingScorer,
    check_costs,
    cost_table,
    measure_cost,
    sampler_cost,
)
from eqgraph.evaluate import (
    Scored,
    check_rebuild,
    copy_agreement,
    excess_objective,
    graph_code,
    jaccard_distances,
    objective,
    positions,
    posterior_distances,
    quality,
    score_base,
    scorer_of,
    structure_quality,
    tables_by_row,
)
from eqgraph.features import condition_vectors
from eqgraph.forecast import ForecastSettings, forecast
from eqgraph.library import mask_of
from eqgraph.report import choose_main, over_seeds
from eqgraph.scoring import TARGET
from graphflow import EdgeDenoiser, all_graphs
from graphmh import all_masks

SMALL = replace(
    DEFAULT_CONFIG,
    copy_levels=(2.0,),
    bootstrap_replicates=10,
    intervention_repeats=1,
    steps=60,
    burn_in=10,
    thin=10,
)
FOUR = np.array([True] * 4 + [False] * 8)


def graph(*names):
    return mask_of(list(names))


def test_codes_follow_the_order_of_all_masks_and_all_graphs():
    available = np.array([True, False, True, True] + [False] * 8)
    codes = [graph_code(g, available) for g in all_graphs(available)]
    assert codes == list(range(8))
    for code, sub in enumerate(all_masks(3)):
        full = np.zeros(12, dtype=bool)
        full[available] = sub
        assert graph_code(full, available) == code
    with pytest.raises(ValueError, match="lacks"):
        graph_code(graph("u_t <- u"), available)


KEY = ("synthetic", 9, 0)


@pytest.fixture(scope="module")
def heat():
    """The build of a base sample of equation 9 and its copy, as arrays,
    and their rebuilt tables of J."""
    records = build_base(KEY, SMALL)
    arrays = {
        name: np.array([r[name] for r in records]) for name in records[0]
    }
    arrays.update(model=np.array(["eq09"] * 2), base=np.zeros(2, dtype=int))
    return arrays, score_base(KEY, SMALL)


def test_rebuilt_tables_and_chains_reproduce_the_build(heat):
    """collection.make_samples and the SCORING streams give the minimiser,
    the moments and the sampler draws of the build."""
    arrays, scored = heat
    key = KEY
    losses = np.array([item.losses for item in scored])
    gram = np.array([item.gram for item in scored])
    variance = np.array([item.variance for item in scored])
    assert check_rebuild(arrays, losses, gram, variance) == 2
    other = dict(arrays, minimiser=arrays["available"] & ~arrays["minimiser"])
    with pytest.raises(ValueError, match="another minimiser"):
        check_rebuild(other, losses, gram, variance)
    holed = losses.copy()
    holed[1, 1] = np.nan
    with pytest.raises(ValueError, match="missing"):
        check_rebuild(arrays, holed, gram, variance)
    # A millionth off is a different sample, not rounding.
    other = dict(arrays, cosines=arrays["cosines"] + 1e-6)
    with pytest.raises(ValueError, match="cosines"):
        check_rebuild(other, losses, gram, variance)
    other = dict(arrays, signal=arrays["signal"] * (1 + 1e-6))
    with pytest.raises(ValueError, match="signal"):
        check_rebuild(other, losses, gram, variance)
    sample = make_samples(key, SMALL)[2][1]
    scorer, rng = scorer_of(sample, key, 1, SMALL)
    count, _, chains = sampler_cost(scorer, SMALL, rng)
    draws = np.concatenate(
        [chain.states[SMALL.burn_in + 1 :: SMALL.thin] for chain in chains]
    )
    stored = arrays["draws"][1][:, arrays["available"][1]]
    np.testing.assert_array_equal(draws, stored)
    # Laboratory 3 starts its chains from the full and the empty graph,
    # then from a random one.
    assert chains[0].states[0].all() and not chains[1].states[0].any()
    # The sampler computes J of every state and of every proposed graph.
    seen = {
        tuple(graph)
        for chain in chains
        for graph in np.concatenate([chain.states, chain.proposed])
    }
    assert count == len(seen) <= 2 ** arrays["available"][1].sum()
    counting = CountingScorer(scorer)
    counting.loss()(scorer.available)
    counting.loss()(scorer.available)
    assert counting.graphs == {tuple(scorer.available)}


def test_a_failed_rebuild_names_the_sample(heat):
    """The error must lead to the sample: a run that fails after minutes
    of work is useless if it does not say where and why."""
    arrays, scored = heat
    losses = np.array([item.losses for item in scored])
    gram = np.array([item.gram for item in scored])
    variance = np.array([item.variance for item in scored])
    other = dict(arrays, cosines=arrays["cosines"].copy())
    other["cosines"][1, 0, 0, TARGET] += 1e-6
    with pytest.raises(ValueError) as error:
        check_rebuild(other, losses, gram, variance)
    message = str(error.value)
    assert "values of cosines differ in 1 of 2 samples" in message
    assert "the largest difference is 1e-06" in message
    assert "row 1: model eq09, base 0, level 1" in message
    assert "Rebuild the collection" in message
    # Every moment of the base sample reads back as zeros: the base sample,
    # not its copy, is named.
    zeroed = gram.copy()
    zeroed[0] = 0.0
    with pytest.raises(ValueError, match="row 0: model eq09, base 0, level 0"):
        check_rebuild(arrays, losses, zeroed, variance)
    holed = losses.copy()
    holed[1, 0] = np.nan
    with pytest.raises(ValueError, match="1 of 2 samples. The first is row 1"):
        check_rebuild(arrays, holed, gram, variance)


def test_the_cost_of_one_sample_reruns_the_build(heat):
    arrays, scored = heat
    arrays = {name: values.copy() for name, values in arrays.items()}
    conditions = condition_vectors(arrays)
    model = EdgeDenoiser(12, conditions.shape[1], "empty")
    settings = ForecastSettings(steps=4, draws=8)
    record = measure_cost(1, model, 0, settings, arrays, conditions, SMALL)
    available, table = arrays["available"][1], scored[1].losses
    expected = [table[graph_code(record["graph"], available)], table[0]]
    assert record["objective"] == pytest.approx(expected, rel=1e-12)
    sample = make_samples(KEY, SMALL)[2][1]
    scorer, rng = scorer_of(sample, KEY, 1, SMALL)
    assert record["graphs"] == sampler_cost(scorer, SMALL, rng)[0]
    alone = forecast(model, conditions[[1]], available[None], [1], 0, settings)
    np.testing.assert_array_equal(record["graph"], alone.graph[0])
    assert record["condition_seconds"] > 0
    changed = {**arrays, "instability": arrays["instability"] + 1.0}
    with pytest.raises(ValueError, match="instability differ from the build"):
        measure_cost(1, model, 0, settings, changed, conditions, SMALL)
    arrays["draws"][1, 0] = available & ~arrays["draws"][1, 0]
    with pytest.raises(ValueError, match="draws differ from the build"):
        measure_cost(1, model, 0, settings, arrays, conditions, SMALL)


def hand_made():
    """Two base samples with one copy each on four available edges; J of a
    graph is the number of edges in which it differs from the minimiser."""
    minimiser = graph("u_t <- v", "u_t <- u_x")
    arrays = {
        "available": np.tile(FOUR, (4, 1)),
        "truth": np.tile(graph("u_t <- v"), (4, 1)),
        "minimiser": np.tile(minimiser, (4, 1)),
        "model": np.array(["a", "a", "b", "b"]),
        "base": np.zeros(4, dtype=int),
        "level": np.array([0, 1, 0, 1]),
        "kind": np.array(["synthetic"] * 2 + ["lab"] * 2),
    }
    table = np.full(2**10, np.nan)
    for code, sub in enumerate(all_masks(4)):
        table[code] = np.sum(np.array(sub) != minimiser[FOUR])
    return arrays, np.tile(table, (4, 1))


def test_metrics_of_hand_made_forecasts():
    arrays, losses = hand_made()
    truth, minimiser = arrays["truth"][0], arrays["minimiser"][0]
    other = graph("u_t <- u")
    graphs = np.array([truth, truth, minimiser, other])
    rows = np.arange(4)
    assert jaccard_distances(graphs, arrays["truth"]).tolist() == [
        0,
        0,
        0.5,
        1,
    ]
    np.testing.assert_array_equal(
        objective(losses, graphs, arrays["available"]), [1, 1, 0, 3]
    )
    np.testing.assert_array_equal(
        excess_objective(rows, graphs, arrays, losses), [1, 1, 0, 3]
    )
    metrics = quality(rows, graphs, arrays, losses)
    assert metrics["exact_truth"] == 0.5
    assert metrics["jaccard_truth"] == pytest.approx(1.5 / 4)
    assert metrics["exact_minimiser"] == 0.25
    assert metrics["excess_objective"]["median"] == 1.0
    assert metrics["excess_objective"]["p90"] == pytest.approx(2.4)
    # Base a keeps its graph; base b moves from the minimiser to "other".
    assert metrics["same_graph_all_levels"] == 0.5
    assert metrics["jaccard_base_to_copies"] == pytest.approx(0.5)
    assert structure_quality(rows, graphs, arrays)["samples"] == 4
    below = dict(arrays, minimiser=np.tile(other, (4, 1)))
    with pytest.raises(ValueError, match="lower J"):
        excess_objective(rows, graphs, below, losses)


def test_copies_are_compared_with_their_own_base():
    graphs = np.array(
        [graph("u_t <- v"), graph("u_t <- u"), graph("u_t <- v")] * 2
    )
    names = np.array(["x"] * 3 + ["y"] * 3)
    levels = np.array([0, 1, 2, 2, 0, 1])
    same, distance = copy_agreement(graphs, names, levels)
    # x: base {v}, copies {u} and {v}; y: base (row 4) {u}, copies {v}, {v}.
    assert same.tolist() == [False, False]
    np.testing.assert_allclose(distance, [0.5, 1.0])
    same, _ = copy_agreement(graphs[[0, 2, 0]], names[:3], levels[:3])
    assert same.tolist() == [True]
    with pytest.raises(ValueError, match="lacks its base"):
        copy_agreement(graphs[1:3], names[1:3], levels[1:3])


def test_posterior_distances_compare_the_right_laws():
    """pi puts 1/2 on each of two graphs (J = 0, the others J = inf); the
    draws follow pi exactly, the network puts 3/4 on the first graph."""
    first, second = graph("u_t <- v"), graph("u_t <- u")
    table = np.full(2**10, np.nan)
    table[:16] = np.inf
    table[[graph_code(g, FOUR) for g in (first, second)]] = 0.0
    arrays = {
        "available": FOUR[None],
        "draws": np.array([[first] * 135 + [second] * 135]),
    }
    rng = np.random.default_rng(0)
    finals = np.array([[first] * 100 + [second] * 100])
    distances = posterior_distances([0], finals, arrays, table[None], rng)
    for name in ("network_draws", "network_exact", "draws_exact"):
        assert distances[name][0] == pytest.approx(0.0, abs=1e-12), name
    assert 0 <= distances["floor"][0] < 0.2
    finals = np.array([[first] * 150 + [second] * 50])
    distances = posterior_distances([0], finals, arrays, table[None], rng)
    assert distances["network_draws"][0] == pytest.approx(0.25)
    assert distances["network_exact"][0] == pytest.approx(0.25)
    assert distances["draws_exact"][0] == pytest.approx(0.0, abs=1e-12)
    # Draws stuck on the first graph: they, not pi, differ from the network.
    stuck = dict(arrays, draws=np.array([[first] * 270]))
    finals = np.array([[first] * 100 + [second] * 100])
    distances = posterior_distances([0], finals, stuck, table[None], rng)
    assert distances["network_draws"][0] == pytest.approx(0.5)
    assert distances["network_exact"][0] == pytest.approx(0.0, abs=1e-12)
    assert distances["draws_exact"][0] == pytest.approx(0.5)


def test_tables_over_seeds_and_positions():
    tables = [
        {"lab": {"samples": 3, "exact": 0.5, "excess": {"median": 1.0}}},
        {"lab": {"samples": 3, "exact": 1.0, "excess": {"median": 3.0}}},
        {"lab": {"samples": 3, "exact": 0.9, "excess": {"median": 8.0}}},
    ]
    merged = over_seeds(tables)
    assert merged["lab"]["samples"] == 3
    assert merged["lab"]["exact"] == pytest.approx(
        {"mean": 0.8, "min": 0.5, "max": 1.0}
    )
    assert merged["lab"]["excess"]["median"]["mean"] == 4.0
    with pytest.raises(ValueError, match="different samples"):
        over_seeds([{"samples": 3}, {"samples": 4}])
    forecast_rows = np.array([2, 5, 9])
    np.testing.assert_array_equal(positions(forecast_rows, [9, 2]), [2, 0])
    for missing in ([3], [10]):
        with pytest.raises(ValueError, match="did not forecast"):
            positions(forecast_rows, missing)


def test_tables_land_in_the_rows_of_their_samples():
    arrays = {
        "model": np.array(["eq09", "eq09", "eq02", "eq09"]),
        "base": np.array([1, 0, 0, 1]),
        "level": np.array([1, 0, 0, 0]),
    }
    keys = [("synthetic", 9, 1), ("synthetic", 9, 0), ("synthetic", 2, 0)]

    def scored(value, levels):
        return [
            Scored(
                level,
                np.full(2**10, value + level),
                np.full((2, 7, 7), value + level),
                np.full(2, value + level),
            )
            for level in levels
        ]

    levels = [scored(10, (0, 1)), scored(20, (0,)), scored(30, (0,))]
    losses, gram, variance = tables_by_row(arrays, keys, levels, SMALL)
    expected = [11, 20, 30, 10]
    assert losses[:, 5].tolist() == expected
    assert gram[:, 1, 2, 3].tolist() == expected
    assert variance[:, 1].tolist() == expected


def test_cost_records_are_checked_against_the_main_network():
    """A sample forecast alone must get the main network's graph, and its J
    the value of the table."""
    arrays, losses = hand_made()
    graphs = np.array([graph("u_t <- v"), graph("u_t <- u")] * 2)
    main = SimpleNamespace(
        job=SimpleNamespace(forecast=np.arange(4)),
        forecast=SimpleNamespace(graph=graphs),
    )
    record = {"row": 2, "graph": graphs[2], "objective": [1.0, 2.0]}
    check_costs([record], main, arrays, losses)
    with pytest.raises(ValueError, match="forecast alone differs"):
        check_costs([{**record, "row": 3}], main, arrays, losses)
    with pytest.raises(ValueError, match="J differs"):
        check_costs(
            [{**record, "objective": [1.5, 2.0]}], main, arrays, losses
        )


def test_the_cost_table_compares_the_sampler_with_the_forecast():
    """The forecast side pays for its condition vector, the network and two
    J; building the scorer is common to both sides."""
    records = [
        {
            "graphs": graphs,
            "preparation_seconds": 0.1,
            "sampler_seconds": sampler,
            "condition_seconds": 0.01,
            "forecast_seconds": 0.02,
            "objective_seconds": 0.01,
        }
        for graphs, sampler in ((10, 0.2), (30, 0.6), (20, 1.0))
    ]
    table = cost_table(records)
    assert table["samples"] == 3
    assert table["distinct_graphs"]["median"] == 20
    assert table["distinct_graphs"]["max"] == 30
    assert table["sampler_seconds"]["total"] == pytest.approx(1.8)
    assert table["condition_seconds"]["median"] == pytest.approx(0.01)
    assert table["sampler_over_forecast_median"] == pytest.approx(15.0)
    # (0.1 + 0.6) / (0.1 + 0.04), the middle of 2.14, 5 and 7.86
    assert table["with_preparation_median"] == pytest.approx(5.0)


def fake_result(source, seed, graphs, beta=0.5):
    configuration = SimpleNamespace(source=source, beta=beta, seed=seed)
    return SimpleNamespace(
        job=SimpleNamespace(
            configuration=configuration, forecast=np.arange(4)
        ),
        forecast=SimpleNamespace(graph=graphs),
    )


def test_the_main_configuration_is_chosen_on_validation_only():
    """Rows 0-1 are validation, rows 2-3 test. With beta = 0.5 the full
    source is right on the test samples only, the empty source on
    validation only; the full networks with beta = 1 do not compete."""
    truth = np.tile(graph("u_t <- v"), (4, 1))
    wrong = np.tile(graph("u_t <- u"), (4, 1))
    arrays = {"part": np.array([1, 1, 2, 2]), "truth": truth}
    on_test = np.concatenate([wrong[:2], truth[2:]])
    on_validation = np.concatenate([truth[:2], wrong[2:]])
    grid = [fake_result("full", seed, on_test) for seed in (0, 1)]
    grid += [fake_result("full", seed, truth, 1.0) for seed in (0, 1)]
    grid += [fake_result("empty", 0, on_validation)]
    grid += [fake_result("empty", 1, on_test)]
    settings = SimpleNamespace(
        main_beta=0.5, sources=("full", "empty"), seeds=(0, 1)
    )
    source, main = choose_main(grid, arrays, settings)
    assert source == "empty"
    assert main.job.configuration.seed == 0
    assert main.job.configuration.beta == 0.5
    # Seeds that match equally well: the lower seed is the main one.
    tied = [fake_result("empty", seed, on_validation) for seed in (1, 0)]
    settings.sources = ("empty",)
    _, main = choose_main(tied, arrays, settings)
    assert main.job.configuration.seed == 0

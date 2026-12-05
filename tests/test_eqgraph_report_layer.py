"""The report layer of laboratory 4: notation, facts in the text, the
example rule, the approximation of a sample and the figures."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.mathtext import MathTextParser

from eqgraph import plots
from eqgraph.approximation import (
    Approximation,
    Solution,
    approximate,
    forward_solution,
    linear_model,
)
from eqgraph.collection import build_base, models
from eqgraph.config import DEFAULT_CONFIG
from eqgraph.experiment import ExperimentSettings
from eqgraph.facts import (
    _add,
    _flat,
    collection_facts,
    finds_held_out_graph,
    held_out_rest,
    main_posterior,
    objective_by_level,
    render,
)
from eqgraph.lab_generated import RLC_WEIGHTS, rlc
from eqgraph.library import EDGE_NAMES, EDGES, TERMS, mask_of
from eqgraph.notation import (
    CHILD_LABELS,
    EDGE_LABELS,
    FORECAST,
    LAB_TITLES,
    MINIMISER,
    MODEL_TITLES,
    TERM_LABELS,
    TRUE_GRAPH,
    graph_label,
    model_title,
)
from eqgraph.notebook import (
    EXAMPLE_MODELS,
    exact_check,
    examples,
    notebook_stamp,
)
from eqgraph.plots import shown_steps
from eqgraph.report import KINDS

# Figures are drawn off screen; plt.show() is then a no-op.
matplotlib.use("Agg")

# The display notation of the brief, edge by edge.
NOTATION = {
    "u_t <- v": r"\dot a \leftarrow b",
    "u_t <- u": r"\dot a \leftarrow a",
    "u_t <- u_x": r"\dot a \leftarrow \partial a",
    "u_t <- u_xx": r"\dot a \leftarrow \Delta a",
    "u_t <- u*u_x": r"\dot a \leftarrow a\,\partial a",
    "u_t <- v_x": r"\dot a \leftarrow \partial b",
    "v_t <- u": r"\dot b \leftarrow a",
    "v_t <- v": r"\dot b \leftarrow b",
    "v_t <- u_x": r"\dot b \leftarrow \partial a",
    "v_t <- u_xx": r"\dot b \leftarrow \Delta a",
    "v_t <- f": r"\dot b \leftarrow f",
    "v_t <- f_t": r"\dot b \leftarrow \dot f",
}


def test_every_edge_term_and_model_has_its_label():
    assert set(TERM_LABELS) == set(TERMS)
    assert set(CHILD_LABELS) == {edge.child for edge in EDGES}
    assert EDGE_LABELS == NOTATION
    parser = MathTextParser("agg")
    labels = [*TERM_LABELS.values(), *EDGE_LABELS.values()]
    labels += [TRUE_GRAPH, MINIMISER, FORECAST]
    labels.append(graph_label(np.ones(len(EDGES), dtype=bool)))
    labels.append(graph_label(np.zeros(len(EDGES), dtype=bool)))
    for label in labels:
        parser.parse(f"${label}$")
    assert graph_label(mask_of(["v_t <- f", "u_t <- v"])) == (
        r"\{\dot a \leftarrow b,\ \dot b \leftarrow f\}"
    )
    names = {name for _, _, name, *_ in models(DEFAULT_CONFIG)}
    assert set(MODEL_TITLES) == names
    assert set(LAB_TITLES) == names - {n for n in names if n.startswith("eq")}
    assert model_title("eq06") == "RLC-контур (тема 6)"
    assert model_title("eq11", short=True) == "уравнения Эйлера (тема 11)"


def test_facts_fill_the_text_and_unknown_names_fail():
    values = {"share": 0.98765, "count": 36, "graph": "$\\varnothing$"}
    text = "доля [[share:.3f]] из [[count]] ([[count:d]]), граф [[graph]]"
    assert render(text, values) == "доля 0.988 из 36 (36), граф $\\varnothing$"
    assert render("[[share:.1%]]", values) == "98.8%"
    with pytest.raises(ValueError, match=r"Unknown fact \[\[shares\]\]"):
        render("[[shares]]", values)
    with pytest.raises(ValueError, match="Malformed"):
        render("[[share:.3f]", values)
    with pytest.raises(ValueError, match=r"\[\[graph:.2f\]\]"):
        render("[[graph:.2f]]", values)


def test_facts_are_flat_and_defined_once():
    nested = {
        "network": {"mean": 0.9, "min": 0.8, "max": 1.0},
        "minimiser": {"mean": 0.7, "min": 0.7, "max": 0.7},
        "samples": np.int64(4),
        "inner": {"share": np.float64(0.5)},
    }
    assert _flat("test", nested) == {
        "test_network": 0.9,
        "test_network_min": 0.8,
        "test_network_max": 1.0,
        "test_minimiser": 0.7,
        "test_samples": 4,
        "test_inner_share": 0.5,
    }
    with pytest.raises(TypeError, match="test_graph"):
        _flat("test", {"graph": np.zeros(3)})
    with pytest.raises(TypeError, match="test_correct is a bool"):
        _flat("test", {"correct": True})
    found = {"a": 1}
    with pytest.raises(ValueError, match="defined twice"):
        _add(found, {"a": 2, "b": 3})


def fake_collection():
    """One base sample with its copies for every model; the minimiser of J
    is the true graph everywhere except on the turbine. The turbine has
    four base samples, and at level l the minimiser misses the true graph
    on the first l of them: it is ȧ ← a∂a alone on the first and the
    third and ȧ ← Δa alone on the second. The sample outside the library
    has no true graph."""
    common = mask_of(["u_t <- v", "v_t <- u"])
    turbine = mask_of(["u_t <- u_xx", "u_t <- u*u_x"])
    advection, viscosity = mask_of(["u_t <- u*u_x"]), mask_of(["u_t <- u_xx"])
    misses = [advection, viscosity, advection]
    alphas = (0.0, *DEFAULT_CONFIG.copy_levels)
    rows = []
    for kind, _, name, *_ in models(DEFAULT_CONFIG):
        truth = turbine if name == "lab02-turbine" else common
        if kind == "outside":
            truth = np.zeros(len(EDGES), dtype=bool)
        for base in range(4 if name == "lab02-turbine" else 1):
            for level, alpha in enumerate(alphas):
                missed = name == "lab02-turbine" and base < level
                rows.append(
                    {
                        "model": name,
                        "kind": kind,
                        "level": level,
                        "alpha": alpha,
                        "has_truth": kind != "outside",
                        "truth": truth,
                        "minimiser": misses[base] if missed else truth,
                    }
                )
    arrays = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    arrays.update(
        minimiser_without_stability=arrays["minimiser"],
        part=np.zeros(len(rows), dtype=int),
        draws=np.zeros((len(rows), 1, len(EDGES)), dtype=bool),
    )
    return SimpleNamespace(
        arrays=arrays, config=DEFAULT_CONFIG, settings=ExperimentSettings()
    )


def test_the_minimiser_of_j_by_level_and_its_most_frequent_other_graph():
    """At level l the minimiser misses on l of the four turbine samples
    and on no sample of the eight other lab models: on l of twelve lab
    samples. Six of the sixteen turbine samples miss, four of them with
    ȧ ← a∂a: a quarter of all sixteen, two thirds of the six."""
    saved = fake_collection()
    found = collection_facts(saved)
    alphas, _ = objective_by_level(saved)
    assert alphas == [0, 1, 2, 4]
    levels = range(len(alphas))
    turbine = [found[f"objective_level_lab02_turbine_{i}"] for i in levels]
    assert turbine == [1, 0.75, 0.5, 0.25]
    lab = [found[f"objective_level_lab_{i}"] for i in levels]
    assert lab == pytest.approx([1, 11 / 12, 10 / 12, 9 / 12])
    assert [found[f"objective_level_synthetic_{i}"] for i in levels] == [1] * 4
    key = "objective_other_lab02_turbine"
    others = {name for name in found if name.startswith("objective_other_")}
    assert others == {key, f"{key}_share"}
    assert found[key] == r"$\{\dot a \leftarrow a\,\partial a\}$"
    assert found[f"{key}_share"] == 0.25


def test_true_graphs_are_counted_over_the_samples_that_have_one():
    """Two true graphs; the empty row of the sample outside the library is
    not a third."""
    assert collection_facts(fake_collection())["structures"] == 2


def fake_split():
    """Two models; rows 5 and 3 are test base samples of the first."""
    names = EXAMPLE_MODELS[0], EXAMPLE_MODELS[1]
    return {
        "model": np.array([names[0]] * 6 + [names[1]] * 3),
        "part": np.array([2, 0, 2, 2, 2, 2, 1, 2, 2]),
        "level": np.array([1, 0, 1, 0, 2, 0, 0, 0, 1]),
    }


def test_the_example_is_the_first_test_base_sample_of_its_model():
    arrays = fake_split()
    assert examples(arrays) == {EXAMPLE_MODELS[0]: 3, EXAMPLE_MODELS[1]: 7}
    arrays["part"][7] = 0
    with pytest.raises(ValueError, match="no test base sample"):
        examples(arrays)


def rlc_weights(**changes):
    weights = dict(RLC_WEIGHTS, **changes)
    return np.array([weights.get(name, 0.0) for name in EDGE_NAMES])


def test_the_linear_model_reads_the_edges():
    weights = rlc_weights(**{"v_t <- f": 2.0})
    matrix, inputs = linear_model(weights, ["u", "v"])
    damping = RLC_WEIGHTS["v_t <- v"]
    np.testing.assert_allclose(matrix, [[0, 1], [-1, damping]])
    np.testing.assert_allclose(inputs, [[0, 0], [2, 0]])
    with pytest.raises(ValueError, match="u_t <- u_x"):
        linear_model(mask_of(["u_t <- u_x"]).astype(float), ["u", "v"])


def test_the_true_rlc_model_reproduces_the_clean_signal():
    """From the first measured state the solution follows the noise-free
    signal within a few noise deviations; a damping off by half does not."""
    sample = rlc(0, DEFAULT_CONFIG, np.random.default_rng(5))
    quiet = replace(DEFAULT_CONFIG, noise_fraction=1e-12)
    clean = rlc(0, quiet, np.random.default_rng(5)).fields
    solution = forward_solution(sample, rlc_weights())
    for field in ("u", "v"):
        gap = np.abs(solution.modelled[field] - clean[field]).max()
        assert gap < 4 * sample.noise[field], field
        assert 0.8 < solution.noise_ratio[field] < 1.25, field
    damping = 1.5 * RLC_WEIGHTS["v_t <- v"]
    wrong = forward_solution(sample, rlc_weights(**{"v_t <- v": damping}))
    gap = np.abs(wrong.modelled["v"] - clean["v"]).max()
    assert gap > 10 * sample.noise["v"]
    assert wrong.error["v"] > 3 * solution.error["v"]


@pytest.fixture(scope="module")
def rlc_record():
    """The build of one RLC base sample, as collection arrays."""
    small = replace(
        DEFAULT_CONFIG,
        copy_levels=(2.0,),
        bootstrap_replicates=10,
        intervention_repeats=1,
        steps=60,
        burn_in=10,
        thin=10,
    )
    (index,) = [
        i
        for kind, i, name, *_ in models(small)
        if name == "lab06-rlc" and kind == "lab"
    ]
    records = build_base(("lab", index, 0), small)
    arrays = {
        name: np.array([r[name] for r in records]) for name in records[0]
    }
    arrays.update(model=np.array(["lab06-rlc"] * 2), base=np.zeros(2, int))
    return arrays, small


def test_the_approximation_rebuilds_the_sample_of_the_row(rlc_record):
    """The base sample and its copy: each row gets its own sample."""
    arrays, config = rlc_record
    for row in (0, 1):
        fit = approximate(arrays, row, arrays["truth"][row], config)
        np.testing.assert_allclose(fit.weights, arrays["truth_weights"][row])
        np.testing.assert_allclose(fit.r2, arrays["r2_truth"][row])
        for index, child in enumerate(("u", "v")):
            residual = fit.left[child] - fit.fitted[child]
            r2 = 1 - residual @ residual / (fit.left[child] @ fit.left[child])
            assert r2 == pytest.approx(fit.r2[index], abs=1e-12)
        assert max(fit.solution.noise_ratio.values()) < 1.3
    other = dict(arrays, minimiser_weights=arrays["minimiser_weights"] * 1.01)
    with pytest.raises(ValueError, match="rebuilt sample differs"):
        approximate(other, 0, arrays["truth"][0], config)


def test_the_exact_check_converges_and_the_control_does_not():
    check = exact_check(steps=(1, 4, 16, 64))
    for source in ("full", "empty", "random"):
        assert np.all(np.diff(check[source]) < 0)
        assert check[source][-1] < 0.01
    np.testing.assert_allclose(check["control"], 0.75)


def test_the_stamp_follows_the_report_code(monkeypatch):
    stamp = notebook_stamp()
    read_bytes = Path.read_bytes

    def edited(path):
        text = read_bytes(path)
        return text + b"\n" if path.name == "show.py" else text

    monkeypatch.setattr(Path, "read_bytes", edited)
    changed = notebook_stamp()
    assert changed["results"] == stamp["results"]
    assert changed["report"] != stamp["report"]


def test_a_long_chain_shows_its_start_its_end_and_even_changes():
    chain = np.zeros((33, len(EDGES)), dtype=bool)
    for step in range(3, 33, 3):
        chain[step:, step % len(EDGES)] ^= True
    steps, changes = shown_steps(chain)
    assert changes == 10
    assert len(steps) == plots.SEQUENCE_PANELS
    assert steps[0] == 0 and steps[-1] == 30
    assert np.all(np.diff(steps) > 0)
    short = chain.copy()
    short[12:] = short[11]
    steps, changes = shown_steps(short)
    np.testing.assert_array_equal(steps, [0, 3, 6, 9])
    assert changes == 3


def fake_saved(config=DEFAULT_CONFIG):
    """Arrays with one sample of every lab model, by its true graph."""
    names = [name for kind, _, name, *_ in models(config) if kind == "lab"]
    truth = np.zeros((len(names), len(EDGES)), dtype=bool)
    truth[:, [0, 6]] = True
    return SimpleNamespace(
        arrays={
            "model": np.array(names),
            "truth": truth,
            "available": np.ones_like(truth),
        },
        config=config,
        settings=SimpleNamespace(forecast=SimpleNamespace(steps=4)),
    )


def item(solution=None):
    chain = np.zeros((5, len(EDGES)), dtype=bool)
    chain[2:, 0] = chain[4:, 6] = True
    weights = np.where(chain, 1.0, 0.0)
    graph = chain[-1]
    left = {"u": np.arange(5.0), "v": np.arange(5.0)}
    fit = Approximation(
        graph=graph,
        weights=weights[-1],
        r2=np.array([0.9, 0.8]),
        left=left,
        fitted={child: values + 0.1 for child, values in left.items()},
        solution=solution,
    )
    return {
        "row": 0,
        "model": "lab06-rlc",
        "chain": chain,
        "chain_weights": weights,
        "truth": graph,
        "true_weights": np.where(graph, 1.0, 0.0),
        "approximation": fit,
    }


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_figures_draw_on_small_inputs(tmp_path):
    saved = fake_saved()
    plots.plot_library(tmp_path, saved)
    check = {
        "steps": np.array([1, 2, 4]),
        "full": np.array([0.5, 0.2, 0.1]),
        "empty": np.array([0.5, 0.2, 0.1]),
        "random": np.array([0.5, 0.1, 0.01]),
        "control": np.full(3, 0.75),
    }
    plots.plot_correctness(tmp_path, saved, check)
    spread = {"mean": 0.5, "min": 0.4, "max": 0.6}
    rows = [
        {"model": "eq01", "kind": "synthetic", "samples": 3},
        {"model": "lab06-rlc", "kind": "lab", "samples": 2},
    ]
    for row in rows:
        row.update(network=spread, minimiser=0.7)
    plots.plot_models(tmp_path, rows)
    plots.plot_held_out(tmp_path, rows[1:])
    assert plots.plot_sequence(tmp_path, saved, item()) == 2
    plots.plot_approximation(tmp_path, item())
    t = np.linspace(0, 1, 40)
    solution = Solution(
        t=t,
        measured={"u": np.sin(t), "v": np.cos(t)},
        modelled={"u": np.sin(t), "v": np.cos(t)},
        error={"u": 0.01, "v": 0.02},
        noise_ratio={"u": 1.0, "v": 1.0},
    )
    forward = dict(item(solution), model="lab02-turbine")
    plots.plot_approximation(tmp_path, forward)
    written = {path.stem for path in (tmp_path / "results/lab4").glob("*.png")}
    assert written == {
        "library",
        "correctness",
        "models",
        "held_out",
        "sequence_lab06-rlc",
        "approximation_lab06-rlc",
        "approximation_lab02-turbine",
    }
    assert not plt.get_fignums(), "every figure is closed"


def test_the_rest_of_the_held_out_graphs_leaves_out_the_found_ones():
    def row(models, network, minimiser):
        return {
            "models": models,
            "network": {"mean": network},
            "minimiser": minimiser,
        }

    rows = [
        row(["lab01-navier-stokes"], 0.99, 0.99),
        row(["eq01", "eq02"], 0.01, 0.80),
        row(["lab09-membrane"], 0.72, 0.93),
        row(["lab02-turbine"], 0.50, 0.20),
        row(["lab08-wave", "lab10-maze"], 0.35, 0.75),
    ]
    found = [finds_held_out_graph(r) for r in rows]
    assert found == [True, False, True, True, False]
    assert held_out_rest(rows) == {"network_max": 0.35, "minimiser_min": 0.75}


def test_the_posterior_table_is_that_of_beta_zero_and_the_main_source():
    names = ["full beta=0", "full beta=0.5", "empty beta=0", "empty beta=0.5"]
    saved = SimpleNamespace(
        settings=SimpleNamespace(sources=("full", "empty"), betas=(0.0, 0.5)),
        experiment={"configurations": np.array(names)},
        summary={
            "selection": {"main_configuration": "empty beta=0.5"},
            "posterior": {
                name: {kind: name for kind in KINDS}
                for name in ("full beta=0", "empty beta=0")
            },
        },
    )
    assert main_posterior(saved) == {kind: "empty beta=0" for kind in KINDS}


def test_the_row_counts_are_bare_numbers_under_one_header():
    figure, axis = plt.subplots()
    plots._row_axis(axis, [0, 1], ["a", "b"], [36, 240], "x")
    texts = [text.get_text() for text in axis.texts]
    plt.close(figure)
    assert texts == ["выборок", "36", "240"]

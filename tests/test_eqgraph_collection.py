"""Targets of a sample and the collection: seeds, split, storage."""

import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from eqgraph.collection import (
    COPY,
    OUTSIDE,
    PARTS,
    SETUP,
    assign_parts,
    build,
    build_base,
    generator,
    graph_fit,
    make_samples,
    models,
    part_counts,
)
from eqgraph.config import DEFAULT_CONFIG
from eqgraph.equations import EQUATIONS
from eqgraph.labs import lab_models, outside_models
from eqgraph.library import CHILDREN, describe, mask_of
from eqgraph.results import (
    EXPERIMENT_MODULES,
    REPORT_MODULES,
    SOURCE_ROOT,
    collection_sources,
    is_current,
    load,
    save,
)
from eqgraph.sample import intervene, standard_noise
from eqgraph.scoring import SampleScorer
from eqgraph.targets import embed, exact_losses, sample_targets
from graphmh import all_masks, gibbs_distribution

SMALL = replace(
    DEFAULT_CONFIG,
    base_samples=4,
    lab_base_samples=2,
    copy_levels=(2.0,),
    bootstrap_replicates=10,
    intervention_repeats=1,
    steps=60,
    burn_in=10,
    thin=10,
)
LABS = {model.name: index for index, model in enumerate(lab_models(SMALL))}


@pytest.fixture(scope="module")
def collection():
    return build(SMALL, workers=4)


def test_targets_agree_with_the_enumeration():
    """A noisy heat sample: 16 graphs, pi spread over several of them."""
    _, _, samples = make_samples(("synthetic", 9, 0), DEFAULT_CONFIG)
    rng = np.random.default_rng(0)
    sample = intervene(samples[0], 8.0, standard_noise(samples[0], rng))
    config = replace(DEFAULT_CONFIG, steps=4000, burn_in=100, thin=2)
    scorer = SampleScorer(sample, config, rng)
    targets = sample_targets(scorer, config, rng)
    losses = exact_losses(scorer, config.stability_weight)
    exact = gibbs_distribution(losses)
    assert exact.max() < 0.9
    masks = [embed(scorer.available, sub) for sub in all_masks(4)]
    np.testing.assert_array_equal(
        targets.minimiser, masks[int(np.argmin(losses))]
    )
    assert targets.sampler_found_minimiser
    assert not targets.draws[:, ~scorer.available].any()
    assert len(targets.draws) == 3 * len(range(101, 4001, 2))
    frequencies = [
        np.all(targets.draws == mask, axis=1).mean() for mask in masks
    ]
    assert 0.5 * np.abs(np.array(frequencies) - exact).sum() < 0.05
    assert targets.total_variation < 0.05


def test_r2_of_a_graph_is_that_of_its_least_squares_fit():
    _, _, samples = make_samples(("lab", LABS["lab06-rlc"], 0), SMALL)
    scorer = SampleScorer(samples[1], SMALL, np.random.default_rng(0))
    for graph in (scorer.available, mask_of(["u_t <- v", "v_t <- v"])):
        _, r2, _ = graph_fit(scorer, graph)
        for child, part in scorer.rows.items():
            columns = [i for i, edge in enumerate(part.edges) if graph[edge]]
            _, rss, _, _ = np.linalg.lstsq(part.X[:, columns], part.y)
            expected = 1 - rss[0] / (part.y @ part.y)
            assert r2[CHILDREN.index(child)] == pytest.approx(expected)


@pytest.mark.parametrize(
    "key", [("synthetic", 4, 1), ("lab", LABS["lab11-euler"], 1)]
)
def test_copies_keep_the_truth_and_add_the_noise_of_their_level(key):
    truth, _, samples = make_samples(key, DEFAULT_CONFIG)
    base = samples[0]
    assert len(samples) == 1 + len(DEFAULT_CONFIG.copy_levels)
    for sample, alpha in zip(samples[1:], DEFAULT_CONFIG.copy_levels):
        for name, values in sample.fields.items():
            change = (values - base.fields[name]) / base.noise[name]
            assert np.std(change) == pytest.approx(alpha, rel=0.03)
            assert sample.noise[name] == pytest.approx(
                base.noise[name] * np.hypot(1, alpha)
            )
        # Known fields (the density of the Euler gas) carry no error.
        for name, values in sample.known.items():
            np.testing.assert_array_equal(values, base.known[name])
    if key[0] == "synthetic":
        np.testing.assert_array_equal(truth, EQUATIONS[3].graph)


@pytest.mark.parametrize(
    "key", [("synthetic", 3, 1), ("lab", LABS["lab09-heat"], 1)]
)
def test_a_sample_is_rebuilt_from_its_seed(key):
    first = build_base(key, SMALL)
    second = build_base(key, SMALL)
    other = build_base(key, replace(SMALL, seed=SMALL.seed + 1))
    for one, two, three in zip(first, second, other):
        for name in one:
            if name != "seconds":
                np.testing.assert_array_equal(one[name], two[name])
        assert not np.array_equal(one["cosines"], three["cosines"])


def test_kinds_of_samples_draw_from_different_streams():
    for purpose in (SETUP, COPY):
        draws = {
            generator(SMALL, (kind, 1, 0), 0, purpose).random()
            for kind in ("synthetic", "lab", "outside")
        }
        assert len(draws) == 3


def test_parts_are_drawn_per_model_and_group():
    config = replace(SMALL, base_samples=20, lab_base_samples=60)
    parts = assign_parts(config)
    assert parts == assign_parts(config)
    for equation in EQUATIONS:
        assigned = [parts["synthetic", equation.number, b] for b in range(20)]
        np.testing.assert_array_equal(np.bincount(assigned), [14, 3, 3])
    for index, model in enumerate(lab_models(config)):
        by_group = {}
        for base in range(model.bases):
            part = parts["lab", index, base]
            # Base samples that share data (one group) share the part.
            assert by_group.setdefault(base // model.per_group, part) == part
        if model.per_group == 1:
            assert set(by_group.values()) == {0, 1, 2}, model.name
    # Samples outside the library are in no part of the split.
    outside = [key for key in parts if key[0] == "outside"]
    assert len(outside) == sum(m.bases for m in outside_models(config))
    assert {parts[key] for key in outside} == {OUTSIDE}
    assert OUTSIDE not in {parts[key] for key in parts if key[0] != "outside"}
    assert {m[2] for m in models(config) if m[0] == "outside"} == {
        "lab07-elasticity"
    }


def groups_of(count, per_group):
    return -(-count // per_group)


@pytest.mark.parametrize("seed", [DEFAULT_CONFIG.seed, 7])
def test_models_with_few_groups_are_tested_and_not_validated(seed):
    """A group of data is never split between parts, and every model gets
    the numbers of groups that part_counts gives. Euler has two groups and
    the turbine five: each needs a test group, and neither can spare a
    group for validation."""
    config = replace(DEFAULT_CONFIG, seed=seed)
    parts = assign_parts(config)
    train, validation, test = range(3)
    for kind, index, name, _, count, per_group in models(config):
        if kind == "outside":
            continue
        by_group = {}
        for base in range(count):
            part = parts[kind, index, base]
            assert by_group.setdefault(base // per_group, part) == part, name
        assigned = list(by_group.values())
        sizes = np.bincount(assigned, minlength=3).tolist()
        assert sizes == list(part_counts(len(assigned), config)), name
        if len(assigned) >= 2:
            assert test in assigned, name
        if len(assigned) < config.validation_groups:
            assert validation not in assigned, name
    assert [part_counts(g, config) for g in (1, 2, 3, 6, 7, 28, 60)] == [
        (1, 0, 0),
        (1, 0, 1),
        (2, 0, 1),
        (5, 0, 1),
        (5, 1, 1),
        (20, 4, 4),
        (42, 9, 9),
    ]
    with pytest.raises(ValueError, match="no training group"):
        part_counts(7, replace(config, split=(0.02, 0.96, 0.02)))
    labs = {m.name: (i, m) for i, m in enumerate(lab_models(config))}
    for name, expected in (("lab11-euler", 1), ("lab02-turbine", 4)):
        index, model = labs[name]
        by_group = [
            parts["lab", index, group * model.per_group]
            for group in range(groups_of(model.bases, model.per_group))
        ]
        assert sorted(by_group) == [train] * expected + [test], name


def test_collection_rows_describe_their_samples(collection):
    levels = 1 + len(SMALL.copy_levels)
    kind = collection["kind"]
    synthetic = kind == "synthetic"
    assert synthetic.sum() == len(EQUATIONS) * SMALL.base_samples * levels
    labs = lab_models(SMALL)
    assert np.sum(kind == "lab") == sum(m.bases for m in labs) * levels
    outside = kind == "outside"
    assert outside.sum() == levels
    # No true graph outside the library, and nothing that reads like one.
    np.testing.assert_array_equal(collection["has_truth"], ~outside)
    assert np.all(collection["part"][outside] == OUTSIDE)
    assert np.all(collection["part"][~outside] != OUTSIDE)
    assert not collection["truth"][outside].any()
    for name in ("truth_weights", "r2_truth", "weights"):
        assert np.isnan(collection[name][outside]).all(), name
    for name in ("chi2_truth", "dof_truth"):
        assert np.isnan(collection[name][outside]).all(), name
        assert not np.isnan(collection[name][~outside]).any(), name
    np.testing.assert_array_equal(
        collection["truth"][synthetic],
        [EQUATIONS[n - 1].graph for n in collection["equation"][synthetic]],
    )
    for model in labs:
        rows = collection["model"] == model.name
        assert np.all(collection["truth"][rows] == model.truth)
        assert np.all(collection["equation"][rows] == model.topic)
        assert np.all(collection["rows"][rows].max(axis=1) >= 64)
    for name in ("minimiser", "minimiser_without_stability"):
        assert not (collection[name] & ~collection["available"]).any()
    assert not (collection["draws"] & ~collection["available"][:, None]).any()
    assert not (collection["truth"] & ~collection["available"]).any()
    weights = collection["minimiser_weights"]
    assert np.all((weights != 0) == collection["minimiser"])
    # R^2 exists exactly for the children of a sample; the largest
    # available graph fits at least as well as any of its subgraphs.
    present = collection["rows"] > 0
    for name in ("r2_full", "r2_minimiser"):
        assert np.all(np.isnan(collection[name]) == ~present), name
    truth_present = present & ~outside[:, None]
    assert np.all(np.isnan(collection["r2_truth"]) == ~truth_present)
    full = collection["r2_full"][present]
    assert np.all(full <= 1)
    assert np.all(full >= collection["r2_minimiser"][present] - 1e-12)
    assert np.all(
        collection["r2_full"][truth_present]
        >= collection["r2_truth"][truth_present] - 1e-12
    )
    maxwell = (collection["model"] == "lab04-maxwell") & (
        collection["level"] == 0
    )
    assert np.all(collection["r2_truth"][maxwell] > 0.99)
    keys = zip(collection["model"], collection["group"])
    seen = {}
    for key, part in zip(keys, collection["part"]):
        assert seen.setdefault(key, part) == part
    assert set(collection["part"]) <= set(range(len(PARTS)))


def test_saved_collection_is_checked_against_its_settings(
    collection, tmp_path
):
    assert not is_current(tmp_path, SMALL)
    save(tmp_path, collection, SMALL)
    assert is_current(tmp_path, SMALL)
    loaded = load(tmp_path, SMALL)
    for name, values in collection.items():
        np.testing.assert_array_equal(loaded[name], values)
    other = replace(SMALL, seed=SMALL.seed + 1)
    assert not is_current(tmp_path, other)
    with pytest.raises(ValueError, match="rebuild"):
        load(tmp_path, other)


def test_the_collection_fingerprint_skips_only_forecast_and_report_code():
    """Editing a forecasting or a report module must not make the
    collection stale, and every other module of eqgraph must reach the
    fingerprint."""
    package = SOURCE_ROOT / "eqgraph"
    hashed = {file.name for file in collection_sources()}
    modules = {file.name for file in package.glob("*.py")}
    skipped = set(EXPERIMENT_MODULES) | set(REPORT_MODULES)
    assert skipped <= modules, "a listed module does not exist"
    assert modules - hashed == skipped
    assert {"collection.py", "results.py", "targets.py"} <= hashed
    assert {"sampler.py", "intervention.py", "lab3_scoring.py"} <= hashed


def test_no_code_that_makes_results_imports_a_report_module():
    """Report modules are outside both fingerprints, which is safe only
    while nothing that computes a result uses them. A fresh interpreter
    imports that code and names the report modules it has loaded."""
    report = sorted(f"eqgraph.{name[:-3]}" for name in REPORT_MODULES)
    producers = [
        f"eqgraph.{file.stem}"
        for file in sorted((SOURCE_ROOT / "eqgraph").glob("*.py"))
        if file.name not in REPORT_MODULES
    ] + ["build_lab4_collection", "run_lab4_experiment"]
    program = (
        "import importlib, sys\n"
        f"for name in {producers!r}:\n"
        "    importlib.import_module(name)\n"
        f"print(*(name for name in {report!r} if name in sys.modules))\n"
    )
    paths = (SOURCE_ROOT, SOURCE_ROOT.parent / "scripts")
    run = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths))},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == []


def test_names_of_edges():
    first = mask_of(["u_t <- v", "v_t <- u"])
    assert describe(first) == "{u_t <- v, v_t <- u}"
    with pytest.raises(ValueError, match="Unknown edges"):
        mask_of(["u_t <- w"])

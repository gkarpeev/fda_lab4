"""Condition vectors, targets, jobs and forecasts on a small fake
collection: no test or outside sample reaches training, a seed fixes every
forecast, and the fallback rule returns the empty graph when it must."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eqgraph.archive import (
    experiment_fingerprint,
    load_experiment,
    load_main_model,
    save_experiment,
)
from eqgraph.collection import PARTS
from eqgraph.config import DEFAULT_CONFIG
from eqgraph.evaluate import graph_code
from eqgraph.experiment import (
    ExperimentSettings,
    all_conditions,
    gains_jobs,
    grid_jobs,
    held_out_jobs,
    run_job,
)
from eqgraph.features import (
    UPPER,
    condition_vectors,
    dataset,
    removal_gains,
    training_targets,
)
from eqgraph.forecast import (
    Configuration,
    ForecastSettings,
    firing,
    forecast,
    nearest_distances,
    rule_outcome,
)
from eqgraph.library import CHILDREN, EDGES, child_edges, describe, mask_of
from eqgraph.report import (
    baseline_tables,
    false_alarms,
    forecast_table,
    held_out_tables,
    outside_table,
    pooled_firing,
)
from eqgraph.results import EXPERIMENT_MODULES, SOURCE_ROOT
from eqgraph.scoring import TARGET
from graphflow import TrainingSettings, all_graphs

TRAIN, VALIDATION, TEST, OUTSIDE = (PARTS.index(p) for p in PARTS)
# name, kind, available edges, true edges (None outside the library)
MODELS = (
    (
        "eq-a",
        "synthetic",
        ("u_t <- v", "u_t <- u", "v_t <- u", "v_t <- v"),
        ("u_t <- v", "v_t <- u"),
    ),
    (
        "eq-b",
        "synthetic",
        ("u_t <- u", "u_t <- u_x", "u_t <- u_xx"),
        ("u_t <- u_xx",),
    ),
    (
        "lab-c",
        "lab",
        ("u_t <- u", "u_t <- u_x", "u_t <- u_xx"),
        ("u_t <- u", "u_t <- u_xx"),
    ),
    (
        "lab-d",
        "lab",
        ("v_t <- u", "v_t <- v", "v_t <- u_xx"),
        ("v_t <- u_xx",),
    ),
    (
        "out-e",
        "outside",
        ("u_t <- v", "u_t <- u", "v_t <- u", "v_t <- v"),
        None,
    ),
)
BASE_PARTS = (TRAIN,) * 6 + (VALIDATION,) * 2 + (TEST,) * 2
TINY = ExperimentSettings(
    sources=("random",),
    betas=(0.5,),
    seeds=(0,),
    training=TrainingSettings(
        hidden=8,
        layers=1,
        learning_rate=1e-2,
        batch_size=16,
        epochs=3,
        patience=2,
        validation_draws=2,
    ),
    forecast=ForecastSettings(steps=4, draws=16),
)


def fake_sample(rng, available, truth):
    """Features of a random regression whose true terms are ``truth``."""
    cosines = np.zeros((2, TARGET + 1, TARGET + 1))
    signal, rows = np.zeros(2), np.zeros(2, dtype=int)
    for index, child in enumerate(CHILDREN):
        edges = [e for e in child_edges(child) if available[e]]
        if not edges:
            continue
        X = rng.normal(size=(64, len(edges)))
        y = X @ (truth[edges] * rng.uniform(0.5, 1.5, len(edges)))
        y = y + 0.1 * rng.normal(size=64)
        columns = np.column_stack([X, y])
        unit = columns / np.linalg.norm(columns, axis=0)
        slots = [child_edges(child).index(e) for e in edges] + [TARGET]
        cosines[index][np.ix_(slots, slots)] = unit.T @ unit
        rss = np.linalg.lstsq(X, y, rcond=None)[1][0]
        signal[index] = y @ y / (rss / (64 - len(edges)))
        rows[index] = 64
    return cosines, signal, rows


def fake_collection():
    rng = np.random.default_rng(0)
    levels, draws = 2, 10
    records = []
    for name, kind, available_names, true_names in MODELS:
        available = mask_of(available_names)
        truth = mask_of(true_names or ())
        bases = BASE_PARTS if kind != "outside" else (OUTSIDE,)
        for base, part in enumerate(bases):
            for level in range(levels):
                cosines, signal, rows = fake_sample(rng, available, truth)
                records.append(
                    {
                        "cosines": cosines,
                        "signal": signal,
                        "rows": rows,
                        "instability": rng.uniform(0, 1, 12) * available,
                        "available": available,
                        "truth": truth,
                        "has_truth": kind != "outside",
                        "minimiser": truth,
                        "draws": rng.random((draws, 12)) < available / 2,
                        "part": part,
                        "model": name,
                        "kind": kind,
                        "base": base,
                        "level": level,
                        "alpha": float(level),
                    }
                )
    return {key: np.array([r[key] for r in records]) for key in records[0]}


def test_condition_blocks_lie_in_their_places():
    """Cosines of u_t and of v_t, log10 signal, instability, log rows."""
    arrays = fake_collection()
    vectors = condition_vectors(arrays)
    assert vectors.shape == (len(arrays["part"]), 58)
    row = 0
    for index in range(2):
        block = vectors[row, 21 * index : 21 * (index + 1)]
        matrix = arrays["cosines"][row, index]
        np.testing.assert_array_equal(block, matrix[UPPER])
        # The pair (slot 0, target) comes sixth: row 0 of the triangle.
        assert block[5] == matrix[0, TARGET]
    np.testing.assert_allclose(
        vectors[row, 42:44], np.log10(arrays["signal"][row])
    )
    np.testing.assert_array_equal(
        vectors[row, 44:56], arrays["instability"][row]
    )
    np.testing.assert_allclose(vectors[row, 56:58], np.log(64))
    # eq-b has no child v: its signal and rows are zero, and so are logs.
    lone = np.flatnonzero(arrays["model"] == "eq-b")[0]
    assert vectors[lone, 43] == 0 and vectors[lone, 57] == 0
    assert not vectors[lone, 21:42].any()


def test_removal_gains_equal_least_squares_differences():
    """g_e = [RSS(A minus e) - RSS(A)] / s^2 / (ln(m) / 2) on the rows
    themselves, against the gain from the cosines alone. The first four
    terms of each child are available; u_t has 64 rows, v_t 40."""
    rng = np.random.default_rng(3)
    counts = (64, 40)
    slots = [0, 1, 2, 3, TARGET]
    cosines, signal = np.zeros((1, 2, 7, 7)), np.zeros((1, 2))
    available, expected = np.zeros(12, dtype=bool), np.zeros(12)
    for index, child in enumerate(CHILDREN):
        m = counts[index]
        X = rng.normal(size=(m, 4))
        y = X @ np.array([1.0, 0.0, 0.3, 0.0]) + 0.2 * rng.normal(size=m)

        def rss(columns, X=X, y=y):
            fitted = X[:, columns] @ np.linalg.lstsq(X[:, columns], y)[0]
            return (y - fitted) @ (y - fitted)

        variance = rss([0, 1, 2, 3]) / (m - 4)
        columns = np.column_stack([X, y])
        unit = columns / np.linalg.norm(columns, axis=0)
        cosines[0, index][np.ix_(slots, slots)] = unit.T @ unit
        signal[0, index] = y @ y / variance
        edges = list(child_edges(child)[:4])
        available[edges] = True
        for slot, edge in enumerate(edges):
            kept = [c for c in range(4) if c != slot]
            gain = (rss(kept) - rss([0, 1, 2, 3])) / variance
            expected[edge] = gain / (0.5 * np.log(m))
    arrays = {
        "cosines": cosines,
        "signal": signal,
        "available": available[None],
        "instability": np.zeros((1, 12)),
        "rows": np.array([counts]),
    }
    gains = removal_gains(arrays)[0]
    np.testing.assert_allclose(gains, expected, rtol=1e-9)
    assert not gains[~available].any()
    vectors = condition_vectors(arrays, removal=True)
    assert vectors.shape == (1, 70)
    np.testing.assert_allclose(vectors[0, 58:], np.log10(1 + gains))


def test_targets_weigh_the_truth_by_beta_and_the_draws_equally():
    truth = mask_of(["u_t <- v"])[None]
    draws = np.array([[mask_of(["u_t <- u"]), mask_of(["u_t <- v"])] * 5])
    for beta in (0.0, 0.3, 1.0):
        targets, weights = training_targets(truth, draws, beta)
        assert targets.shape == (1, 11, 12)
        np.testing.assert_array_equal(targets[0, 0], truth[0])
        np.testing.assert_array_equal(targets[0, 1:], draws[0])
        assert weights[0, 0] == beta
        np.testing.assert_allclose(weights[0, 1:], (1 - beta) / 10)
        assert weights.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="beta"):
        training_targets(truth, draws, 1.5)
    arrays = fake_collection()
    outside = np.flatnonzero(arrays["part"] == OUTSIDE)
    with pytest.raises(ValueError, match="cannot be learned"):
        dataset(arrays, condition_vectors(arrays), outside, 0.5)


def all_jobs(arrays):
    return (
        grid_jobs(arrays, TINY)
        + gains_jobs(arrays, TINY, "random")
        + held_out_jobs(arrays, TINY, "random")
    )


def test_jobs_train_and_stop_only_on_their_parts():
    arrays = fake_collection()
    jobs = all_jobs(arrays)
    assert [j.study for j in jobs].count("lab") == 2
    assert [j.study for j in jobs].count("structure") == 4
    for job in jobs:
        assert set(arrays["part"][job.train]) == {TRAIN}
        assert set(arrays["part"][job.validation]) == {VALIDATION}
        if job.study == "lab":
            out = arrays["model"] == job.held_out
        elif job.study == "structure":
            graph = arrays["truth"][job.forecast[0]]
            out = arrays["has_truth"] & np.all(arrays["truth"] == graph, 1)
        else:
            continue
        np.testing.assert_array_equal(job.forecast, np.flatnonzero(out))
        assert not out[job.train].any() and not out[job.validation].any()
    grid = jobs[0]
    shown = np.isin(arrays["part"], [VALIDATION, TEST, OUTSIDE])
    np.testing.assert_array_equal(grid.forecast, np.flatnonzero(shown))


def poisoned():
    """Test and outside samples get a target graph with an edge that they
    lack: a Dataset with any of them fails, so training must never see
    them, while forecasting them works."""
    arrays = fake_collection()
    poison = np.isin(arrays["part"], [TEST, OUTSIDE])
    arrays["truth"][poison] = ~arrays["available"][poison]
    arrays["draws"][poison] = ~arrays["available"][poison][:, None]
    return arrays


def test_no_test_or_outside_sample_reaches_training():
    arrays = poisoned()
    conditions = all_conditions(arrays)
    for job in all_jobs(arrays):
        result = run_job(job, TINY, arrays, conditions)
        assert len(result.forecast.graph) == len(job.forecast)
    job = grid_jobs(arrays, TINY)[0]
    for part, message in ((TEST, "unavailable edge"), (OUTSIDE, "cannot be")):
        leaking = np.flatnonzero(np.isin(arrays["part"], [TRAIN, part]))
        with pytest.raises(ValueError, match=message):
            run_job(replace(job, train=leaking), TINY, arrays, conditions)


def test_a_seed_fixes_every_forecast():
    arrays = fake_collection()
    conditions = all_conditions(arrays)
    job = grid_jobs(arrays, TINY)[0]
    first = run_job(job, TINY, arrays, conditions)
    again = run_job(job, TINY, arrays, conditions)
    other_seed = replace(job.configuration, seed=1)
    other = run_job(
        replace(job, configuration=other_seed), TINY, arrays, conditions
    )
    for name in ("graph", "frequency", "chain", "finals"):
        np.testing.assert_array_equal(
            getattr(first.forecast, name), getattr(again.forecast, name)
        )
    assert not np.array_equal(first.forecast.finals, other.forecast.finals)
    # A sample forecast alone gets the forecast it got among the others.
    row = job.forecast[3]
    alone = forecast(
        first.model,
        conditions[False][[row]],
        arrays["available"][[row]],
        [row],
        0,
        TINY.forecast,
    )
    np.testing.assert_array_equal(alone.chain[0], first.forecast.chain[3])
    # Its stream is its own: the same sample under another index differs.
    twice = forecast(
        first.model,
        conditions[False][[row, row]],
        arrays["available"][[row, row]],
        [row, row + 1],
        0,
        TINY.forecast,
    )
    assert not np.array_equal(twice.finals[0], twice.finals[1])
    # The kept chain ends in the forecast graph, which is the most
    # frequent final graph.
    np.testing.assert_array_equal(
        first.forecast.chain[:, -1], first.forecast.graph
    )
    for finals, graph, share in zip(
        first.forecast.finals, first.forecast.graph, first.forecast.frequency
    ):
        counts = [np.all(finals == f, axis=1).sum() for f in finals]
        assert np.all(finals == graph, axis=1).mean() == share
        assert share * len(finals) == max(counts)
    # The novelty threshold is a quantile over the validation samples.
    condition = conditions[False]
    validation = nearest_distances(
        condition[job.train], condition[job.validation]
    )
    assert first.threshold == np.quantile(validation, TINY.novelty_quantile)
    np.testing.assert_array_equal(
        first.distances,
        nearest_distances(condition[job.train], condition[job.forecast]),
    )


def test_novelty_distances_are_standardised_by_the_reference():
    reference = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 10.0], [2.0, 10.0]])
    queries = np.array([[1.0, 5.0], [4.0, 10.0], [1.0, 5.0 + 50.0]])
    # Spreads are 1 and 5: the first query is (1, 1) from every corner.
    distances = nearest_distances(reference, queries)
    np.testing.assert_allclose(distances, [np.sqrt(2), 2.0, np.sqrt(82)])


def test_the_rule_outcome_reads_both_checks_of_each_sample():
    """J(empty) = J(second) = 2, J(first) = 1 on four edges; the second
    sample is novel, the third forecast only ties with the empty graph:
    the empty graph is returned for both."""
    available = mask_of(["u_t <- v", "u_t <- u", "u_t <- u_x", "u_t <- u_xx"])
    first, second = mask_of(["u_t <- v"]), mask_of(["u_t <- u"])
    table = np.full(2**10, np.nan)
    table[:16] = 5.0
    for graph, value in (
        (np.zeros(12, bool), 2.0),
        (first, 1.0),
        (second, 2.0),
    ):
        table[graph_code(graph, available)] = value
    result = SimpleNamespace(
        job=SimpleNamespace(forecast=np.array([4, 7, 9])),
        forecast=SimpleNamespace(
            graph=np.array([first, first, second]),
            frequency=np.array([0.5, 0.6, 0.7]),
        ),
        distances=np.array([1.0, 3.0, 2.0]),
        threshold=2.0,
    )
    arrays = {"available": np.tile(available, (10, 1))}
    rows = np.array([4, 7, 9])
    outcome = rule_outcome(result, rows, arrays, np.tile(table, (10, 1)))
    assert outcome["novel"].tolist() == [False, True, False]
    assert outcome["beats_empty"].tolist() == [True, True, False]
    np.testing.assert_array_equal(outcome["j_forecast"], [1.0, 1.0, 2.0])
    np.testing.assert_array_equal(outcome["returned"][0], first)
    assert not outcome["returned"][1:].any()
    assert firing(outcome) == pytest.approx(
        {"novel": 1 / 3, "not_beating_empty": 1 / 3, "fired": 2 / 3}
    )


def test_the_held_out_rule_is_pooled_within_each_seed():
    """Seed 0 finds both samples novel in the lab study, seed 1 neither;
    every forecast beats the empty graph (J 1 against 2)."""
    available = mask_of(["u_t <- v", "u_t <- u"])
    first = mask_of(["u_t <- v"])
    table = np.full(2**10, np.nan)
    table[:4] = 2.0
    table[graph_code(first, available)] = 1.0
    arrays = {"available": np.tile(available, (2, 1))}

    def held(study, seed, rows, distances):
        return SimpleNamespace(
            job=SimpleNamespace(
                study=study,
                forecast=np.array(rows),
                configuration=SimpleNamespace(seed=seed),
            ),
            forecast=SimpleNamespace(
                graph=np.tile(first, (len(rows), 1)),
                frequency=np.ones(len(rows)),
            ),
            distances=np.array(distances),
            threshold=1.0,
        )

    results = [
        held("lab", 0, [0], [2.0]),
        held("lab", 0, [1], [2.0]),
        held("lab", 1, [0], [0.0]),
        held("lab", 1, [1], [0.0]),
        held("structure", 0, [0, 1], [0.0, 2.0]),
        held("structure", 1, [0, 1], [0.0, 0.0]),
    ]
    tables = pooled_firing(results, arrays, np.tile(table, (2, 1)))
    assert tables["lab"]["novel"] == {"mean": 0.5, "min": 0.0, "max": 1.0}
    assert tables["structure"]["fired"] == {
        "mean": 0.25,
        "min": 0.0,
        "max": 0.5,
    }
    assert tables["lab"]["not_beating_empty"]["max"] == 0.0


def fake_tables(arrays):
    """J(g) = |g xor truth| + 0.1 |g|: the truth is the minimiser."""
    losses = np.full((len(arrays["part"]), 2**10), np.nan)
    for row, available in enumerate(arrays["available"]):
        graphs = all_graphs(available)
        differ = (graphs != arrays["truth"][row]).sum(axis=1)
        losses[row, : len(graphs)] = differ + 0.1 * graphs.sum(axis=1)
    return losses


def test_report_tables_of_a_small_experiment():
    arrays = fake_collection()
    conditions, losses = all_conditions(arrays), fake_tables(arrays)
    results = [run_job(j, TINY, arrays, conditions) for j in all_jobs(arrays)]
    grid = [r for r in results if r.job.study == "grid"]
    held = [r for r in results if r.job.study in ("lab", "structure")]
    test = np.flatnonzero(arrays["part"] == TEST)
    table = forecast_table(grid, test, arrays, losses)
    assert set(table) == {"synthetic", "lab", "eq-a", "eq-b", "lab-c", "lab-d"}
    assert table["synthetic"]["samples"] == 8
    assert 0 <= table["lab"]["exact_truth"]["mean"] <= 1
    alarms = false_alarms(grid, test, arrays, losses)
    assert set(alarms) == {"synthetic", "lab"}
    tables = held_out_tables(held, arrays, losses)
    assert tables["lab"]["lab-c"]["models"] == ["lab-c"]
    assert tables["lab"]["lab-c"]["by_kind"]["lab"]["samples"] == 20
    assert set(tables["structure"]["{u_t <- u_xx}"]["by_kind"]) == {
        "synthetic"
    }
    assert set(pooled_firing(held, arrays, losses)) == {"lab", "structure"}
    outside = outside_table(grid[0], grid, arrays, losses)
    assert [entry["alpha"] for entry in outside] == [0.0, 1.0]
    for entry in outside:
        fired = entry["novel"] or not entry["beats_empty"]
        assert (entry["returned"] == "{}") or not fired
        assert entry["returned"] in ("{}", entry["forecast"])


def test_the_constant_baseline_is_the_most_frequent_truth_of_training():
    """Training has eq-a three times out of four; the test samples are all
    lab-d, so the constant graph never matches their truth."""
    arrays = fake_collection()
    train = np.flatnonzero(arrays["part"] == TRAIN)
    keep = np.isin(arrays["model"], ["eq-a", "lab-d"])
    arrays["part"][train[arrays["model"][train] == "lab-d"][4:]] = OUTSIDE
    test = np.flatnonzero((arrays["part"] == TEST) & keep)
    test = test[arrays["model"][test] == "lab-d"]
    rows = np.flatnonzero(keep & (arrays["part"] == TRAIN))
    arrays["part"][np.setdiff1d(train, rows)] = OUTSIDE
    constant, tables = baseline_tables(test, arrays, fake_tables(arrays))
    assert describe(constant) == "{u_t <- v, v_t <- u}"
    assert tables["most frequent truth"]["lab"]["exact_truth"]["mean"] == 0
    assert tables["minimiser of J"]["lab"]["exact_truth"]["mean"] == 1


def test_saved_results_are_checked_against_their_settings(tmp_path):
    for name in EXPERIMENT_MODULES:
        assert (SOURCE_ROOT / "eqgraph" / name).exists(), name
    stamp = experiment_fingerprint(DEFAULT_CONFIG, TINY)
    other = replace(TINY, seeds=(0, 1))
    assert experiment_fingerprint(DEFAULT_CONFIG, other) != stamp
    (tmp_path / "results" / "lab4").mkdir(parents=True)
    arrays = fake_collection()
    job = grid_jobs(arrays, TINY)[0]
    result = run_job(job, TINY, arrays, all_conditions(arrays))
    saved = {"graph": result.forecast.graph}
    save_experiment(tmp_path, saved, {"note": 1}, result.model, stamp)
    loaded = load_experiment(tmp_path, DEFAULT_CONFIG, TINY)
    np.testing.assert_array_equal(loaded["graph"], result.forecast.graph)
    with pytest.raises(ValueError, match="experiment.npz .* rerun"):
        load_experiment(tmp_path, DEFAULT_CONFIG, other)
    with pytest.raises(ValueError, match="main_model.pt .* rerun"):
        load_main_model(tmp_path, DEFAULT_CONFIG, other)
    model = load_main_model(tmp_path, DEFAULT_CONFIG, TINY)
    for key, value in result.model.state_dict().items():
        assert torch.equal(value, model.state_dict()[key])
    assert model.source == result.model.source
    assert len(EDGES) == model.edges
    assert Configuration("random", 0.5, 0).name == "random beta=0.5"


def test_the_experiment_fingerprint_follows_its_code(monkeypatch):
    """An edit of any experiment module, of graphflow or of the script
    gives another fingerprint."""
    stamp = experiment_fingerprint(DEFAULT_CONFIG, TINY)
    read_bytes = Path.read_bytes
    for name in (*EXPERIMENT_MODULES, "train.py", "run_lab4_experiment.py"):

        def edited(path, name=name):
            text = read_bytes(path)
            return text + b"\n" if path.name == name else text

        monkeypatch.setattr(Path, "read_bytes", edited)
        assert experiment_fingerprint(DEFAULT_CONFIG, TINY) != stamp, name

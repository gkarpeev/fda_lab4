"""Tables of the experiment, from job results and the tables of J.

A metric is computed for every seed and summarised over the seeds by its
mean, minimum and maximum (``over_seeds``). Samples are grouped by kind
(synthetic, lab) and by model (``groups``).
"""

from collections import defaultdict

import numpy as np

from graphflow import most_frequent_graph

from .collection import PARTS
from .evaluate import (
    excess_objective,
    matches,
    positions,
    posterior_distances,
    quality,
    spread,
    structure_quality,
)
from .forecast import firing, rule_outcome
from .library import describe

KINDS = ("synthetic", "lab")


def part_rows(arrays, name):
    return np.flatnonzero(arrays["part"] == PARTS.index(name))


def groups(arrays, rows):
    """Rows of each kind of sample and of each model among ``rows``."""
    kinds, names = arrays["kind"][rows], arrays["model"][rows]
    named = {kind: rows[kinds == kind] for kind in KINDS if kind in kinds}
    named.update({str(name): rows[names == name] for name in np.unique(names)})
    return named


def over_seeds(tables):
    """Mean, minimum and maximum over seeds of every number of the tables
    (nested dicts with equal keys); a count of samples must agree."""
    first = tables[0]
    if isinstance(first, dict):
        return {
            key: over_seeds([table[key] for table in tables]) for key in first
        }
    if isinstance(first, (int, np.integer)) and not isinstance(first, bool):
        if len(set(tables)) != 1:
            raise ValueError("Seeds were measured on different samples")
        return int(first)
    values = np.array(tables, dtype=float)
    return {
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def graphs_of(result, rows):
    return result.forecast.graph[positions(result.job.forecast, rows)]


def forecast_table(results, rows, arrays, losses):
    """``quality`` of the forecasts of every group, over the seeds."""
    return over_seeds(
        [
            {
                name: quality(group, graphs_of(r, group), arrays, losses)
                for name, group in groups(arrays, rows).items()
            }
            for r in results
        ]
    )


def posterior_table(results, rows, arrays, losses, seed):
    """Mean total variations of ``posterior_distances`` per group."""
    tables = []
    for result in results:
        finals = result.forecast.finals[positions(result.job.forecast, rows)]
        rng = np.random.default_rng(seed)
        distances = posterior_distances(rows, finals, arrays, losses, rng)
        tables.append(
            {
                name: {
                    key: float(values[np.isin(rows, group)].mean())
                    for key, values in distances.items()
                }
                for name, group in groups(arrays, rows).items()
            }
        )
    return over_seeds(tables)


def validation_match(result, arrays):
    """Share of validation samples whose forecast is the true graph."""
    rows = part_rows(arrays, "validation")
    return float(
        matches(graphs_of(result, rows), arrays["truth"][rows]).mean()
    )


def choose_main(grid, arrays, settings):
    """The source whose networks with beta = main_beta match the truth of the
    validation samples best on average over seeds, and the seed of that
    source that matches best; the test part plays no role."""
    scores = defaultdict(dict)
    for result in grid:
        configuration = result.job.configuration
        if configuration.beta == settings.main_beta:
            match = validation_match(result, arrays)
            scores[configuration.source][configuration.seed] = (match, result)
    source = max(
        settings.sources,
        key=lambda name: np.mean([s for s, _ in scores[name].values()]),
    )
    seed = max(settings.seeds, key=lambda s: (scores[source][s][0], -s))
    return source, scores[source][seed][1]


def baseline_tables(rows, arrays, losses):
    """The minimiser of J and the most frequent true graph of training,
    as tables with one 'seed'."""
    constant, _ = most_frequent_graph(
        arrays["truth"][part_rows(arrays, "train")]
    )
    named = groups(arrays, rows)
    minimiser = {
        name: quality(group, arrays["minimiser"][group], arrays, losses)
        for name, group in named.items()
    }
    fixed = {
        name: structure_quality(
            group, np.tile(constant, (len(group), 1)), arrays
        )
        for name, group in named.items()
    }
    tables = {"minimiser of J": minimiser, "most frequent truth": fixed}
    return constant, {name: over_seeds([t]) for name, t in tables.items()}


def false_alarms(results, rows, arrays, losses):
    """False alarms of the fallback rule on test samples, by kind."""
    return over_seeds(
        [
            {
                kind: firing(rule_outcome(r, group, arrays, losses))
                for kind, group in groups(arrays, rows).items()
                if kind in KINDS
            }
            for r in results
        ]
    )


def pooled_firing(results, arrays, losses):
    """The fallback rule over all held-out samples of each study."""
    tables = {}
    for study in ("lab", "structure"):
        per_seed = defaultdict(list)
        for r in results:
            if r.job.study == study:
                outcome = rule_outcome(r, r.job.forecast, arrays, losses)
                per_seed[r.job.configuration.seed].append(outcome)
        tables[study] = over_seeds(
            [
                firing(
                    {
                        key: np.concatenate([o[key] for o in outcomes])
                        for key in ("novel", "beats_empty")
                    }
                )
                for outcomes in per_seed.values()
            ]
        )
    return tables


def outside_table(main, grid, arrays, losses):
    """Samples outside the library: the main network's forecast, both
    checks and the returned graph; raw forecasts of every network."""
    rows = part_rows(arrays, "outside")
    outcome = rule_outcome(main, rows, arrays, losses)
    table = []
    for at, row in enumerate(rows):
        raw = defaultdict(list)
        for r in grid:
            raw[r.job.configuration.name].append(
                describe(graphs_of(r, [row])[0])
            )
        table.append(
            {
                "alpha": float(arrays["alpha"][row]),
                "minimiser_of_j": describe(arrays["minimiser"][row]),
                "forecast": describe(outcome["graph"][at]),
                "frequency": float(outcome["frequency"][at]),
                "distance": float(outcome["distance"][at]),
                "threshold": main.threshold,
                "novel": bool(outcome["novel"][at]),
                "j_forecast": float(outcome["j_forecast"][at]),
                "j_empty": float(outcome["j_empty"][at]),
                "beats_empty": bool(outcome["beats_empty"][at]),
                "returned": describe(outcome["returned"][at]),
                "raw_forecasts_by_configuration": dict(raw),
            }
        )
    return table


def held_out_tables(results, arrays, losses):
    """Per held-out lab model or true graph and kind of sample: agreement
    with the truth and the minimiser, excess J, the fallback rule."""
    by_name = defaultdict(list)
    for r in results:
        by_name[r.job.study, r.job.held_out].append(r)
    tables = defaultdict(dict)
    for (study, name), seeds in by_name.items():
        rows = seeds[0].job.forecast
        kinds = {k: g for k, g in groups(arrays, rows).items() if k in KINDS}
        per_seed = [
            {
                kind: {
                    **structure_quality(group, graphs_of(r, group), arrays),
                    "excess_objective": spread(
                        excess_objective(
                            group, graphs_of(r, group), arrays, losses
                        )
                    ),
                    **firing(rule_outcome(r, group, arrays, losses)),
                }
                for kind, group in kinds.items()
            }
            for r in seeds
        ]
        tables[study][name] = {
            "models": np.unique(arrays["model"][rows]).tolist(),
            "by_kind": over_seeds(per_seed),
        }
    return dict(tables)

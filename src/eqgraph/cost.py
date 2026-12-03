"""The cost of the laboratory 3 sampler against a forecast of the network.

For one sample both start from the same data and build their own scorer.
The sampler runs the three laboratory 3 chains and computes J of every
graph they visit. The forecast computes the features of its condition
vector (one bootstrap of the largest graph), runs the network and computes
J of two graphs, the forecast and the empty graph, for the fallback rule.
"""

import time

import numpy as np

from .collection import make_samples, models
from .evaluate import objective, positions, scorer_of, spread
from .forecast import forecast
from .targets import lab3_chains


class CountingScorer:
    """A scorer that records every graph whose J the sampler asks for."""

    def __init__(self, scorer):
        self.scorer = scorer
        self.available = scorer.available
        self.graphs = set()

    def loss(self, weight=None):
        loss = self.scorer.loss(weight)

        def counted(mask):
            self.graphs.add(tuple(bool(value) for value in mask))
            return loss(mask)

        return counted

    def informed_weights(self, mask):
        return self.scorer.informed_weights(mask)


def sampler_cost(scorer, config, rng):
    """Distinct graphs whose J the laboratory 3 chains computed, their wall
    time on a fresh scorer, and the chains."""
    counting = CountingScorer(scorer)
    start = time.perf_counter()
    chains = lab3_chains(counting, config, rng)
    return len(counting.graphs), time.perf_counter() - start, chains


def sample_key(arrays, row, config):
    """(kind, index, base) of the base sample of a row, and its level."""
    names = {name: (kind, index) for kind, index, name, *_ in models(config)}
    kind, index = names[str(arrays["model"][row])]
    return (kind, index, int(arrays["base"][row])), int(arrays["level"][row])


def _check_rerun(row, name, rerun, stored):
    if not np.array_equal(rerun, stored):
        raise ValueError(
            f"Sample {row}: the rerun {name} differ from the build"
        )


def measure_cost(row, model, seed, settings, arrays, conditions, config):
    """Wall times of the laboratory 3 sampler and of a forecast (with its
    ``ForecastSettings``) for the sample ``row``, each on a fresh scorer.
    The rerun chains must give the stored draws, and the rerun features
    the stored ones, from which ``conditions[row]`` was made."""
    key, level = sample_key(arrays, row, config)
    sample = make_samples(key, config)[2][level]
    start = time.perf_counter()
    scorer, rng = scorer_of(sample, key, level, config)
    preparation = time.perf_counter() - start
    graphs, sampler_seconds, chains = sampler_cost(scorer, config, rng)
    draws = np.concatenate(
        [chain.states[config.burn_in + 1 :: config.thin] for chain in chains]
    )
    stored = arrays["draws"][row][:, scorer.available]
    _check_rerun(row, "draws", draws, stored)
    scorer, _ = scorer_of(sample, key, level, config)
    start = time.perf_counter()
    features = scorer.features()
    condition_seconds = time.perf_counter() - start
    for name in ("cosines", "signal", "instability"):
        _check_rerun(row, name, getattr(features, name), arrays[name][row])
    start = time.perf_counter()
    made = forecast(
        model,
        conditions[row][None],
        arrays["available"][row][None],
        [row],
        seed,
        settings,
    )
    forecast_seconds = time.perf_counter() - start
    start = time.perf_counter()
    loss = scorer.loss()
    graph = made.graph[0]
    objective_values = [loss(graph), loss(np.zeros_like(graph))]
    return {
        "row": row,
        "graphs": graphs,
        "preparation_seconds": preparation,
        "sampler_seconds": sampler_seconds,
        "condition_seconds": condition_seconds,
        "forecast_seconds": forecast_seconds,
        "objective_seconds": time.perf_counter() - start,
        "graph": graph,
        "objective": objective_values,
    }


def check_costs(costs, main, arrays, losses):
    """A sample forecast alone must get the main network's forecast, and J
    on its fresh scorer must equal the table."""
    for record in costs:
        row = record["row"]
        at = positions(main.job.forecast, [row])
        expected = main.forecast.graph[at][0]
        if not np.array_equal(record["graph"], expected):
            raise ValueError(f"Sample {row}: the forecast alone differs")
        table = objective(
            losses[[row]], [expected], arrays["available"][[row]]
        )
        if not np.isclose(record["objective"][0], table[0], rtol=1e-9):
            raise ValueError(f"Sample {row}: J differs from its table")


FORECAST_PARTS = ("condition_seconds", "forecast_seconds", "objective_seconds")


def cost_table(records):
    """Distinct graphs and wall times of the sampler against the forecast.
    Building the scorer is common to both: the first ratio leaves it out,
    the second adds it to both sides."""

    def column(name):
        return np.array([record[name] for record in records], dtype=float)

    names = ("preparation_seconds", "sampler_seconds", *FORECAST_PARTS)
    sampler, common = column("sampler_seconds"), column("preparation_seconds")
    forecast_total = sum(column(name) for name in FORECAST_PARTS)
    return {
        "samples": len(records),
        "distinct_graphs": {
            **spread(column("graphs")),
            "mean": float(column("graphs").mean()),
            "max": float(column("graphs").max()),
        },
        **{
            name: {
                "median": float(np.median(column(name))),
                "total": float(column(name).sum()),
            }
            for name in names
        },
        "sampler_over_forecast_median": float(
            np.median(sampler / forecast_total)
        ),
        "with_preparation_median": float(
            np.median((common + sampler) / (common + forecast_total))
        ),
    }

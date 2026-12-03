"""Exact J of every graph of a sample, and the metrics of forecasts.

``score_base`` rebuilds a base sample and its copies from their seeds:
collection.make_samples and the SCORING streams reproduce the build, so J
equals that of the collection. It enumerates J over every graph on the
available edges (at most 2^10); the J of any forecast is then a lookup in
that table (``objective``).
"""

from dataclasses import dataclass

import numpy as np

from graphflow import graph_frequencies, total_variation
from graphmh import gibbs_distribution

from .collection import SCORING, generator, make_samples, models
from .inherit import regression_moments
from .library import CHILDREN
from .scoring import TARGET, SampleScorer
from .targets import exact_losses

# Tables of J have one slot per graph on at most ten available edges.
TABLE_SIZE = 2**10


@dataclass(frozen=True)
class Scored:
    """J of every graph (NaN past 2^k) and the regression moments of one
    sample, rebuilt from its seeds."""

    level: int
    losses: np.ndarray
    gram: np.ndarray
    variance: np.ndarray


def scorer_of(sample, key, level, config):
    """The scorer of sample (key, level) and its SCORING stream, advanced
    as in the build (collection.score_sample): the stream next drives the
    build's chains."""
    rng = generator(config, key, level, SCORING)
    return SampleScorer(sample, config, rng), rng


def score_base(key, config):
    """``Scored`` of a base sample and of each of its copies."""
    scored = []
    for level, sample in enumerate(make_samples(key, config)[2]):
        scorer, _ = scorer_of(sample, key, level, config)
        losses = np.full(TABLE_SIZE, np.nan)
        exact = exact_losses(scorer, config.stability_weight)
        losses[: len(exact)] = exact
        gram, variance = regression_moments(scorer.rows, scorer.variance)
        scored.append(Scored(level, losses, gram, variance))
    return scored


def tables_by_row(arrays, keys, scored, config):
    """Tables of J, Gram matrices and s^2 in the rows of the collection;
    ``scored`` holds the ``score_base`` of every base key of ``keys``."""
    names = {(kind, index): name for kind, index, name, *_ in models(config)}
    where = {
        (str(model), int(base), int(level)): row
        for row, (model, base, level) in enumerate(
            zip(arrays["model"], arrays["base"], arrays["level"])
        )
    }
    count, slots = len(arrays["model"]), TARGET + 1
    losses = np.full((count, TABLE_SIZE), np.nan)
    gram = np.zeros((count, len(CHILDREN), slots, slots))
    variance = np.zeros((count, len(CHILDREN)))
    for (kind, index, base), levels in zip(keys, scored):
        for item in levels:
            row = where[names[kind, index], base, item.level]
            losses[row], gram[row] = item.losses, item.gram
            variance[row] = item.variance
    return losses, gram, variance


def _rebuild_error(arrays, rows, what, largest=None):
    """An error that names the first differing sample, the number of
    differing samples and the largest difference."""
    row = rows[0]
    count = f"{len(rows)} of {len(arrays['available'])} samples"
    if largest is not None:
        count += f"; the largest difference is {largest:.3g}"
    return ValueError(
        f"{what} in {count}. The first is row {row}: model "
        f"{arrays['model'][row]}, base {arrays['base'][row]}, level "
        f"{arrays['level'][row]}. Rebuild the collection: "
        "scripts/build_lab4_collection.py --rebuild"
    )


def _check_close(arrays, name, rebuilt, rtol, atol):
    """Error unless every rebuilt value is within atol + rtol * |stored|
    of the collection; NaN is never close."""
    stored = arrays[name]
    close = np.isclose(rebuilt, stored, rtol=rtol, atol=atol)
    rows = np.flatnonzero(~close.reshape(len(close), -1).all(axis=1))
    if len(rows):
        largest = float(np.max(np.abs(rebuilt - stored)[~close]))
        what = f"The rebuilt values of {name} differ"
        raise _rebuild_error(arrays, rows, what, largest)


def check_rebuild(arrays, losses, gram, variance):
    """The rebuilt samples must be those of the collection: the minimiser
    of every table of J is the stored minimiser, and the moments give the
    stored cosines and signal. Returns the number of samples checked; an
    error names the first sample that differs."""
    missing, other = [], []
    for row, available in enumerate(arrays["available"]):
        size = 2 ** int(available.sum())
        if not np.all(np.isfinite(losses[row, :size])):
            missing.append(row)
        elif int(np.argmin(losses[row, :size])) != graph_code(
            arrays["minimiser"][row], available
        ):
            other.append(row)
    if missing:
        raise _rebuild_error(arrays, missing, "J is missing for a graph")
    if other:
        what = "The rebuilt J has another minimiser"
        raise _rebuild_error(arrays, other, what)
    norms = np.sqrt(np.einsum("ncii->nci", gram))
    outer = norms[..., :, None] * norms[..., None, :]
    cosines = np.divide(gram, outer, out=np.zeros_like(gram), where=outer > 0)
    signal = np.divide(
        gram[..., TARGET, TARGET],
        variance,
        out=np.zeros_like(variance),
        where=variance > 0,
    )
    _check_close(arrays, "cosines", cosines, rtol=0, atol=1e-9)
    _check_close(arrays, "signal", signal, rtol=1e-9, atol=0)
    return len(losses)


def graph_code(graph, available):
    """Position of a graph in the table of J of a sample: the binary
    number of its available edges, the first one highest (as all_masks)."""
    graph = np.asarray(graph, dtype=bool)
    if np.any(graph & ~available):
        raise ValueError("The graph has an edge that the sample lacks")
    bits = graph[available].astype(int)
    return int(bits @ (1 << np.arange(len(bits) - 1, -1, -1)))


def objective(losses, graphs, available):
    """J of graphs (n, K) from the tables (n, TABLE_SIZE) of their samples."""
    return np.array(
        [
            table[graph_code(graph, mask)]
            for table, graph, mask in zip(losses, graphs, available)
        ]
    )


def positions(forecast_rows, rows):
    """Positions of the collection rows ``rows`` among ``forecast_rows``
    (sorted), the samples that a job forecast."""
    at = np.searchsorted(forecast_rows, rows)
    at = np.minimum(at, len(forecast_rows) - 1)
    if not np.array_equal(forecast_rows[at], rows):
        raise ValueError("The job did not forecast these samples")
    return at


def matches(first, second):
    return np.all(np.asarray(first) == np.asarray(second), axis=1)


def jaccard_distances(first, second):
    """Row-wise 1 - |A & B| / |A | B|; two empty graphs coincide."""
    first, second = np.asarray(first, bool), np.asarray(second, bool)
    union = (first | second).sum(axis=1)
    common = (first & second).sum(axis=1)
    share = np.divide(common, union, out=np.ones(len(union)), where=union > 0)
    return 1.0 - share


def copy_agreement(graphs, base_ids, levels):
    """Stability of forecasts to the intervention, per base sample.

    ``base_ids`` names the base sample of every row and ``levels`` its
    level (0 for the base). For every base sample: whether all its levels
    got one graph, and the mean Jaccard distance between the forecast of
    the base and those of its copies.
    """
    same, distance = [], []
    for base in np.unique(base_ids):
        rows = np.flatnonzero(base_ids == base)
        order = rows[np.argsort(levels[rows])]
        if levels[order[0]] != 0 or len(order) < 2:
            raise ValueError(f"Base sample {base} lacks its base or copies")
        first, copies = graphs[order[0]], graphs[order[1:]]
        same.append(bool(np.all(copies == first)))
        distance.append(jaccard_distances(copies, first[None]).mean())
    return np.array(same), np.array(distance)


def spread(values):
    """Median and 90th percentile."""
    values = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
    }


def structure_quality(rows, graphs, arrays):
    """Agreement of graphs (one per sample of ``rows``) with the true graph
    and with the minimiser of J."""
    truth, minimiser = arrays["truth"][rows], arrays["minimiser"][rows]
    return {
        "samples": len(rows),
        "exact_truth": float(matches(graphs, truth).mean()),
        "jaccard_truth": float(jaccard_distances(graphs, truth).mean()),
        "exact_minimiser": float(matches(graphs, minimiser).mean()),
    }


def excess_objective(rows, graphs, arrays, losses):
    """J(graph) - J(minimiser) of every sample; never negative."""
    available = arrays["available"][rows]
    excess = objective(losses[rows], graphs, available) - objective(
        losses[rows], arrays["minimiser"][rows], available
    )
    if np.any(excess < 0):
        raise ValueError("A graph has a lower J than the minimiser of J")
    return excess


def quality(rows, graphs, arrays, losses):
    """Structure, excess objective and stability to the intervention."""
    base_ids = np.char.add(
        arrays["model"][rows], arrays["base"][rows].astype(str)
    )
    same, distance = copy_agreement(graphs, base_ids, arrays["level"][rows])
    return {
        **structure_quality(rows, graphs, arrays),
        "excess_objective": spread(
            excess_objective(rows, graphs, arrays, losses)
        ),
        "same_graph_all_levels": float(same.mean()),
        "jaccard_base_to_copies": float(distance.mean()),
    }


def posterior_distances(rows, finals, arrays, losses, rng):
    """Total variation of the network's final graphs (one (D, K) array per
    sample of ``rows``) against the stored sampler draws and against the
    exact pi(G) ~ exp(-J); with the TV of the draws against pi, and the
    floor: the TV between two samples of pi of the same sizes."""
    distances = []
    for row, final in zip(rows, finals):
        available = arrays["available"][row]
        exact = gibbs_distribution(losses[row, : 2 ** int(available.sum())])
        network = graph_frequencies(final, available)
        draws = graph_frequencies(arrays["draws"][row], available)
        floor = total_variation(
            rng.multinomial(len(final), exact) / len(final),
            rng.multinomial(len(arrays["draws"][row]), exact)
            / len(arrays["draws"][row]),
        )
        distances.append(
            [
                total_variation(network, draws),
                total_variation(network, exact),
                total_variation(draws, exact),
                floor,
            ]
        )
    names = ("network_draws", "network_exact", "draws_exact", "floor")
    return dict(zip(names, np.array(distances).T))

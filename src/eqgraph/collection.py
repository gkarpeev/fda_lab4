"""The collection: synthetic, lab and outside samples, targets and split.

A model is a synthetic equation, a laboratory 1 project inside the library
or the sample outside it (labs.py). A sample is identified by (model, base,
level): level 0 is a base sample, level j > 0 its copy after the
intervention with alpha = copy_levels[j - 1], which keeps the ground truth
of its base. Every random stream is seeded by (seed, model, base, level,
purpose), so the build is reproducible and any sample can be rebuilt on its
own.

A sample outside the library has no true graph: ``has_truth`` is False and
its truth arrays are NaN. Its all-false ``truth`` row only fills the array;
it is not the empty graph. Such a sample belongs to the part "outside",
never to training, validation or test.
"""

import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from .equations import EQUATIONS
from .labs import lab_models, outside_models
from .library import CHILDREN, EDGES
from .sample import intervene, standard_noise
from .scoring import SampleScorer
from .synthetic import synthetic_sample
from .targets import sample_targets

SETUP, COPY, SCORING, SPLIT = range(4)  # purposes of the random streams
PARTS = ("train", "validation", "test", "outside")
OUTSIDE = PARTS.index("outside")
LAB_MODELS = {"lab": lab_models, "outside": outside_models}
STREAMS = {"lab": 1000, "outside": 2000}  # mark the non-synthetic streams


def generator(config, key, level, purpose):
    """Random stream of one purpose for the sample (key, level)."""
    kind, index, base = key
    prefix = (index,) if kind == "synthetic" else (STREAMS[kind], index)
    return np.random.default_rng([config.seed, *prefix, base, level, purpose])


def make_samples(key, config):
    """Truth (None outside the library), true or expected weights, the base
    sample and its copies."""
    kind, index, base = key
    rng = generator(config, key, 0, SETUP)
    if kind == "synthetic":
        setup, sample = synthetic_sample(index, config, rng)
        truth, weights = setup.graph, setup.weights
    else:
        model = LAB_MODELS[kind](config)[index]
        sample = model.make(base, config, rng)
        truth, weights = model.truth, model.expected
    if (truth is None) != (kind == "outside"):
        raise ValueError(
            f"{kind} model {index}: a sample lacks a true graph exactly "
            "when it is outside the library"
        )
    samples = [sample]
    for level, alpha in enumerate(config.copy_levels, start=1):
        rng = generator(config, key, level, COPY)
        samples.append(intervene(sample, alpha, standard_noise(sample, rng)))
    return truth, weights, samples


def graph_fit(scorer, graph):
    """Weights of a graph, R^2 = 1 - RSS / y'y per child (NaN for a child
    that the sample does not have) and the fit X w of every child."""
    weights = scorer.fit(graph)
    r2 = np.full(len(CHILDREN), np.nan)
    fitted = {}
    for child, part in scorer.rows.items():
        present = [edge for edge in part.edges if graph[edge]]
        columns = [part.edges.index(edge) for edge in present]
        fitted[child] = part.X[:, columns] @ weights[present]
        residual = part.y - fitted[child]
        r2[CHILDREN.index(child)] = 1 - residual @ residual / (part.y @ part.y)
    return weights, r2, fitted


def truth_checks(scorer, truth, counts):
    """Fit of the true graph; NaN for a sample without one."""
    if truth is None:
        return {
            "truth": np.zeros(len(EDGES), dtype=bool),
            "has_truth": False,
            "truth_weights": np.full(len(EDGES), np.nan),
            "r2_truth": np.full(len(CHILDREN), np.nan),
            "chi2_truth": np.nan,
            "dof_truth": np.nan,
        }
    weights, r2, _ = graph_fit(scorer, truth)
    return {
        "truth": truth,
        "has_truth": True,
        "truth_weights": weights,
        "r2_truth": r2,
        "chi2_truth": scorer.chi2(truth),
        "dof_truth": int(counts.sum()) - int(truth.sum()),
    }


def score_sample(sample, truth, config, rng):
    """Features, targets and checks of one sample; ``truth`` may be None."""
    scorer = SampleScorer(sample, config, rng)
    features = scorer.features()
    targets = sample_targets(scorer, config, rng)
    counts = np.array([scorer.counts.get(child, 0) for child in CHILDREN])
    minimiser_weights, r2_minimiser, _ = graph_fit(scorer, targets.minimiser)
    record = {
        "available": features.available,
        "cosines": features.cosines,
        "signal": features.signal,
        "instability": features.instability,
        "rows": counts,
        "minimiser": targets.minimiser,
        "minimiser_without_stability": targets.minimiser_without_stability,
        "minimiser_weights": minimiser_weights,
        "r2_minimiser": r2_minimiser,
        "r2_full": graph_fit(scorer, features.available)[1],
        "draws": targets.draws,
        "sampler_found_minimiser": targets.sampler_found_minimiser,
        "total_variation": targets.total_variation,
    }
    record.update(truth_checks(scorer, truth, counts))
    return record


def models(config):
    """(kind, index, name, topic, base samples, group size) of each model."""
    synthetic = [
        (
            "synthetic",
            e.number,
            f"eq{e.number:02d}",
            e.number,
            config.base_samples,
            1,
        )
        for e in EQUATIONS
    ]
    labs = [
        (kind, index, m.name, m.topic, m.bases, m.per_group)
        for kind, make in LAB_MODELS.items()
        for index, m in enumerate(make(config))
    ]
    return synthetic + labs


def build_base(key, config):
    """Records of a base sample and of its copies.

    ``seconds`` is the compute time of a record; for the base sample it
    includes making the sample (simulation, loading).
    """
    kind, index, base = key
    try:
        start = time.perf_counter()
        truth, weights, samples = make_samples(key, config)
        if weights is None:
            weights = np.full(len(EDGES), np.nan)
        records = []
        for level, sample in enumerate(samples):
            rng = generator(config, key, level, SCORING)
            record = score_sample(sample, truth, config, rng)
            record.update(
                level=level,
                alpha=config.copy_levels[level - 1] if level else 0.0,
                noise=next(iter(sample.noise.values())),
                weights=weights,
                seconds=time.perf_counter() - start,
            )
            records.append(record)
            start = time.perf_counter()
    except (RuntimeError, ValueError) as error:
        # A worker's traceback does not say which sample failed.
        raise RuntimeError(
            f"{kind} model {index}, base sample {base}: {error}"
        ) from error
    return records


def part_counts(groups, config):
    """Numbers of train, validation and test groups of one model.

    The shares of ``config.split`` give the counts. A model with fewer than
    ``config.validation_groups`` groups puts its validation groups into
    training, and a model with two or more groups always gets a test group,
    taken from training if the shares gave none.
    """
    bounds = np.round(np.cumsum(config.split)[:-1] * groups).astype(int)
    first, second = (int(bound) for bound in bounds)
    train, validation, test = first, second - first, groups - second
    if groups < config.validation_groups:
        train, validation = train + validation, 0
    if groups >= 2 and test == 0:
        train, test = train - 1, 1
    if train < 1:
        raise ValueError(
            f"Shares {config.split} leave no training group of {groups}"
        )
    return train, validation, test


def assign_parts(config):
    """Part of every base sample, drawn per model and group of data.

    Base samples of one group share data; they and their copies go to one
    part. A synthetic base sample is a group of its own. Samples outside
    the library go to the part "outside".
    """
    parts = {}
    for kind, index, _, _, count, per_group in models(config):
        if kind == "outside":
            parts.update({(kind, index, b): OUTSIDE for b in range(count)})
            continue
        groups = -(-count // per_group)
        train, validation, _ = part_counts(groups, config)
        bounds = (train, train + validation)
        rng = generator(config, (kind, index, 0), 0, SPLIT)
        for rank, group in enumerate(rng.permutation(groups)):
            part = int(np.searchsorted(bounds, rank, side="right"))
            for base in range(group * per_group, (group + 1) * per_group):
                parts[kind, index, base] = part
    return parts


def build(config, workers=None):
    """Every sample of the collection as arrays with one row per sample."""
    described = models(config)
    keys = [
        (kind, index, base)
        for kind, index, _, _, count, _ in described
        for base in range(count)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups = list(pool.map(partial(build_base, config=config), keys))
    parts = assign_parts(config)
    names = {
        (kind, index): (name, topic, per_group)
        for kind, index, name, topic, _, per_group in described
    }
    records = []
    for key, group in zip(keys, groups):
        kind, index, base = key
        name, topic, per_group = names[kind, index]
        for record in group:
            record.update(
                kind=kind,
                model=name,
                equation=topic,
                base=base,
                group=base // per_group,
                part=parts[key],
            )
            records.append(record)
    return {
        name: np.array([record[name] for record in records])
        for name in records[0]
    }

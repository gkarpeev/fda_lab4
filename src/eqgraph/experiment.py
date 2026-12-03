"""Which networks learn from which samples.

A ``Job`` is one network: its configuration, the samples it trains on and
stops early on, and the samples it forecasts. Every job trains only on the
part "train" and stops only on the part "validation" (``_job`` is the one
place that picks them); the parts "test" and "outside" are only forecast.
Workers of the script call ``setup_worker`` once and then ``job_in_worker``.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from graphflow import SOURCES, EdgeDenoiser, TrainingSettings

from .collection import PARTS
from .config import DEFAULT_CONFIG
from .features import condition_vectors
from .forecast import (
    Configuration,
    Forecast,
    ForecastSettings,
    forecast,
    nearest_distances,
    train,
)
from .library import describe
from .results import load


@dataclass(frozen=True)
class ExperimentSettings:
    """Every number of the experiment; graphflow's training defaults."""

    sources: tuple[str, ...] = SOURCES
    betas: tuple[float, ...] = (0.0, 0.5, 1.0)
    seeds: tuple[int, ...] = (0, 1, 2)
    main_beta: float = 0.5
    novelty_quantile: float = 0.99
    training: TrainingSettings = field(default_factory=TrainingSettings)
    forecast: ForecastSettings = field(default_factory=ForecastSettings)
    # Strengths of the pull towards the previous weights (inherit.py) and
    # the largest change of the final weights from least squares allowed.
    strengths: tuple[float, ...] = (0.0, *(10.0**k for k in range(-3, 7)))
    weight_change: float = 0.01
    cost_samples: int = 100
    cost_seed: int = 0


@dataclass(frozen=True)
class Job:
    """One network. ``study`` is "grid", "gains", "lab" or "structure";
    ``held_out`` names the lab model or true graph that the network never
    sees ("" for none). Rows are sorted indices into the collection."""

    study: str
    held_out: str
    configuration: Configuration
    train: np.ndarray
    validation: np.ndarray
    forecast: np.ndarray


def part_mask(arrays, *names):
    return np.isin(arrays["part"], [PARTS.index(name) for name in names])


def _job(study, held_out, configuration, arrays, out=None):
    """A network that never sees the samples ``out`` (a mask): it trains on
    the rest of the part "train", stops on the rest of "validation", and
    forecasts ``out``; with nothing held out it forecasts the parts
    validation, test and outside."""
    if out is None:
        kept = np.ones(len(arrays["part"]), dtype=bool)
        out = part_mask(arrays, "validation", "test", "outside")
    else:
        kept = ~out
    return Job(
        study,
        held_out,
        configuration,
        train=np.flatnonzero(kept & part_mask(arrays, "train")),
        validation=np.flatnonzero(kept & part_mask(arrays, "validation")),
        forecast=np.flatnonzero(out),
    )


def grid_jobs(arrays, settings):
    """Every source, beta and seed."""
    return [
        _job("grid", "", Configuration(source, beta, seed), arrays)
        for source in settings.sources
        for beta in settings.betas
        for seed in settings.seeds
    ]


def gains_jobs(arrays, settings, source):
    """The main configuration with the removal gains in the condition."""
    return [
        _job(
            "gains",
            "",
            Configuration(source, settings.main_beta, seed, True),
            arrays,
        )
        for seed in settings.seeds
    ]


def held_out_jobs(arrays, settings, source):
    """The main configuration without one lab model, and without one true
    graph (every sample that has it): the network forecasts those samples."""
    held_out = [
        ("lab", str(name), arrays["model"] == name)
        for name in np.unique(arrays["model"][arrays["kind"] == "lab"])
    ]
    for graph in np.unique(arrays["truth"][arrays["has_truth"]], axis=0):
        same = arrays["has_truth"] & np.all(arrays["truth"] == graph, axis=1)
        held_out.append(("structure", describe(graph), same))
    return [
        _job(
            study,
            name,
            Configuration(source, settings.main_beta, seed),
            arrays,
            out,
        )
        for study, name, out in held_out
        for seed in settings.seeds
    ]


@dataclass(frozen=True)
class JobResult:
    """A trained network and its forecasts of ``job.forecast``, with the
    distance of each forecast sample to its nearest training sample and
    the novelty threshold: that distance's quantile over validation."""

    job: Job
    model: EdgeDenoiser
    epochs: int
    best_epoch: int
    seconds: float
    forecast: Forecast
    distances: np.ndarray
    threshold: float


def all_conditions(arrays):
    """Condition vectors without and with the removal gains."""
    return {gains: condition_vectors(arrays, gains) for gains in (False, True)}


def run_job(job, settings, arrays, conditions):
    start = time.perf_counter()
    configuration = job.configuration
    condition = conditions[configuration.removal]
    trained = train(
        arrays,
        condition,
        job.train,
        job.validation,
        configuration,
        settings.training,
    )
    made = forecast(
        trained.model,
        condition[job.forecast],
        arrays["available"][job.forecast],
        job.forecast,
        configuration.seed,
        settings.forecast,
    )
    reference = condition[job.train]
    validation = nearest_distances(reference, condition[job.validation])
    return JobResult(
        job,
        trained.model,
        epochs=len(trained.train_loss),
        best_epoch=trained.best_epoch,
        seconds=time.perf_counter() - start,
        forecast=made,
        distances=nearest_distances(reference, condition[job.forecast]),
        threshold=float(np.quantile(validation, settings.novelty_quantile)),
    )


# Every worker process loads the collection once and computes the
# condition vectors; torch gets one thread, since processes share cores.
_shared = {}


def setup_worker(root):
    torch.set_num_threads(1)
    arrays = load(root, DEFAULT_CONFIG)
    _shared.update(arrays=arrays, conditions=all_conditions(arrays))


def job_in_worker(job, settings):
    return run_job(job, settings, _shared["arrays"], _shared["conditions"])

"""Train the flow network on the collection, forecast graphs, measure them.

    .venv/bin/python scripts/run_lab4_experiment.py [--workers N] [--rerun]

Parallel processes compute the exact J of every graph of every sample
(rebuilt from its seeds) and the networks of every source, beta and seed.
The main configuration is beta = 0.5 with the source whose networks match
the truth of the validation samples best. For it they then run the
ablation with the removal gains, the networks that never see one lab
model or one true graph, and the cost of a forecast against the
laboratory 3 sampler. Writes results/lab4/experiment_summary.json,
experiment.npz and main_model.pt; an experiment made with the current
collection, settings and code is kept unless --rerun is given.
"""

import argparse
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from eqgraph.archive import experiment_fingerprint, is_current, save_experiment
from eqgraph.collection import models
from eqgraph.config import DEFAULT_CONFIG
from eqgraph.cost import FORECAST_PARTS, check_costs, cost_table, measure_cost
from eqgraph.evaluate import (
    check_rebuild,
    positions,
    score_base,
    tables_by_row,
)
from eqgraph.experiment import (
    ExperimentSettings,
    gains_jobs,
    grid_jobs,
    held_out_jobs,
    job_in_worker,
    setup_worker,
)
from eqgraph.features import condition_vectors
from eqgraph.forecast import rule_outcome
from eqgraph.inherit import choose_strength, inherited_weights, strength_curve
from eqgraph.library import describe
from eqgraph.report import (
    KINDS,
    baseline_tables,
    choose_main,
    false_alarms,
    forecast_table,
    held_out_tables,
    outside_table,
    over_seeds,
    part_rows,
    pooled_firing,
    posterior_table,
    validation_match,
)
from eqgraph.results import load

ROOT = Path(__file__).resolve().parents[1]


def run(settings, arrays, workers, say):
    """All parallel work: the grid and the tables of J, then the networks
    of the main configuration, then the cost; returns the raw results."""
    keys = [
        (kind, index, base)
        for kind, index, _, _, count, _ in models(DEFAULT_CONFIG)
        for base in range(count)
    ]
    with ProcessPoolExecutor(
        workers, initializer=setup_worker, initargs=(ROOT,)
    ) as pool:
        grid = [
            pool.submit(job_in_worker, job, settings)
            for job in grid_jobs(arrays, settings)
        ]
        scoring = [
            pool.submit(score_base, key, DEFAULT_CONFIG) for key in keys
        ]
        grid = [future.result() for future in grid]
        source, main = choose_main(grid, arrays, settings)
        say(f"{len(grid)} grid networks; main {main.job.configuration.name}")
        later = [
            pool.submit(job_in_worker, job, settings)
            for job in gains_jobs(arrays, settings, source)
            + held_out_jobs(arrays, settings, source)
        ]
        scored = [future.result() for future in scoring]
        tables = tables_by_row(arrays, keys, scored, DEFAULT_CONFIG)
        checked = check_rebuild(arrays, *tables)
        say(f"J of every graph of {checked} samples, minimisers reproduced")
        later = [future.result() for future in later]
        say(f"{len(later)} networks with gains or a held-out model or graph")
    # The cost is measured alone, after the pool: next to busy processes
    # the wall times are 1.5 to 3 times longer. One torch thread, as in the
    # workers.
    torch.set_num_threads(1)
    test = part_rows(arrays, "test")
    rng = np.random.default_rng(settings.cost_seed)
    rows = np.sort(rng.choice(test, settings.cost_samples, replace=False))
    conditions = condition_vectors(arrays)
    seed = main.job.configuration.seed
    costs = [
        measure_cost(
            row,
            main.model,
            seed,
            settings.forecast,
            arrays,
            conditions,
            DEFAULT_CONFIG,
        )
        for row in rows
    ]
    say(f"cost of the sampler and of a forecast on {len(rows)} samples")
    return grid, main, later, tables, checked, costs


def by_configuration(grid):
    named = {}
    for result in grid:
        named.setdefault(result.job.configuration.name, []).append(result)
    return named


def summarize(settings, arrays, grid, main, later, tables, checked, costs):
    """Every table of the experiment, and the per-step weights of the main
    network's chains at the chosen strength."""
    losses, gram, variance = tables
    check_costs(costs, main, arrays, losses)
    test = part_rows(arrays, "test")
    named = by_configuration(grid)
    main_name = main.job.configuration.name
    gains = [r for r in later if r.job.study == "gains"]
    held = [r for r in later if r.job.study != "gains"]
    constant, baselines = baseline_tables(test, arrays, losses)
    chains = main.forecast.chain[positions(main.job.forecast, test)]
    moments = [(gram[row], variance[row]) for row in test]
    curve = strength_curve(chains, moments, settings.strengths)
    strength = choose_strength(curve, settings.weight_change)
    weights = np.array(
        [
            inherited_weights(chain, gram[row], variance[row], strength)
            for chain, row in zip(main.forecast.chain, main.job.forecast)
        ]
    )
    summary = {
        "settings": asdict(settings),
        "collection": asdict(DEFAULT_CONFIG),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "samples_rebuilt_with_their_minimiser": checked,
        "training": [
            {
                "study": r.job.study,
                "held_out": r.job.held_out,
                "configuration": r.job.configuration.name,
                "seed": r.job.configuration.seed,
                "epochs": r.epochs,
                "best_epoch": r.best_epoch,
                "seconds": r.seconds,
            }
            for r in grid + later
        ],
        "selection": {
            "validation_exact_truth": {
                name: over_seeds(
                    [validation_match(r, arrays) for r in results]
                )
                for name, results in named.items()
            },
            "main_configuration": main_name,
            "main_seed": main.job.configuration.seed,
        },
        "configurations": {
            name: forecast_table(results, test, arrays, losses)
            for name, results in named.items()
        },
        "posterior": {
            name: posterior_table(results, test, arrays, losses, seed=0)
            for name, results in named.items()
            if results[0].job.configuration.beta == 0
        },
        "gains": forecast_table(gains, test, arrays, losses),
        "baselines": baselines,
        "constant_graph": describe(constant),
        "held_out": held_out_tables(held, arrays, losses),
        "fallback": {
            "test": false_alarms(named[main_name], test, arrays, losses),
            "held_out": pooled_firing(held, arrays, losses),
            "outside": outside_table(main, grid, arrays, losses),
        },
        "inheritance": {
            "strength": strength,
            "strength_by_p90": choose_strength(
                curve, settings.weight_change, "p90"
            ),
            "curve": curve,
            "last_step_changed_graph": float(
                np.mean(np.any(chains[:, -1] != chains[:, -2], axis=1))
            ),
        },
        "cost": cost_table(costs),
    }
    return summary, weights


def saved_arrays(arrays, grid, main, later, weights, losses, costs):
    """Per-sample forecasts of every network; for the main network its
    chains, their weights and the outcome of the fallback rule."""
    named = by_configuration(grid)
    names = list(named)
    gains = [r for r in later if r.job.study == "gains"]
    held = [r for r in later if r.job.study != "gains"]
    outcome = rule_outcome(main, main.job.forecast, arrays, losses)
    saved = {
        "rows": main.job.forecast,
        "configurations": np.array(names),
        "grid_graph": np.array(
            [[r.forecast.graph for r in named[n]] for n in names]
        ),
        "grid_frequency": np.array(
            [[r.forecast.frequency for r in named[n]] for n in names]
        ),
        "grid_distance": np.array(
            [[r.distances for r in named[n]] for n in names]
        ),
        "grid_threshold": np.array(
            [[r.threshold for r in named[n]] for n in names]
        ),
        "gains_graph": np.array([r.forecast.graph for r in gains]),
        "gains_frequency": np.array([r.forecast.frequency for r in gains]),
        "main_configuration": np.array(main.job.configuration.name),
        "main_seed": np.array(main.job.configuration.seed),
        "main_chain": main.forecast.chain,
        "main_weights": weights,
        "main_novel": outcome["novel"],
        "main_objective": outcome["j_forecast"],
        "main_empty_objective": outcome["j_empty"],
        "main_returned": outcome["returned"],
        "held_out_study": np.array([r.job.study for r in held]),
        "held_out_name": np.array([r.job.held_out for r in held]),
        "held_out_seed": np.array([r.job.configuration.seed for r in held]),
        "held_out_threshold": np.array([r.threshold for r in held]),
        "held_out_job": np.concatenate(
            [np.full(len(r.job.forecast), i) for i, r in enumerate(held)]
        ),
        "held_out_rows": np.concatenate([r.job.forecast for r in held]),
        "held_out_graph": np.concatenate([r.forecast.graph for r in held]),
        "held_out_frequency": np.concatenate(
            [r.forecast.frequency for r in held]
        ),
        "held_out_distance": np.concatenate([r.distances for r in held]),
    }
    columns = ("row", "graphs", "preparation_seconds", "sampler_seconds")
    for key in columns + FORECAST_PARTS:
        saved[f"cost_{key}"] = np.array([record[key] for record in costs])
    return saved


def print_summary(summary):
    """The main configuration: its share of test samples whose forecast is
    the true graph, against the minimiser of J, and the cost ratio."""
    selection = summary["selection"]
    main = selection["main_configuration"]
    print(f"Main configuration {main}, seed {selection['main_seed']}")
    minimiser = summary["baselines"]["minimiser of J"]
    for kind in KINDS:
        network = summary["configurations"][main][kind]["exact_truth"]
        print(
            f"  {kind} test samples, forecast = truth: {network['mean']:.3f}"
            f" ({network['min']:.3f} to {network['max']:.3f} over seeds);"
            f" minimiser of J {minimiser[kind]['exact_truth']['mean']:.3f}"
        )
    cost = summary["cost"]["sampler_over_forecast_median"]
    print(f"Sampler / forecast, median time ratio: {cost:.0f}")
    print(f"Wall seconds: {summary['wall_seconds']:.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    settings = ExperimentSettings()
    stamp = experiment_fingerprint(DEFAULT_CONFIG, settings)
    if is_current(ROOT, stamp) and not args.rerun:
        print("results/lab4/experiment.npz is up to date; use --rerun")
        return
    start = time.perf_counter()

    def say(message):
        print(f"[{time.perf_counter() - start:5.0f} s] {message}", flush=True)

    arrays = load(ROOT, DEFAULT_CONFIG)
    grid, main, later, tables, checked, costs = run(
        settings, arrays, args.workers, say
    )
    summary, weights = summarize(
        settings, arrays, grid, main, later, tables, checked, costs
    )
    saved = saved_arrays(arrays, grid, main, later, weights, tables[0], costs)
    summary["wall_seconds"] = time.perf_counter() - start
    save_experiment(ROOT, saved, summary, main.model, stamp)
    say(
        "saved results/lab4/experiment.npz, experiment_summary.json and "
        "main_model.pt"
    )
    print_summary(summary)


if __name__ == "__main__":
    main()

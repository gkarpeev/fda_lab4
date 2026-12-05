"""The numbers of the laboratory 4 notebook, computed from saved results.

Tables (show.py), figures (plots.py) and the prose take their numbers from
the functions here, so the three cannot disagree. ``facts`` flattens them
into name -> value (int, float or str). The prose quotes a fact as
[[name]] or [[name:.3f]] with any format spec, and ``render`` substitutes
it, failing on an unknown name.
"""

import re

import numpy as np
from scipy.stats import mannwhitneyu

from graphflow import EdgeDenoiser, most_frequent_graph

from .approximation import approximate
from .collection import LAB_MODELS, PARTS, make_samples, models
from .cost import FORECAST_PARTS
from .equations import EQUATIONS
from .evaluate import copy_agreement, matches, positions, structure_quality
from .features import condition_vectors
from .forecast import Configuration
from .library import CHILDREN, EDGES, describe
from .notation import FIELD_LABELS, SOURCE_TITLES, graph_label, math
from .notebook import exact_check, examples, load_saved, stored_chain
from .report import KINDS, part_rows

STUDIES = ("lab", "structure")
# Steps of the exact check quoted in the table and the facts; 32 is the
# number of steps of the network.
SHOWN_STEPS = (1, 4, 16, 32, 64, 256, 1024)
# Names of terms and fields inside fact names: ȧ ← ∂b is "a_db".
TERM_KEYS = {
    "u": "a",
    "v": "b",
    "u_x": "da",
    "u_xx": "lapa",
    "u*u_x": "ada",
    "v_x": "db",
    "f": "f",
    "f_t": "df",
}
FACT = re.compile(r"\[\[([A-Za-z_][A-Za-z0-9_]*)(?::([^\]]*))?\]\]")
# A row of the leave-one-graph-out table where the network, on average over
# seeds, finds the held-out graph in at least this share of the samples.
FOUND_SHARE = 0.5


def model_key(name):
    return str(name).replace("-", "_")


def edge_key(edge):
    return f"{FIELD_LABELS[edge.child]}_{TERM_KEYS[edge.term]}"


def configuration_key(source, beta):
    return f"{source}_beta{beta:g}".replace(".", "")


def model_names(config, kind):
    """Models of one kind in the order of the collection."""
    return [name for k, _, name, *_ in models(config) if k == kind]


def configurations(saved):
    """(name, source, beta) of every grid configuration, in the order of
    the saved arrays."""
    settings = saved.settings
    grid = [
        (Configuration(source, beta, 0).name, source, beta)
        for source in settings.sources
        for beta in settings.betas
    ]
    stored = list(saved.experiment["configurations"])
    if [name for name, *_ in grid] != stored:
        raise ValueError(f"Saved configurations {stored} are not the grid")
    return grid


def main_configuration(saved):
    """Name, source and beta of the main configuration."""
    name = saved.summary["selection"]["main_configuration"]
    (found,) = [item for item in configurations(saved) if item[0] == name]
    return found


def main_graphs(saved):
    """Forecasts of the main network (main configuration, main seed) for
    the rows that the experiment forecast. They must be the final graphs
    of the stored main chains, or the grid is read at the wrong place."""
    experiment = saved.experiment
    name, _, _ = main_configuration(saved)
    index = [n for n, *_ in configurations(saved)].index(name)
    seed = saved.settings.seeds.index(saved.summary["selection"]["main_seed"])
    graphs = experiment["grid_graph"][index, seed]
    if not np.array_equal(graphs, experiment["main_chain"][:, -1]):
        raise ValueError("The grid forecasts of the main network differ")
    return index, seed, graphs


def collection_counts(saved):
    """Sizes of the collection: samples and models by kind, parts by kind,
    copies and sampler draws per sample, distinct true graphs."""
    arrays, config = saved.arrays, saved.config
    kinds = (*KINDS, "outside")
    counts = {
        "samples": len(arrays["kind"]),
        "copies": len(config.copy_levels),
        "copy_levels": ", ".join(f"{alpha:g}" for alpha in config.copy_levels),
        "draws": arrays["draws"].shape[1],
        "edges": len(EDGES),
        "structures": len(
            np.unique(arrays["truth"][arrays["has_truth"]], axis=0)
        ),
    }
    for kind in kinds:
        counts[f"samples_{kind}"] = int(np.sum(arrays["kind"] == kind))
        counts[f"models_{kind}"] = len(model_names(config, kind))
    for index, part in enumerate(PARTS):
        chosen = arrays["part"] == index
        counts[f"part_{part}"] = int(chosen.sum())
        for kind in kinds:
            both = chosen & (arrays["kind"] == kind)
            counts[f"part_{part}_{kind}"] = int(both.sum())
    return counts


def model_descriptions(saved):
    """Every model of the collection: kind, how its samples were obtained,
    the number of space coordinates, base samples, samples and the true
    graph (None outside the library). A lab sample is built once to read
    its grid."""
    arrays, config = saved.arrays, saved.config
    labs = {m.name: m for make in LAB_MODELS.values() for m in make(config)}
    rows = []
    for kind, index, name, *_ in models(config):
        chosen = arrays["model"] == name
        if kind == "synthetic":
            origin = "synthetic"
            space = int("x" in EQUATIONS[index - 1].columns)
        else:
            origin = labs[name].kind
            sample = make_samples((kind, index, 0), config)[2][0]
            space = len(sample.axes) - 1
        first = np.flatnonzero(chosen)[0]
        rows.append(
            {
                "model": name,
                "kind": kind,
                "origin": origin,
                "space": space,
                "base_samples": int(np.sum(chosen & (arrays["level"] == 0))),
                "samples": int(chosen.sum()),
                "truth": arrays["truth"][first]
                if arrays["has_truth"][first]
                else None,
            }
        )
    return rows


def kinds_and_models(saved):
    """Rows of every kind with a true graph and of every model of these
    kinds, as masks over the collection, by name."""
    arrays = saved.arrays
    named = {kind: arrays["kind"] == kind for kind in KINDS}
    for kind in KINDS:
        for name in model_names(saved.config, kind):
            named[name] = arrays["model"] == name
    return named


def objective_shares(saved):
    """For every kind and every model: samples with a true graph and the
    share whose minimiser of J (with and without the stability term) is
    the true graph."""
    arrays = saved.arrays
    table = {}
    for name, chosen in kinds_and_models(saved).items():
        truth = arrays["truth"][chosen]
        table[name] = {
            "samples": int(chosen.sum()),
            "with_stability": float(
                matches(arrays["minimiser"][chosen], truth).mean()
            ),
            "without_stability": float(
                matches(
                    arrays["minimiser_without_stability"][chosen], truth
                ).mean()
            ),
        }
    return table


def objective_by_level(saved):
    """Alpha of every level of the intervention, base samples (level 0)
    first, and for every kind and every model the share of its samples
    at each level whose minimiser of J is the true graph."""
    arrays = saved.arrays
    found = matches(arrays["minimiser"], arrays["truth"])
    levels = [arrays["level"] == i for i in np.unique(arrays["level"])]
    alphas = []
    for level in levels:
        (alpha,) = np.unique(arrays["alpha"][level])
        alphas.append(float(alpha))
    shares = {
        name: [float(found[chosen & level].mean()) for level in levels]
        for name, chosen in kinds_and_models(saved).items()
    }
    return alphas, shares


def other_minimisers(saved):
    """For every model whose minimiser of J is not always its true graph:
    the most frequent minimiser (a mask) among the samples where it
    differs from the true graph, and the share of all samples of the
    model whose minimiser it is."""
    arrays = saved.arrays
    minimiser = arrays["minimiser"]
    differs = ~matches(minimiser, arrays["truth"])
    table = {}
    for name, chosen in kinds_and_models(saved).items():
        other = chosen & differs
        if name in KINDS or not other.any():
            continue
        graph, _ = most_frequent_graph(minimiser[other])
        share = matches(minimiser[chosen], graph[None]).mean()
        table[name] = graph, float(share)
    return table


def network_size(saved):
    """Condition vector, network and training settings, and the wall
    times of the jobs. A job's seconds (experiment.run_job) cover its
    training and its forecasts, not the training alone."""
    settings, summary = saved.settings, saved.summary
    training = settings.training
    _, source, _ = main_configuration(saved)
    size = condition_vectors(saved.arrays).shape[1]
    model = EdgeDenoiser(
        len(EDGES), size, source, training.hidden, training.layers
    )
    main = summary["selection"]["main_configuration"]
    seed = summary["selection"]["main_seed"]
    (record,) = [
        r
        for r in summary["training"]
        if r["study"] == "grid"
        and r["configuration"] == main
        and r["seed"] == seed
    ]
    studies = [r["study"] for r in summary["training"]]
    return {
        "condition_size": size,
        "parameters": sum(p.numel() for p in model.parameters()),
        "hidden": training.hidden,
        "layers": training.layers,
        "learning_rate": training.learning_rate,
        "batch_size": training.batch_size,
        "epochs_limit": training.epochs,
        "patience": training.patience,
        "steps": settings.forecast.steps,
        "forecast_draws": settings.forecast.draws,
        "main_epochs": record["epochs"],
        "main_best_epoch": record["best_epoch"],
        "main_seconds": float(record["seconds"]),
        "networks": len(studies),
        "networks_grid": studies.count("grid"),
        "training_seconds": float(
            sum(r["seconds"] for r in summary["training"])
        ),
    }


def structure_and_copies(rows, graphs, arrays):
    """Agreement with the true graph and the minimiser of J, and whether
    a base sample and its copies get one graph."""
    base_ids = np.char.add(
        arrays["model"][rows], arrays["base"][rows].astype(str)
    )
    same, _ = copy_agreement(graphs, base_ids, arrays["level"][rows])
    quality = structure_quality(rows, graphs, arrays)
    return {**quality, "same_graph_all_levels": float(same.mean())}


METRICS = (
    "exact_truth",
    "jaccard_truth",
    "exact_minimiser",
    "same_graph_all_levels",
)


def test_quality(saved):
    """Test metrics per kind: of the main configuration over seeds (from
    the summary) and with the main seed, of the main configuration with
    the removal gains over seeds; of the minimiser of J with and without
    the stability term and of the constant graph."""
    arrays, experiment, summary = saved.arrays, saved.experiment, saved.summary
    name, _, _ = main_configuration(saved)
    _, _, graphs = main_graphs(saved)
    constant, _ = most_frequent_graph(
        arrays["truth"][part_rows(arrays, "train")]
    )
    if describe(constant) != summary["constant_graph"]:
        raise ValueError("The constant graph differs from the summary")
    test = part_rows(arrays, "test")
    table = {}
    for kind in KINDS:
        rows = test[arrays["kind"][test] == kind]
        at = positions(experiment["rows"], rows)
        over_seeds = summary["configurations"][name][kind]
        table[kind] = {
            "samples": len(rows),
            "network": {key: over_seeds[key] for key in METRICS},
            "network_seed": structure_and_copies(rows, graphs[at], arrays),
            "gains": {key: summary["gains"][kind][key] for key in METRICS},
            "minimiser": structure_and_copies(
                rows, arrays["minimiser"][rows], arrays
            ),
            "without_stability": structure_and_copies(
                rows, arrays["minimiser_without_stability"][rows], arrays
            ),
            "constant": structure_and_copies(
                rows, np.tile(constant, (len(rows), 1)), arrays
            ),
        }
    return constant, table


def configuration_quality(saved):
    """Validation and test metrics of every grid configuration, means and
    ranges over seeds."""
    summary = saved.summary
    table = {}
    for name, source, beta in configurations(saved):
        tested = summary["configurations"][name]
        table[name] = {
            "source": source,
            "beta": beta,
            "validation": summary["selection"]["validation_exact_truth"][name],
            **{
                kind: {key: tested[kind][key] for key in METRICS}
                for kind in KINDS
            },
        }
    return table


def main_posterior(saved):
    """Total variations of the networks with beta = 0 and the main source
    on the test samples of each kind: final graphs against the sampler
    draws and pi(G), the draws against pi(G), and the noise level."""
    _, source, _ = main_configuration(saved)
    (name,) = [
        n for n, s, beta in configurations(saved) if s == source and beta == 0
    ]
    return {kind: saved.summary["posterior"][name][kind] for kind in KINDS}


def per_model(saved):
    """Test samples of every model: exact matches with the truth of the
    main network (over seeds) and of the minimiser of J."""
    name, _, _ = main_configuration(saved)
    network = saved.summary["configurations"][name]
    minimiser = saved.summary["baselines"]["minimiser of J"]
    rows = []
    for kind in KINDS:
        for model in model_names(saved.config, kind):
            rows.append(
                {
                    "model": model,
                    "kind": kind,
                    "samples": network[model]["samples"],
                    "network": network[model]["exact_truth"],
                    "minimiser": minimiser[model]["exact_truth"]["mean"],
                }
            )
    return rows


def most_frequent_forecast(saved, model):
    """The graph the main network forecasts most often on the test samples
    of ``model`` (a mask), and its share among them."""
    arrays = saved.arrays
    _, _, graphs = main_graphs(saved)
    test = part_rows(arrays, "test")
    rows = test[arrays["model"][test] == model]
    graph, share = most_frequent_graph(
        graphs[positions(saved.experiment["rows"], rows)]
    )
    return graph, share


def held_out_labs(saved):
    """Networks that never saw one lab model, on all its samples: exact
    matches with the truth, and of the minimiser of J on those samples."""
    arrays, held = saved.arrays, saved.summary["held_out"]["lab"]
    rows = []
    for name in model_names(saved.config, "lab"):
        metrics = held[name]["by_kind"]["lab"]
        chosen = arrays["model"] == name
        if metrics["samples"] != chosen.sum():
            raise ValueError(f"{name}: the held-out samples differ")
        rows.append(
            {
                "model": name,
                "samples": metrics["samples"],
                "network": metrics["exact_truth"],
                "minimiser": float(
                    matches(
                        arrays["minimiser"][chosen], arrays["truth"][chosen]
                    ).mean()
                ),
                "novel": metrics["novel"]["mean"],
            }
        )
    return rows


def held_out_structures(saved):
    """Networks that never saw one true graph, by kind of sample: exact
    matches with the truth, and of the minimiser of J."""
    arrays = saved.arrays
    rows = []
    for graph_name, entry in saved.summary["held_out"]["structure"].items():
        names = entry["models"]
        graph = arrays["truth"][arrays["model"] == names[0]][0]
        if describe(graph) != graph_name:
            raise ValueError(f"{graph_name}: the held-out graph differs")
        for kind, metrics in entry["by_kind"].items():
            chosen = (
                arrays["has_truth"]
                & matches(arrays["truth"], graph[None])
                & (arrays["kind"] == kind)
            )
            rows.append(
                {
                    "key": model_key(names[0]),
                    "graph": graph,
                    "models": [
                        n for n in names if n in arrays["model"][chosen]
                    ],
                    "kind": kind,
                    "samples": metrics["samples"],
                    "network": metrics["exact_truth"],
                    "minimiser": float(
                        matches(
                            arrays["minimiser"][chosen],
                            arrays["truth"][chosen],
                        ).mean()
                    ),
                    "novel": metrics["novel"]["mean"],
                }
            )
    return rows


def finds_held_out_graph(row):
    """Whether the network finds the held-out graph of a row of
    ``held_out_structures`` in ``FOUND_SHARE`` of its samples or more."""
    return row["network"]["mean"] >= FOUND_SHARE


def held_out_rest(rows):
    """Over the rows of ``held_out_structures`` where the network does not
    find the held-out graph: the largest share of the network (mean over
    seeds) and the smallest share of the minimiser of J."""
    rest = [row for row in rows if not finds_held_out_graph(row)]
    return {
        "network_max": max(row["network"]["mean"] for row in rest),
        "minimiser_min": min(row["minimiser"] for row in rest),
    }


def novelty_separation(saved):
    """Held-out samples of each study: share of wrong forecasts, how often
    the novelty check fires on wrong and on right ones, and the area under
    the ROC curve of the distance as a score of a wrong forecast (0.5: no
    separation, 1: perfect)."""
    arrays, experiment = saved.arrays, saved.experiment
    jobs = experiment["held_out_job"]
    study = experiment["held_out_study"][jobs]
    distance = experiment["held_out_distance"]
    novel = distance > experiment["held_out_threshold"][jobs]
    wrong = ~matches(
        experiment["held_out_graph"],
        arrays["truth"][experiment["held_out_rows"]],
    )
    table = {}
    for name in STUDIES:
        chosen = study == name
        bad, good = chosen & wrong, chosen & ~wrong
        score = mannwhitneyu(distance[bad], distance[good]).statistic
        table[name] = {
            "forecasts": int(chosen.sum()),
            "wrong": float(wrong[chosen].mean()),
            "novel_if_wrong": float(novel[bad].mean()),
            "novel_if_right": float(novel[good].mean()),
            "auc": float(score / (bad.sum() * good.sum())),
        }
    return table


def outside_levels(saved):
    """The sample outside the library at each level of the intervention:
    the main network's raw forecast, both checks of the fallback rule and
    the returned graph."""
    arrays, experiment = saved.arrays, saved.experiment
    index, seed, graphs = main_graphs(saved)
    rows = part_rows(arrays, "outside")
    rows = rows[np.argsort(arrays["level"][rows])]
    at = positions(experiment["rows"], rows)
    levels = []
    for row, position in zip(rows, at):
        levels.append(
            {
                "level": int(arrays["level"][row]),
                "alpha": float(arrays["alpha"][row]),
                "minimiser": arrays["minimiser"][row],
                "forecast": graphs[position],
                "share": float(
                    experiment["grid_frequency"][index, seed, position]
                ),
                "distance": float(
                    experiment["grid_distance"][index, seed, position]
                ),
                "threshold": float(experiment["grid_threshold"][index, seed]),
                "novel": bool(experiment["main_novel"][position]),
                "j_forecast": float(experiment["main_objective"][position]),
                "j_empty": float(experiment["main_empty_objective"][position]),
                "returned": experiment["main_returned"][position],
            }
        )
    return levels


def forecast_seconds_median(saved):
    """Median time of a whole forecast: condition vector, network and J."""
    experiment = saved.experiment
    total = sum(experiment[f"cost_{part}"] for part in FORECAST_PARTS)
    return float(np.median(total))


def exact_orders(check, first=64):
    """Order p of the error C / N^p of the exact check, fitted on
    N >= first."""
    tail = check["steps"] >= first
    return {
        source: float(
            -np.polyfit(
                np.log(check["steps"][tail]), np.log(check[source][tail]), 1
            )[0]
        )
        for source in SOURCE_TITLES
    }


def chain_changes(chain):
    """Steps n at which the graph of a chain differs from step n - 1."""
    return np.flatnonzero(np.any(chain[1:] != chain[:-1], axis=1)) + 1


def example(saved, row):
    """An example sample: its forecast chain, the approximation by the
    forecast graph and the true (or expected) weights."""
    arrays, experiment = saved.arrays, saved.experiment
    chain, weights = stored_chain(saved, row)
    graph = chain[-1]
    truth = arrays["truth"][row]
    index, seed, _ = main_graphs(saved)
    at = positions(experiment["rows"], [row])[0]
    return {
        "row": row,
        "model": str(arrays["model"][row]),
        "base": int(arrays["base"][row]),
        "chain": chain,
        "chain_weights": weights,
        "changes": chain_changes(chain),
        # The stored chain is one of the chains that end on the forecast;
        # this is the share of the draws that do.
        "share": float(experiment["grid_frequency"][index, seed, at]),
        "truth": truth if arrays["has_truth"][row] else None,
        # Weight of every edge in G°, zero outside it. The sample outside
        # the library has no G° (truth is all false) and stores weights of
        # its own law, which no edge of the library carries.
        "true_weights": np.where(truth, arrays["weights"][row], 0.0),
        "approximation": approximate(arrays, row, graph, saved.config),
    }


def example_items(saved):
    """The example samples (notebook.examples), in their order."""
    return [example(saved, row) for row in examples(saved.arrays).values()]


def _spread(values):
    """A mean over seeds is quoted by the bare name, its range under _min
    and _max; a value that does not depend on the seed has no range."""
    if values["min"] == values["max"]:
        return {"": values["mean"]}
    return {"": values["mean"], "min": values["min"], "max": values["max"]}


def _flat(prefix, values):
    """{prefix_key: value} for nested dicts of numbers and text."""
    flat = {}
    for key, value in values.items():
        name = f"{prefix}_{key}" if prefix and key else prefix or key
        if isinstance(value, dict) and set(value) == {"mean", "min", "max"}:
            flat.update(_flat(name, _spread(value)))
        elif isinstance(value, dict):
            flat.update(_flat(name, value))
        # A bool is an int in Python; a yes-or-no fact must not print as 1.
        elif isinstance(value, (int, np.integer)) and not isinstance(
            value, bool
        ):
            flat[name] = int(value)
        elif isinstance(value, (float, np.floating)):
            flat[name] = float(value)
        elif isinstance(value, str):
            flat[name] = value
        else:
            raise TypeError(f"The fact {name} is a {type(value).__name__}")
    return flat


def _means(values):
    """The means of a dict of mean/min/max triples."""
    return {key: spread["mean"] for key, spread in values.items()}


def example_facts(item):
    """Facts of one example sample."""
    fit, truth = item["approximation"], item["truth"]
    graph = item["chain"][-1]
    values = {"changes": len(item["changes"]), "share": item["share"]}
    shown = graph if truth is None else graph | truth
    for index in np.flatnonzero(shown):
        key = edge_key(EDGES[index])
        values[f"w_true_{key}"] = float(item["true_weights"][index])
        values[f"w_fit_{key}"] = float(fit.weights[index])
    difference = fit.weights[graph] - item["true_weights"][graph]
    values["w_max_difference"] = float(np.abs(difference).max(initial=0.0))
    for index, child in enumerate(CHILDREN):
        if not np.isnan(fit.r2[index]):
            values[f"r2_{FIELD_LABELS[child]}"] = float(fit.r2[index])
    if fit.solution is not None:
        for field, error in fit.solution.error.items():
            values[f"error_{FIELD_LABELS[field]}"] = error
        for field, ratio in fit.solution.noise_ratio.items():
            values[f"noise_ratio_{FIELD_LABELS[field]}"] = ratio
    return values


def _add(found, values):
    """Add facts; a name may be defined only once."""
    twice = set(found) & set(values)
    if twice:
        raise ValueError(f"Facts defined twice: {sorted(twice)}")
    found.update(values)


def collection_facts(saved):
    """Sections 1 and 2: sizes and settings of the collection; the
    minimiser of J against the true graph of every kind and model."""
    config, settings = saved.config, saved.settings
    found = collection_counts(saved)
    _add(
        found,
        {
            "noise_fraction": config.noise_fraction,
            "alpha": config.intervention_alpha,
            "stability_weight": config.stability_weight,
            "main_beta": settings.main_beta,
            "novelty_quantile": settings.novelty_quantile,
        },
    )
    for name, shares in objective_shares(saved).items():
        _add(found, _flat(f"objective_{model_key(name)}", shares))
    _, by_level = objective_by_level(saved)
    for name, shares in by_level.items():
        key = f"objective_level_{model_key(name)}"
        _add(found, {f"{key}_{i}": share for i, share in enumerate(shares)})
    for name, (graph, share) in other_minimisers(saved).items():
        key = f"objective_other_{model_key(name)}"
        _add(found, {key: math(graph_label(graph)), f"{key}_share": share})
    return found


def method_facts(saved):
    """Sections 3 and 4: the exact check, the network, the main choice."""
    check = exact_check()
    found = {}
    for source in (*SOURCE_TITLES, "control"):
        for steps, value in zip(check["steps"], check[source]):
            if steps in SHOWN_STEPS:
                _add(found, {f"exact_{source}_{steps}": float(value)})
    for source, order in exact_orders(check).items():
        _add(found, {f"exact_{source}_order": order})
    _add(found, _flat("network", network_size(saved)))
    _, source, _ = main_configuration(saved)
    _add(found, {"main_source": SOURCE_TITLES[source]})
    return found


def test_facts(saved):
    """Section 5: every configuration, the main one against the
    baselines, every model, the posterior at beta = 0, the removal gains."""
    found = {}
    for values in configuration_quality(saved).values():
        key = configuration_key(values["source"], values["beta"])
        for kind in KINDS:
            _add(found, _flat(f"config_{key}_{kind}", _means(values[kind])))
    _, tested = test_quality(saved)
    for kind, table in tested.items():
        methods = {
            key: value for key, value in table.items() if key != "gains"
        }
        _add(found, _flat(f"test_{kind}", methods))
        _add(found, _flat(f"gains_{kind}", table["gains"]))
    for row in per_model(saved):
        values = {k: row[k] for k in ("samples", "network", "minimiser")}
        _add(found, _flat(f"model_{model_key(row['model'])}", values))
    # The lab model on which the network loses to the minimiser of J.
    graph, share = most_frequent_forecast(saved, "lab11-euler")
    euler = {"forecast": math(graph_label(graph)), "forecast_share": share}
    _add(found, _flat("euler", euler))
    return found


def held_out_facts(saved):
    """Section 7: networks without one lab model or one true graph."""
    found = {}
    shown = ("samples", "network", "minimiser", "novel")
    for row in held_out_labs(saved):
        values = {k: row[k] for k in shown}
        _add(found, _flat(f"held_lab_{model_key(row['model'])}", values))
    rows = held_out_structures(saved)
    _add(found, _flat("held_structure_rest", held_out_rest(rows)))
    for row in rows:
        values = {k: row[k] for k in shown}
        prefix = f"held_structure_{row['key']}_{row['kind']}"
        _add(found, _flat(prefix, values))
    return found


def fallback_facts(saved):
    """Section 7: the fallback rule and the sample outside the library."""
    fallback = saved.summary["fallback"]
    found = {}
    for kind in KINDS:
        _add(found, _flat(f"fallback_test_{kind}", fallback["test"][kind]))
    for study, values in novelty_separation(saved).items():
        _add(found, _flat(f"separation_{study}", values))
    for level in outside_levels(saved):
        values = {key: level[key] for key in ("distance", "threshold")}
        _add(found, _flat(f"outside_{level['level']}", values))
    return found


def cost_facts(saved):
    """Sections 6 and 8: inheritance of weights and the cost."""
    found = {
        "inherit_strength": saved.summary["inheritance"]["strength"],
        "inherit_limit": saved.settings.weight_change,
    }
    _add(found, _flat("cost", saved.summary["cost"]))
    return found


def facts(root):
    """Every number the notebook quotes, by name; a name is defined once."""
    saved = load_saved(root)
    parts = [
        collection_facts(saved),
        method_facts(saved),
        test_facts(saved),
        held_out_facts(saved),
        fallback_facts(saved),
        cost_facts(saved),
    ]
    for item in example_items(saved):
        # The model name without its laboratory number: rlc, turbine.
        prefix = item["model"].split("-", 1)[1].replace("-", "_")
        parts.append(_flat(prefix, example_facts(item)))
    found = {}
    for part in parts:
        _add(found, part)
    return found


def render(text, values):
    """``text`` with every [[name]] or [[name:spec]] replaced by the fact
    formatted with the spec; an unknown name is an error."""

    def substitute(match):
        name, spec = match.group(1), match.group(2) or ""
        if name not in values:
            raise ValueError(f"Unknown fact [[{name}]] in the text")
        try:
            return format(values[name], spec)
        except ValueError as error:
            raise ValueError(f"[[{name}:{spec}]]: {error}") from error

    rendered = FACT.sub(substitute, text)
    if "[[" in rendered:
        start = rendered.index("[[")
        raise ValueError(f"Malformed fact: {rendered[start : start + 40]!r}")
    return rendered

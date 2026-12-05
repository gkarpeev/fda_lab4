"""Fail if the notebook disagrees with the results it describes.

The prose of ``scripts/build_lab4.py`` quotes numbers as [[name]], filled
in from ``eqgraph.facts``. The stored notebook must hold exactly the
builder's cells rendered with the current facts, and must have been
executed with the current results and report code. Every qualitative
statement of the prose is repeated here as a check on the facts or the
saved results, so that a rerun cannot leave stale text next to new
figures.

    .venv/bin/python scripts/check_lab4_claims.py
"""

from itertools import combinations
from pathlib import Path

import nbformat
import numpy as np
from build_lab4 import sources

from eqgraph.evaluate import matches
from eqgraph.facts import (
    configuration_key,
    configuration_quality,
    example_items,
    facts,
    finds_held_out_graph,
    held_out_labs,
    held_out_rest,
    held_out_structures,
    main_configuration,
    main_posterior,
    model_descriptions,
    model_key,
    model_names,
    most_frequent_forecast,
    novelty_separation,
    objective_by_level,
    other_minimisers,
    outside_levels,
    per_model,
)
from eqgraph.library import EDGE_NAMES, mask_of
from eqgraph.notebook import (
    NOTEBOOK_PATH,
    exact_check,
    live_forecast,
    load_saved,
    notebook_stamp,
)
from eqgraph.report import KINDS, part_rows

ROOT = Path(__file__).resolve().parents[1]


def _require(condition, statement):
    if not condition:
        raise AssertionError(f"Stale text: {statement}")


def check_cells(root, values):
    """The stored notebook is the builder's, executed with these results."""
    notebook = nbformat.read(root / NOTEBOOK_PATH, as_version=4)
    stored = [(cell.cell_type, cell.source) for cell in notebook.cells]
    expected = sources(values)
    _require(
        len(stored) == len(expected),
        "the notebook has the cells of the builder",
    )
    for index, (old, new) in enumerate(zip(stored, expected)):
        _require(
            old == new,
            f"cell {index} is the builder's cell with the current facts",
        )
    _require(
        notebook.metadata.get("eqgraph") == notebook_stamp(),
        "the notebook was executed with the current results and report code",
    )
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    _require(
        all(cell.execution_count for cell in code), "every code cell has run"
    )
    errors = [
        output
        for cell in code
        for output in cell.outputs
        if output.output_type == "error"
    ]
    _require(not errors, "no code cell ended with an error")


def collection_claims(saved):
    """Section 1: how the samples of the lab models were obtained."""
    origins = {}
    for row in model_descriptions(saved):
        if row["kind"] == "lab":
            origins.setdefault(row["origin"], set()).add(row["model"])
    _require(
        origins.pop("measured") == {"lab02-turbine"}
        and origins.pop("published") == {"lab10-maze", "lab11-euler"}
        and set(origins) == {"generated"},
        "of the lab models the turbine is a measurement, the maze and Euler "
        "are published simulations, the others come from the projects' "
        "equations",
    )


def objective_claims(values, saved):
    """Section 2."""
    names = [
        name for kind in KINDS for name in model_names(saved.config, kind)
    ]
    share = {
        name: values[f"objective_{model_key(name)}_with_stability"]
        for name in names
    }
    rarest = {"lab02-turbine", "lab10-maze", "lab09-heat"}
    _require(
        max(share[name] for name in rarest)
        < min(share[name] for name in names if name not in rarest),
        "among all models, turbine, maze and heat have the three lowest "
        "shares of G* = G° (with stability)",
    )
    _, by_level = objective_by_level(saved)
    for name in ("lab10-maze", "lab09-heat"):
        levels = by_level[name]
        _require(
            np.all(np.diff(levels) <= 0) and levels[-1] < levels[0],
            f"on {name} the share of G* = G° does not grow from one level of "
            "the intervention to the next and is lower at the last level "
            "than at level 0",
        )
    turbine = by_level["lab02-turbine"]
    # A level has twenty turbine samples: one base sample of twenty is 0.05
    # of the share, two are 0.10. The bound halfway between accepts a
    # difference of one sample whatever the rounding.
    _require(
        max(turbine) - min(turbine) < 0.075,
        "on lab02-turbine the share of G* = G° does not depend on the level "
        "of the intervention: the shares differ by at most one sample of "
        "twenty",
    )
    others = other_minimisers(saved)
    graph, _ = others["lab02-turbine"]
    _require(
        np.array_equal(graph, mask_of(["u_t <- u*u_x"])),
        "the most frequent G* ≠ G° on lab02-turbine is the single edge "
        "ȧ ← a∂a: advection without the viscous edge ȧ ← Δa",
    )
    arrays = saved.arrays

    def changes(name):
        """Edges that the most frequent G* ≠ G° of a model adds to its G°,
        and edges that it removes."""
        graph, _ = others[name]
        truth = arrays["truth"][arrays["model"] == name][0]
        return graph & ~truth, truth & ~graph

    added, removed = changes("lab10-maze")
    _require(
        np.array_equal(added, mask_of(["v_t <- u"])) and not removed.any(),
        "the most frequent G* ≠ G° on lab10-maze is its G° with the extra "
        "edge ḃ ← a",
    )
    added, removed = changes("lab09-heat")
    _require(
        not added.any() and np.array_equal(removed, mask_of(["u_t <- u"])),
        "the most frequent G* ≠ G° on lab09-heat is its G° without the edge "
        "ȧ ← a",
    )


def correctness_claims(values):
    """Section 4."""
    order = {
        s: values[f"exact_{s}_order"] for s in ("full", "empty", "random")
    }
    _require(
        abs(order["full"] - 1) < 0.1
        and abs(order["empty"] - 1) < 0.1
        and abs(order["random"] - 2) < 0.1,
        "the estimated orders are within 0.1 of 1 for the full and the empty "
        "source and within 0.1 of 2 for the random source",
    )

    def order_256_1024(source):
        ratio = values[f"exact_{source}_256"] / values[f"exact_{source}_1024"]
        return np.log(ratio) / np.log(1024 / 256)

    _require(
        abs(order_256_1024("empty") - 1) < 0.1
        and abs(order_256_1024("random") - 2) < 0.1,
        "the quoted distances at N = 256 and 1024 fall as 1/N for the empty "
        "source and as 1/N² for the random source, within 0.1 in the order",
    )
    check = exact_check()
    control = check["control"]
    _require(
        check["steps"][0] == 1
        and np.all(np.abs(control - control[0]) <= 1e-9),
        "the control's distance is the same for every N and equals its value "
        "at N = 1",
    )


def grid_claims(values, saved):
    """Section 5: the nine configurations and the choice of the main one."""
    settings = saved.settings
    _require(
        len(settings.sources) == 3
        and tuple(settings.betas) == (0.0, 0.5, 1.0)
        and len(settings.seeds) == 3,
        "the grid has three sources, beta in {0, 0.5, 1} and three seeds",
    )
    betas = sorted(settings.betas)

    def along_beta(source, kind, metric):
        return np.diff(
            [
                values[
                    f"config_{configuration_key(source, beta)}_{kind}_{metric}"
                ]
                for beta in betas
            ]
        )

    for source in settings.sources:
        for kind in KINDS:
            for metric in ("exact_truth", "same_graph_all_levels"):
                _require(
                    np.all(along_beta(source, kind, metric) > 0),
                    f"{source} source, {kind} samples: the share {metric} "
                    "grows from beta = 0 to 0.5 to 1",
                )
        _require(
            np.all(along_beta(source, "synthetic", "exact_minimiser") < 0),
            f"{source} source, synthetic samples: the share graph = G* falls "
            "from beta = 0 to 0.5 to 1",
        )
    at_main = [
        config
        for config in configuration_quality(saved).values()
        if config["beta"] == settings.main_beta
    ]
    ranges = [config["validation"] for config in at_main]
    _require(
        all(
            max(a["min"], b["min"]) <= min(a["max"], b["max"])
            for a, b in combinations(ranges, 2)
        ),
        "at the main beta the [min, max] validation ranges of the three "
        "sources overlap pairwise",
    )
    best = max(at_main, key=lambda config: config["validation"]["mean"])
    _, source, beta = main_configuration(saved)
    _require(
        beta == settings.main_beta and source == best["source"],
        "the main configuration has the main beta and the source with the "
        "highest mean validation share at that beta",
    )


def baseline_claims(values, saved):
    """Section 5: the main network against the minimiser of J, by kind and
    by model; the posterior at beta = 0; the removal gains."""
    for kind in KINDS:
        _require(
            values[f"test_{kind}_network_exact_truth"]
            > values[f"test_{kind}_minimiser_exact_truth"],
            f"on {kind} test samples the network's share graph = G° exceeds "
            "the minimiser's",
        )
    _require(
        values["test_lab_network_same_graph_all_levels"]
        > values["test_lab_minimiser_same_graph_all_levels"],
        "on lab test samples the network's share of one graph at all levels "
        "exceeds the minimiser's",
    )
    for name in ("lab02-turbine", "lab09-heat", "lab10-maze"):
        key = model_key(name)
        _require(
            values[f"model_{key}_network"] > values[f"model_{key}_minimiser"],
            f"on {name} the network's mean share exceeds the minimiser's",
        )
    losing = {
        row["model"]
        for row in per_model(saved)
        if row["network"]["mean"] < row["minimiser"]
    }
    _require(
        losing == {"eq02", "lab11-euler"},
        "the network's mean share is below the minimiser's exactly on the "
        "synthetic aerodynamics equation (eq02) and on lab11-euler",
    )
    arrays = saved.arrays
    euler = arrays["truth"][arrays["model"] == "lab11-euler"][0]
    graph, _ = most_frequent_forecast(saved, "lab11-euler")
    viscosity = EDGE_NAMES.index("u_t <- u_xx")
    _require(
        np.flatnonzero(graph ^ euler).tolist() == [viscosity]
        and graph[viscosity],
        "the most frequent forecast on Euler is its true graph with the extra "
        "edge ȧ ← Δa",
    )
    for kind, table in main_posterior(saved).items():
        _require(
            table["network_draws"]["mean"] > 3 * table["floor"]["mean"],
            f"at beta = 0 with the main source the distance network–sampler "
            f"on {kind} samples exceeds three times the noise level",
        )
    name, _, _ = main_configuration(saved)
    tested = saved.summary["configurations"][name]
    gains = saved.summary["gains"]
    _require(
        gains["synthetic"]["exact_truth"]["mean"]
        > tested["synthetic"]["exact_truth"]["max"],
        "with the removal gains the synthetic share graph = G° exceeds the "
        "maximum over seeds of the main configuration",
    )
    main_lab = tested["lab"]["exact_truth"]
    _require(
        main_lab["min"]
        <= gains["lab"]["exact_truth"]["mean"]
        <= main_lab["max"],
        "with the removal gains the lab share graph = G° lies within the "
        "main configuration's [min, max]",
    )


def sequence_claims(saved, items):
    """Section 5: the chain of the RLC example and inheritance."""
    rlc = items["lab06-rlc"]
    chain, changes = rlc["chain"], rlc["changes"]
    _require(
        np.array_equal(chain[-1], rlc["truth"]),
        "the forecast of the RLC example equals G°",
    )
    _require(not chain[0].any(), "the RLC chain starts from the empty graph")
    _require(
        all(
            (chain[n] & ~chain[n - 1]).sum() == 1
            and not (chain[n - 1] & ~chain[n]).any()
            for n in changes
        ),
        "every change of the RLC chain adds exactly one edge",
    )
    _require(
        len(changes) == chain[-1].sum(),
        "the RLC chain changes as many times as its forecast has edges",
    )
    inheritance = saved.summary["inheritance"]
    below = [
        point["strength"]
        for point in inheritance["curve"]
        if point["max"] < saved.settings.weight_change
    ]
    _require(
        inheritance["strength"] == max(below),
        "the chosen strength is the largest strength of the grid whose "
        "maximum change of the final weights is below the limit",
    )
    f_edge, a_edge = EDGE_NAMES.index("v_t <- f"), EDGE_NAMES.index("v_t <- u")
    appears = np.flatnonzero(~chain[:-1, f_edge] & chain[1:, f_edge]) + 1
    weight = rlc["chain_weights"][:, a_edge]
    _require(
        len(appears) == 1
        and abs(weight[appears[0]] - weight[appears[0] - 1]) > 0.5,
        "in the RLC chain the weight of ḃ ← a changes by more than 0.5 at "
        "the step where ḃ ← f appears",
    )


def approximation_claims(values, items):
    """Section 6."""
    _require(
        values["rlc_w_max_difference"] < 0.02,
        "RLC example: the fitted weights differ from the project's by less "
        "than 0.02",
    )
    turbine = items["lab02-turbine"]
    _require(
        np.array_equal(turbine["chain"][-1], turbine["truth"]),
        "the forecast of the turbine example equals G°",
    )
    _require(
        values["turbine_w_fit_a_lapa"] * values["turbine_w_true_a_lapa"] < 0,
        "turbine example: the fitted weight of ȧ ← Δa has the sign opposite "
        "to the expected one",
    )
    _require(values["turbine_r2_a"] < 0.6, "turbine example: R² is below 0.6")


def held_out_claims(saved):
    """Section 7: networks without one lab model or one true graph."""
    labs = {row["model"]: row["network"] for row in held_out_labs(saved)}
    _require(
        labs["lab06-rlc"]["min"] == 1
        and labs["lab04-maxwell"]["max"] == 0
        and labs["lab09-heat"]["max"] == 0,
        "leave-one-lab-out: the share is 1 for lab06-rlc and 0 for "
        "lab04-maxwell and lab09-heat, with every seed",
    )
    arrays = saved.arrays
    maxwell = arrays["truth"][arrays["model"] == "lab04-maxwell"][0]
    shared = (
        arrays["has_truth"]
        & (arrays["kind"] == "synthetic")
        & matches(arrays["truth"], maxwell[None])
    )
    _require(
        len(set(arrays["model"][shared])) == 2,
        "the true graph of lab04-maxwell is the true graph of two synthetic "
        "equations",
    )
    rows = held_out_structures(saved)
    found = [row for row in rows if finds_held_out_graph(row)]
    _require(
        sorted(model for row in found for model in row["models"])
        == ["lab01-navier-stokes", "lab02-turbine", "lab09-membrane"],
        "leave-one-graph-out: the network finds the held-out graph in at "
        "least half of the samples only in three rows, those of "
        "lab01-navier-stokes, lab09-membrane and lab02-turbine",
    )
    rest = held_out_rest(rows)
    _require(
        rest["network_max"] < 0.4
        and rest["network_max"] < rest["minimiser_min"],
        "leave-one-graph-out: in the other rows the network's mean share is "
        "below 0.4 and below the minimiser's share in every row",
    )
    train = part_rows(arrays, "train")

    def in_draws(graph):
        """Training samples without this true graph that have it among their
        sampler draws."""
        kept = train[~matches(arrays["truth"][train], graph[None])]
        return np.all(arrays["draws"][kept] == graph, axis=2).any(axis=1).sum()

    _require(
        any(in_draws(row["graph"]) for row in rows),
        "leave-one-graph-out: a held-out graph can be among the sampler draws "
        "of the remaining training samples",
    )


def fallback_claims(values, saved):
    """Section 7: the sample outside the library and the fallback rule."""
    levels = outside_levels(saved)
    _require(
        len(levels) == values["copies"] + 1
        and all(
            not level["forecast"].any()
            and level["novel"]
            and not level["returned"].any()
            for level in levels
        ),
        "outside sample: at all four levels the raw forecast is empty, the "
        "sample is far from the training samples and the returned graph is "
        "empty",
    )
    _require(
        len({level["threshold"] for level in levels}) == 1
        and all(level["distance"] > level["threshold"] for level in levels),
        "outside sample: the four distances exceed one common threshold",
    )
    _require(
        all(
            not np.array_equal(low["minimiser"], high["minimiser"])
            for low, high in zip(levels, levels[1:])
        ),
        "outside sample: the minimiser of J changes from level to level",
    )
    test = saved.summary["fallback"]["test"]
    _require(
        test["lab"]["fired"]["max"] == 0,
        "the fallback rule never fires on lab test samples",
    )
    _require(
        values["fallback_test_synthetic_fired"] < 0.02,
        "the fallback rule fires on fewer than 2 % of synthetic test samples",
    )
    lab = novelty_separation(saved)["lab"]
    _require(
        0 < lab["novel_if_wrong"] - lab["novel_if_right"] < 0.15
        and lab["auc"] < 0.6,
        "for networks without a lab model the share flagged as far among "
        "wrong forecasts exceeds that among right ones by less than 0.15, "
        "and the area under the ROC curve is below 0.6",
    )


def cost_claims(saved):
    """Section 8."""
    cost = saved.summary["cost"]
    _require(
        cost["sampler_over_forecast_median"] > 10
        and cost["with_preparation_median"] > 10,
        "both cost ratios exceed 10",
    )


def slide_claims(values, saved):
    """Statements of slides/lab4_presentation.tex that the notebook prose
    does not make."""
    _, source, _ = main_configuration(saved)
    _require(
        source == "empty",
        "the forecast starts from the empty graph: the source of the main "
        "configuration is empty",
    )
    mean = {
        row["model"]: row["network"]["mean"] for row in held_out_labs(saved)
    }
    _require(
        mean["lab06-rlc"] == max(mean.values())
        and mean["lab04-maxwell"] == mean["lab09-heat"] == min(mean.values()),
        "leave-one-lab-out: no lab model has a higher mean share than "
        "lab06-rlc or a lower one than lab04-maxwell and lab09-heat",
    )
    _require(
        values["test_synthetic_network_same_graph_all_levels"]
        > values["test_synthetic_minimiser_same_graph_all_levels"],
        "on synthetic test samples too the network's share of one graph at "
        "all levels exceeds the minimiser's",
    )
    lab = values["objective_lab_with_stability"]
    for name in ("lab02-turbine", "lab10-maze", "lab09-heat"):
        _require(
            values[f"objective_{model_key(name)}_with_stability"] < lab,
            f"on {name} the share of G* = G° is below the share over all lab "
            "samples",
        )
    alphas, _ = objective_by_level(saved)
    _require(
        alphas[0] == 0 and alphas[-1] == 4,
        "the levels of the intervention run from alpha = 0 (the base "
        "samples) to alpha = 4, the first and the last columns of the slide "
        "table",
    )


def check_statements(values, saved, items):
    """Qualitative statements of the prose, section by section, and those
    of the slides."""
    collection_claims(saved)
    objective_claims(values, saved)
    correctness_claims(values)
    grid_claims(values, saved)
    baseline_claims(values, saved)
    sequence_claims(saved, items)
    approximation_claims(values, items)
    held_out_claims(saved)
    fallback_claims(values, saved)
    cost_claims(saved)
    slide_claims(values, saved)


def check_claims(root=ROOT):
    """Verify the notebook; return the facts used for the checks."""
    root = Path(root)
    values = facts(root)
    check_cells(root, values)
    saved = load_saved(root)
    items = {item["model"]: item for item in example_items(saved)}
    # The saved main network must repeat the stored chain of every example.
    for item in items.values():
        live_forecast(root, saved, item["row"])
    check_statements(values, saved, items)
    return values


if __name__ == "__main__":
    check_claims()
    print("Statements of the notebook text agree with the results")

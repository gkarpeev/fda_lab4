"""Figures of the laboratory 4 notebook, in the look of laboratory 3.

Every figure is saved to results/lab4 and shown. A graph is drawn
bipartite by ``draw_graph``: the terms on the left, the derivatives ȧ and
ḃ on the right; a present edge is solid in the colour of its child, a
candidate that the sample has but the graph lacks is faint, a candidate
that the sample lacks is not drawn.
"""

from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.transforms import offset_copy

from emlab.lab3_plots import (
    FAINT,
    INK,
    MUTED,
    NODE_FILL,
    SERIES,
    WIDTH,
    configure_plots,
)

from .facts import chain_changes, model_names
from .library import CHILDREN, EDGES, TERMS
from .notation import (
    CHILD_LABELS,
    EDGE_LABELS,
    FIELD_LABELS,
    FORECAST,
    KIND_TITLES,
    MINIMISER,
    SOURCE_TITLES,
    TERM_LABELS,
    TRUE_GRAPH,
    math,
    model_title,
)
from .results import OUTPUT_PATH

# One colour per entity, the same in every figure; text stays in the ink
# colours. A child and its field share a colour: ȧ and a, ḃ and b.
COLORS = {
    "network": SERIES[0],
    "minimiser": SERIES[1],
    "truth": INK,
    "u": SERIES[2],
    "v": SERIES[3],
}
NAMES = {
    "network": f"сеть, прогноз ${FORECAST}$",
    "minimiser": f"минимум $J$, граф ${MINIMISER}$",
    "truth": f"параметр в ${TRUE_GRAPH}$",
}
LINE = 1.3
SMALL = 7.5
# Node positions of a bipartite graph: the eight terms top to bottom on
# the left, ȧ above ḃ on the right.
TERM_Y = {term: 1 - i / (len(TERMS) - 1) for i, term in enumerate(TERMS)}
CHILD_Y = {"u": 0.78, "v": 0.22}
NODE_RADIUS = 0.05
SEQUENCE_PANELS = 6


def configure():
    """The laboratory 3 style with thin lines and no bold titles."""
    configure_plots()
    plt.rcParams.update(
        {"axes.titleweight": "normal", "lines.linewidth": LINE}
    )


def _finish(figure, root, name):
    output = Path(root) / OUTPUT_PATH
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{name}.png", bbox_inches="tight")
    plt.show()
    plt.close(figure)


def _node(axis, x, y):
    axis.add_patch(
        Circle(
            (x, y),
            NODE_RADIUS,
            facecolor=NODE_FILL,
            edgecolor=MUTED,
            linewidth=0.8,
            zorder=3,
        )
    )


def draw_graph(axis, graph, available):
    """Draw ``graph`` over the edges ``available`` in a sample."""
    graph = np.asarray(graph, dtype=bool)
    available = np.asarray(available, dtype=bool)
    terms = {EDGES[i].term for i in np.flatnonzero(available)}
    children = {EDGES[i].child for i in np.flatnonzero(available)}
    for index in np.flatnonzero(available):
        edge = EDGES[index]
        start = np.array([0.0, TERM_Y[edge.term]])
        end = np.array([1.0, CHILD_Y[edge.child]])
        direction = (end - start) / np.linalg.norm(end - start)
        tail = start + NODE_RADIUS * direction
        head = end - NODE_RADIUS * direction
        present = graph[index]
        axis.add_patch(
            FancyArrowPatch(
                tail,
                head,
                arrowstyle="-|>" if present else "-",
                mutation_scale=7,
                color=COLORS[edge.child] if present else FAINT,
                linewidth=1.4 if present else 0.7,
                shrinkA=0,
                shrinkB=0,
                zorder=2 if present else 1,
            )
        )
    for term in terms:
        _node(axis, 0.0, TERM_Y[term])
        axis.text(
            -NODE_RADIUS - 0.05,
            TERM_Y[term],
            math(TERM_LABELS[term]),
            ha="right",
            va="center",
            fontsize=SMALL,
            color=INK,
        )
    for child in children:
        _node(axis, 1.0, CHILD_Y[child])
        axis.text(
            1 + NODE_RADIUS + 0.05,
            CHILD_Y[child],
            math(CHILD_LABELS[child]),
            ha="left",
            va="center",
            fontsize=SMALL + 0.5,
            color=INK,
        )
    axis.set_xlim(-0.42, 1.3)
    axis.set_ylim(-0.08, 1.08)
    axis.set_aspect("equal")
    axis.axis("off")


def _graph_legend(figure):
    handles = [
        Line2D([], [], color=COLORS[child], linewidth=1.4)
        for child in CHILDREN
    ]
    handles.append(Line2D([], [], color=FAINT, linewidth=0.7))
    labels = [f"ребро в {math(CHILD_LABELS[child])}" for child in CHILDREN]
    labels.append("кандидат, которого нет в графе")
    figure.legend(
        handles, labels, loc="lower center", ncol=len(handles), fontsize=SMALL
    )


def _panel_title(name, width=17):
    """Title of a model over a small panel; "(тема N)" is never split."""
    title = model_title(name).replace("тема ", "тема\u00a0")
    return fill(title, width, break_on_hyphens=False)


def plot_library(root, saved):
    """All candidate edges, then the true graph of every lab model."""
    configure()
    arrays = saved.arrays
    names = model_names(saved.config, "lab")
    columns = 5
    rows = -(-(len(names) + 1) // columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(WIDTH, 1.3 * rows + 0.4)
    )
    axes = axes.ravel()
    everything = np.ones(len(EDGES), dtype=bool)
    draw_graph(axes[0], everything, everything)
    axes[0].set_title(f"все кандидаты, K = {len(EDGES)}", fontsize=8)
    for axis, name in zip(axes[1:], names):
        row = np.flatnonzero(arrays["model"] == name)[0]
        draw_graph(axis, arrays["truth"][row], arrays["available"][row])
        axis.set_title(_panel_title(name), fontsize=8)
    for axis in axes[len(names) + 1 :]:
        axis.axis("off")
    _graph_legend(figure)
    figure.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.2)
    _finish(figure, root, "library")


def plot_correctness(root, saved, check):
    """Distance of the exact law of the final graph from the target law
    against the number of Euler steps N; the N of the network is marked."""
    configure()
    used = saved.settings.forecast.steps
    figure, axis = plt.subplots(figsize=(WIDTH, 2.9))
    steps = check["steps"]
    # The full and the empty source give one curve on this target: the
    # plus of the second shows inside the hollow circle of the first.
    markers = {
        "full": {"marker": "o", "markersize": 7, "markerfacecolor": "white"},
        "empty": {"marker": "+", "markersize": 6, "markeredgewidth": 1.0},
        "random": {"marker": "^", "markersize": 4},
    }
    for source, style in markers.items():
        axis.plot(
            steps,
            check[source],
            color=INK,
            linewidth=0.9,
            label=f"исходный граф {SOURCE_TITLES[source]}",
            **style,
        )
    axis.plot(
        steps,
        check["control"],
        color=MUTED,
        linestyle=(0, (4, 2)),
        linewidth=0.9,
        label="контроль: вероятности без учёта текущего графа",
    )
    # The reference 1/N runs above the curve 0.43/N of the full and the
    # empty source, so that both stay visible.
    axis.plot(steps, 1.0 / steps, color=FAINT, linewidth=0.9, zorder=0)
    last = steps[-1]
    ends = {
        "полный и пустой": check["full"][-1],
        SOURCE_TITLES["random"]: check["random"][-1],
        "контроль": check["control"][-1],
    }
    for label, value in ends.items():
        axis.annotate(
            label,
            (last, value),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=SMALL,
            color=INK,
        )
    middle = steps[2 * len(steps) // 3]
    axis.annotate(
        "наклон 1/N",
        (middle, 1.0 / middle),
        xytext=(4, 4),
        textcoords="offset points",
        va="bottom",
        fontsize=SMALL,
        color=MUTED,
    )
    axis.axvline(used, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
    axis.annotate(
        f"N = {used} в сети",
        (used, 1e-6),
        xytext=(4, 3),
        textcoords="offset points",
        va="bottom",
        fontsize=SMALL,
        color=MUTED,
    )
    axis.set(
        xscale="log",
        yscale="log",
        xlabel="число шагов Эйлера N",
        ylabel="полная вариация\nдо распределения целей",
        ylim=(1e-6, 1.6),
        xlim=(0.8, last * 4),
    )
    axis.set_xticks(steps, [str(n) for n in steps])
    axis.minorticks_off()
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, fontsize=SMALL)
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    _finish(figure, root, "correctness")


def _dot_rows(axis, positions, network, minimiser):
    """Network: dot at the mean over seeds and a line over their range;
    minimiser of J: a vertical bar."""
    for y, spread in zip(positions, network):
        axis.plot(
            [spread["min"], spread["max"]],
            [y, y],
            color=COLORS["network"],
            linewidth=1.0,
            solid_capstyle="butt",
        )
    axis.scatter(
        [spread["mean"] for spread in network],
        positions,
        s=22,
        color=COLORS["network"],
        zorder=3,
        label=NAMES["network"] + ": среднее и размах по запускам",
    )
    axis.scatter(
        minimiser,
        positions,
        s=60,
        marker="|",
        linewidths=1.6,
        color=COLORS["minimiser"],
        zorder=4,
        label=NAMES["minimiser"],
    )


def _row_axis(axis, positions, labels, counts, xlabel, top=0.8):
    axis.set_yticks(positions, labels)
    axis.tick_params(axis="y", length=0, labelsize=SMALL + 0.5)
    axis.set_xlim(-0.02, 1.02)
    axis.set_ylim(max(positions) + 0.8, min(positions) - top)
    axis.set_xlabel(xlabel)
    axis.grid(axis="y", visible=False)
    # Bare counts under one header: in the text n is the step of a chain.
    # The header stands where plot_models puts its first group title.
    column = [(str(count), y) for y, count in zip(positions, counts)]
    for text, y in [("выборок", min(positions) - 0.9), *column]:
        axis.annotate(
            text,
            (1.0, y),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=SMALL - 0.5,
            color=MUTED,
        )


def plot_models(root, rows):
    """Test samples of every model: share whose forecast is the true
    graph, for the main network and for the minimiser of J."""
    configure()
    positions, labels, group_starts = [], [], {}
    y = 0
    for kind in ("synthetic", "lab"):
        group_starts[kind] = y
        for row in (r for r in rows if r["kind"] == kind):
            positions.append(y)
            labels.append(model_title(row["model"], short=True))
            y += 1
        y += 1.6
    figure, axis = plt.subplots(figsize=(WIDTH, 0.2 * y + 1.0))
    _dot_rows(
        axis,
        positions,
        [row["network"] for row in rows],
        [row["minimiser"] for row in rows],
    )
    for kind, start in group_starts.items():
        axis.annotate(
            KIND_TITLES[kind],
            (0.0, start - 0.9),
            xycoords=("axes fraction", "data"),
            xytext=(-4, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=SMALL + 0.5,
            color=INK,
        )
    _row_axis(
        axis,
        positions,
        labels,
        [row["samples"] for row in rows],
        f"доля тестовых выборок, где граф равен ${TRUE_GRAPH}$",
        top=1.4,
    )
    handles, names = axis.get_legend_handles_labels()
    figure.legend(handles, names, loc="lower center", ncol=2, fontsize=SMALL)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    _finish(figure, root, "models")


def plot_held_out(root, rows):
    """Lab models never seen by the network: share of their samples whose
    forecast is the true graph, and the same for the minimiser of J."""
    configure()
    positions = list(range(len(rows)))
    figure, axis = plt.subplots(figsize=(WIDTH, 0.22 * len(rows) + 1.0))
    _dot_rows(
        axis,
        positions,
        [row["network"] for row in rows],
        [row["minimiser"] for row in rows],
    )
    _row_axis(
        axis,
        positions,
        [model_title(row["model"], short=True) for row in rows],
        [row["samples"] for row in rows],
        f"доля выборок модели, где граф равен ${TRUE_GRAPH}$",
    )
    handles, names = axis.get_legend_handles_labels()
    names[0] = "сеть, не видевшая модель: среднее и размах по запускам"
    figure.legend(handles, names, loc="lower center", ncol=2, fontsize=SMALL)
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    _finish(figure, root, "held_out")


def shown_steps(chain, panels=SEQUENCE_PANELS):
    """Steps of the chain to draw and the number of changes: the start and
    every step where the graph changes; if they are too many, the start,
    the last change and evenly spaced changes between them."""
    changes = chain_changes(chain)
    if len(changes) < panels:
        return np.r_[0, changes], len(changes)
    picked = np.round(np.linspace(0, len(changes) - 1, panels - 1))
    return np.r_[0, changes[picked.astype(int)]], len(changes)


def _move(before, after):
    """The edges that a step adds and removes, as mathtext."""
    parts = []
    for edge, old, new in zip(EDGES, before, after):
        if old != new:
            sign = "+" if new else "-"
            parts.append(f"${sign}\\,{EDGE_LABELS[edge.name]}$")
    return "\n".join(parts)


def _end_labels(axis, x, values, labels):
    """Labels at the line ends; lines that end close together share one.
    A chain may end on the empty graph: then there is nothing to label."""
    if len(values) == 0:
        return
    order = np.argsort(values)
    low, high = axis.get_ylim()
    close = 0.06 * (high - low)
    groups = [[order[0]]]
    for index in order[1:]:
        if values[index] - values[groups[-1][-1]] < close:
            groups[-1].append(index)
        else:
            groups.append([index])
    for group in groups:
        axis.annotate(
            ", ".join(labels[index] for index in group),
            (x, np.mean(values[group])),
            xytext=(20, 0),
            textcoords="offset points",
            va="center",
            fontsize=SMALL,
            color=INK,
        )


def _weights_along_chain(axis, item, steps_total):
    """Weights of the edges of the final graph at every step of the chain,
    labelled at the right end, and the true weights as marks there."""
    chain, weights = item["chain"], item["chain_weights"]
    tau = np.arange(len(chain)) / steps_total
    present = np.flatnonzero(chain[-1])
    for index in present:
        axis.plot(
            tau,
            weights[:, index],
            drawstyle="steps-post",
            color=COLORS[EDGES[index].child],
        )
    truth = item["truth"]
    marked = present[truth[present]] if truth is not None else []
    true = item["true_weights"][marked]
    # The marks sit a few points right of the line ends, left of their
    # labels; drawn with that offset they do not widen the y limits, so
    # their values are added to the limits here.
    axis.scatter(
        np.ones(len(marked)),
        true,
        marker="_",
        s=80,
        linewidths=1.6,
        color=COLORS["truth"],
        clip_on=False,
        zorder=4,
        transform=offset_copy(
            axis.transData, axis.figure, x=10, units="points"
        ),
    )
    axis.update_datalim(np.c_[np.ones(len(marked)), true])
    axis.autoscale_view()
    axis.set_xlim(0, 1.0)
    axis.set(xlabel="время потока $\\tau = n/N$", ylabel="параметр $w_e$")
    _end_labels(
        axis,
        1.0,
        weights[-1, present],
        [math(EDGE_LABELS[EDGES[i].name]) for i in present],
    )
    children = [
        c for c in CHILDREN if any(EDGES[i].child == c for i in present)
    ]
    handles = [
        Line2D([], [], color=COLORS[child], linewidth=LINE)
        for child in children
    ]
    labels = [
        f"параметр ребра в {math(CHILD_LABELS[child])} на шаге $n$"
        for child in children
    ]
    if item["truth"] is not None:
        handles.append(
            Line2D(
                [],
                [],
                color=COLORS["truth"],
                marker="_",
                markersize=9,
                markeredgewidth=1.6,
                linestyle="none",
            )
        )
        labels.append(NAMES["truth"])
    return handles, labels


def plot_sequence(root, saved, item):
    """The forecast of one sample as a sequence of graphs, and the weights
    of the edges of the final graph along the chain. Returns the number of
    changes of the graph along the chain."""
    configure()
    available = saved.arrays["available"][item["row"]]
    steps_total = saved.settings.forecast.steps
    chain = item["chain"]
    steps, changes = shown_steps(chain)
    figure = plt.figure(figsize=(WIDTH, 4.2))
    # Every graph panel is a sixth of the width, as in the library figure,
    # however many steps are shown; the row is centred.
    width = 1 / SEQUENCE_PANELS
    left = (1 - width * len(steps)) / 2
    for panel, step in enumerate(steps):
        axis = figure.add_axes((left + panel * width, 0.62, width, 0.25))
        draw_graph(axis, chain[step], available)
        title = f"$\\tau = {step}/{steps_total}$"
        if panel:
            title += "\n" + _move(chain[step - 1], chain[step])
        axis.set_title(title, fontsize=SMALL, color=INK)
    axis = figure.add_axes((0.1, 0.17, 0.72, 0.4))
    handles, labels = _weights_along_chain(axis, item, steps_total)
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=SMALL)
    _finish(figure, root, f"sequence_{item['model']}")
    return changes


def plot_approximation(root, item):
    """Measured data and the approximation by the forecast graph."""
    configure()
    fit = item["approximation"]
    if fit.solution is not None:
        figure = _forward_figure(fit.solution)
    else:
        figure = _weak_form_figure(fit)
    _finish(figure, root, f"approximation_{item['model']}")


def _forward_figure(solution, thin=16):
    fields = list(solution.measured)
    figure, axes = plt.subplots(
        len(fields), 1, figsize=(WIDTH, 1.6 * len(fields) + 0.6), sharex=True
    )
    axes = np.atleast_1d(axes)
    t = solution.t
    lines = []
    for axis, field in zip(axes, fields):
        (line,) = axis.plot(
            t,
            solution.modelled[field],
            color=COLORS[field],
            label=f"решение модели для {math(FIELD_LABELS[field])}",
        )
        lines.append(line)
        points = axis.scatter(
            t[::thin],
            solution.measured[field][::thin],
            s=5,
            color=MUTED,
            linewidth=0,
            zorder=3,
            label="измерение",
        )
        axis.set_ylabel(math(FIELD_LABELS[field]))
        axis.annotate(
            f"относительная ошибка {solution.error[field]:.1%}",
            (1.0, 1.0),
            xycoords="axes fraction",
            ha="right",
            va="bottom",
            fontsize=SMALL,
            color=MUTED,
        )
    axes[-1].set_xlabel("время выборки $t$")
    handles = [*lines, points]
    figure.legend(
        handles,
        [handle.get_label() for handle in handles],
        loc="lower center",
        ncol=3,
        fontsize=SMALL,
        markerscale=2,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    return figure


def _weak_form_figure(fit):
    children = list(fit.left)
    figure, axes = plt.subplots(
        1, len(children), figsize=(WIDTH, 3.2), squeeze=False
    )
    for axis, child in zip(axes[0], children):
        left, fitted = fit.left[child], fit.fitted[child]
        r2 = fit.r2[CHILDREN.index(child)]
        axis.scatter(fitted, left, s=10, color=COLORS[child], linewidth=0)
        limits = [min(left.min(), fitted.min()), max(left.max(), fitted.max())]
        axis.plot(limits, limits, color=MUTED, linewidth=0.8, zorder=0)
        axis.set_aspect("equal")
        axis.set(
            xlabel="правая часть $X\\hat w$",
            ylabel=f"левая часть $y$ для {math(CHILD_LABELS[child])}",
        )
        axis.annotate(
            f"$R^2$ = {r2:.2f}, строк $m$ = {len(left)}",
            (0.03, 0.97),
            xycoords="axes fraction",
            va="top",
            fontsize=SMALL,
            color=MUTED,
        )
    figure.tight_layout()
    return figure

"""Notebook tables of laboratory 4, as Markdown.

The numbers come from facts.py; this module only lays them out. Symbols
and titles come from notation.py.
"""

import platform

import matplotlib
import numpy as np
import scipy
import torch
from IPython.display import Markdown, display

from .collection import PARTS
from .facts import (
    METRICS,
    SHOWN_STEPS,
    collection_counts,
    configuration_quality,
    forecast_seconds_median,
    held_out_labs,
    held_out_structures,
    main_configuration,
    main_posterior,
    model_descriptions,
    model_names,
    network_size,
    novelty_separation,
    objective_by_level,
    objective_shares,
    other_minimisers,
    outside_levels,
    test_quality,
)
from .library import CHILDREN, EDGE_NAMES
from .notation import (
    CHILD_LABELS,
    EDGE_LABELS,
    EMPTY_GRAPH,
    FIELD_LABELS,
    FORECAST,
    KIND_TITLES,
    MINIMISER,
    ORIGIN_TITLES,
    PART_TITLES,
    SOURCE_TITLES,
    TRUE_GRAPH,
    configuration_title,
    graph_label,
    math,
    model_title,
)
from .report import KINDS

DASH = "—"
METRIC_TITLES = {
    "exact_truth": f"граф = ${TRUE_GRAPH}$",
    "jaccard_truth": f"расстояние Жаккара до ${TRUE_GRAPH}$",
    "exact_minimiser": f"граф = ${MINIMISER}$",
    "same_graph_all_levels": "один граф на всех $\\alpha$",
}


def _table(headers, rows):
    lines = ["|" + "|".join(headers) + "|"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    lines.extend("|" + "|".join(map(str, row)) + "|" for row in rows)
    display(Markdown("\n".join(lines)))


def _share(value):
    return f"{value:.3f}"


def _range(spread):
    """Mean over seeds with the range of the seeds."""
    if spread["min"] == spread["max"]:
        return _share(spread["mean"])
    return f"{spread['mean']:.3f} [{spread['min']:.3f}; {spread['max']:.3f}]"


def _graph(mask):
    return math(graph_label(mask))


def environment():
    """Versions of the interpreter and the libraries."""
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, "
        f"SciPy {scipy.__version__}, PyTorch {torch.__version__}, "
        f"Matplotlib {matplotlib.__version__}"
    )


def models(saved):
    """Every model of the collection and its true graph."""
    _table(
        [
            "Модель",
            "Происхождение выборок",
            "Координат пространства",
            "Базовых выборок",
            "Выборок с копиями",
            f"Порождающий граф ${TRUE_GRAPH}$",
        ],
        [
            (
                model_title(row["model"]),
                ORIGIN_TITLES[row["origin"]],
                row["space"],
                row["base_samples"],
                row["samples"],
                DASH if row["truth"] is None else _graph(row["truth"]),
            )
            for row in model_descriptions(saved)
        ],
    )


def parts(saved):
    """Samples of every kind in every part of the split."""
    counts = collection_counts(saved)
    rows = [
        (
            KIND_TITLES[kind],
            *(counts[f"part_{part}_{kind}"] for part in PARTS),
            counts[f"samples_{kind}"],
        )
        for kind in (*KINDS, "outside")
    ]
    rows.append(
        ("все", *(counts[f"part_{part}"] for part in PARTS), counts["samples"])
    )
    _table(["Выборки", *(PART_TITLES[part] for part in PARTS), "всего"], rows)


def _objective_rows(saved):
    """Name and title of each row of the tables of J: the kinds with a
    true graph, then the lab models."""
    rows = [(kind, KIND_TITLES[kind]) for kind in KINDS]
    rows += [
        (name, model_title(name)) for name in model_names(saved.config, "lab")
    ]
    return rows


def objective(saved):
    """How often the minimiser of J is the true graph, with and without
    the stability term, over all samples of a kind or a lab model."""
    shares = objective_shares(saved)
    _table(
        [
            "Выборки",
            "Число выборок",
            f"${MINIMISER} = {TRUE_GRAPH}$",
            f"${MINIMISER} = {TRUE_GRAPH}$ без слагаемого устойчивости",
        ],
        [
            (
                title,
                shares[name]["samples"],
                _share(shares[name]["with_stability"]),
                _share(shares[name]["without_stability"]),
            )
            for name, title in _objective_rows(saved)
        ],
    )


def objective_levels(saved):
    """How often the minimiser of J is the true graph at each level of the
    intervention, and the most frequent other minimiser of a lab model
    with its share among all samples of the model."""
    alphas, shares = objective_by_level(saved)
    others = other_minimisers(saved)
    rows = []
    for name, title in _objective_rows(saved):
        row = [title, *(_share(share) for share in shares[name])]
        if name in others:
            graph, share = others[name]
            row += [_graph(graph), _share(share)]
        else:
            row += [DASH, DASH]
        rows.append(row)
    _table(
        [
            "Выборки",
            *(
                f"${MINIMISER} = {TRUE_GRAPH}$, $\\alpha = {alpha:g}$"
                for alpha in alphas
            ),
            f"Самый частый ${MINIMISER} \\ne {TRUE_GRAPH}$",
            "Его доля среди выборок модели",
        ],
        rows,
    )


def network(saved):
    """Condition vector, network and training settings."""
    _, source, beta = main_configuration(saved)
    size = network_size(saved)
    seed = saved.summary["selection"]["main_seed"]
    _table(
        ["Что", "Значение"],
        [
            ("Описание выборки", f"длина вектора: {size['condition_size']}"),
            (
                "Сеть",
                f"скрытых слоёв: {size['layers']}, нейронов в слое: "
                f"{size['hidden']}, параметров: {size['parameters']}",
            ),
            (
                "Обучение",
                f"Adam, шаг {size['learning_rate']:g}, пакет "
                f"{size['batch_size']}; эпох не больше: "
                f"{size['epochs_limit']}; остановка, если на валидации нет "
                f"улучшения, эпох: {size['patience']}",
            ),
            (
                "Основная сеть",
                f"исходный граф {SOURCE_TITLES[source]}, β = {beta:g}, "
                f"запуск {seed}; эпох: {size['main_epochs']}, лучшая: "
                f"{size['main_best_epoch']}; время обучения и прогноза: "
                f"{size['main_seconds']:.0f} с",
            ),
            (
                "Прогноз",
                f"шагов Эйлера: N = {size['steps']}, цепей: "
                f"{size['forecast_draws']}",
            ),
            (
                "Всего сетей",
                f"{size['networks']}; суммарное время обучения и прогноза: "
                f"{size['training_seconds'] / 60:.0f} мин",
            ),
        ],
    )


def correctness(check):
    """The exact check: distance of the final law from the target law."""
    columns = [list(check["steps"]).index(n) for n in SHOWN_STEPS]
    names = {
        source: f"исходный граф {title}"
        for source, title in SOURCE_TITLES.items()
    }
    names["control"] = "контроль: без учёта текущего графа"
    _table(
        ["Цепь", *(f"N = {n}" for n in SHOWN_STEPS)],
        [
            (title, *(f"{check[name][i]:.2g}" for i in columns))
            for name, title in names.items()
        ],
    )


def configurations(saved):
    """Every grid configuration: validation and test agreement."""
    main, _, _ = main_configuration(saved)
    headers = ["Исходный граф, β", f"Валидация: граф = ${TRUE_GRAPH}$"]
    for kind in KINDS:
        headers += [
            f"{KIND_TITLES[kind]}: {METRIC_TITLES[key]}"
            for key in (
                "exact_truth",
                "exact_minimiser",
                "same_graph_all_levels",
            )
        ]
    rows = []
    for name, values in configuration_quality(saved).items():
        title = configuration_title(values["source"], values["beta"])
        if name == main:
            title += " (основная)"
        row = [title, _range(values["validation"])]
        for kind in KINDS:
            row += [
                _share(values[kind][key]["mean"])
                for key in (
                    "exact_truth",
                    "exact_minimiser",
                    "same_graph_all_levels",
                )
            ]
        rows.append(row)
    _table(headers, rows)


def baselines(saved):
    """The main network, also with the removal gains in the condition,
    against the minimiser of J with and without the stability term and
    against the constant graph, on the test part."""
    constant, tested = test_quality(saved)
    seed = saved.summary["selection"]["main_seed"]
    methods = {
        "network": "сеть, среднее по запускам",
        "network_seed": f"сеть, запуск {seed}",
        "gains": "сеть с приростом $\\chi^2$ в описании, среднее по запускам",
        "minimiser": "минимум $J$",
        "without_stability": "минимум $J$ без слагаемого устойчивости",
        "constant": f"постоянный граф {_graph(constant)}",
    }
    rows = []
    for kind in KINDS:
        for method, title in methods.items():
            values = tested[kind][method]
            rows.append(
                (
                    f"{KIND_TITLES[kind]} ({tested[kind]['samples']})",
                    title,
                    *(
                        _range(values[key])
                        if isinstance(values[key], dict)
                        else _share(values[key])
                        for key in METRICS
                    ),
                )
            )
    _table(["Выборки", "Метод", *(METRIC_TITLES[k] for k in METRICS)], rows)


def posterior(saved):
    """Networks with beta = 0 and the main source against the sampler on
    the test samples: total variations between the frequencies of graphs,
    means over the samples, and the noise level of such a distance."""
    _table(
        [
            "Выборки",
            "Сеть — графы семплера",
            "Графы семплера — $\\pi(G)$",
            "Уровень шума",
        ],
        [
            (
                KIND_TITLES[kind],
                _range(values["network_draws"]),
                _range(values["draws_exact"]),
                _range(values["floor"]),
            )
            for kind, values in main_posterior(saved).items()
        ],
    )


def live_forecast(saved, item, made):
    """One line about the forecast computed in the notebook."""
    draws = saved.settings.forecast.draws
    steps = ", ".join(str(n) for n in item["changes"])
    print(
        f"{model_title(item['model'])}, базовая выборка {item['base']} "
        f"(строка {item['row']}): самый частый конечный граф — в "
        f"{made.frequency[0]:.0%} из {draws} цепей; цепь совпала с "
        f"сохранённой; граф меняется на шагах n = {steps}."
    )


def weights(item):
    """Parameters w_e of the edges of the forecast and of the true graph:
    the true (or expected) value, the least-squares fit of the forecast
    and their difference; R^2 and the error of the forward solution."""
    fit, truth = item["approximation"], item["truth"]
    graph = fit.graph
    shown = graph if truth is None else graph | truth
    rows = []
    for index in np.flatnonzero(shown):
        true = item["true_weights"][index]
        fitted = fit.weights[index] if graph[index] else 0.0
        rows.append(
            (
                math(EDGE_LABELS[EDGE_NAMES[index]]),
                f"{true:.4g}",
                f"{fitted:.4g}" if graph[index] else DASH,
                f"{fitted - true:+.3g}",
            )
        )
    _table(
        [
            "Ребро",
            f"Параметр в ${TRUE_GRAPH}$",
            f"Оценка в ${FORECAST}$ по МНК",
            "Разность",
        ],
        rows,
    )
    headers = ["Производная", "$R^2$ слабой формы"]
    if fit.solution is not None:
        headers += [
            "Поле",
            "Относительная ошибка решения",
            "Среднеквадратичная разность / шум",
        ]
    rows = []
    for index, child in enumerate(CHILDREN):
        if np.isnan(fit.r2[index]):
            continue
        row = [math(CHILD_LABELS[child]), f"{fit.r2[index]:.4f}"]
        if fit.solution is not None:
            row += [
                math(FIELD_LABELS[child]),
                f"{fit.solution.error[child]:.2%}",
                f"{fit.solution.noise_ratio[child]:.2f}",
            ]
        rows.append(row)
    _table(headers, rows)


def held_out_models(saved):
    """Networks that never saw a lab model, on all samples of that model."""
    _table(
        [
            "Модель, которой не было в обучении",
            "Выборок",
            f"Сеть: граф = ${TRUE_GRAPH}$",
            f"Минимум $J$: ${MINIMISER} = {TRUE_GRAPH}$",
            "Доля выборок, далёких от обучающих",
        ],
        [
            (
                model_title(row["model"]),
                row["samples"],
                _range(row["network"]),
                _share(row["minimiser"]),
                _share(row["novel"]),
            )
            for row in held_out_labs(saved)
        ],
    )


def held_out_graphs(saved):
    """Networks that never saw a true graph, by kind of sample. A synthetic
    equation and a lab project of one topic may share a title, so the kind
    is a column of its own."""
    _table(
        [
            "Порождающий граф, исключённый из обучения",
            "Выборки",
            "Модели",
            "Выборок",
            f"Сеть: граф = ${TRUE_GRAPH}$",
            f"Минимум $J$: ${MINIMISER} = {TRUE_GRAPH}$",
        ],
        [
            (
                _graph(row["graph"]),
                KIND_TITLES[row["kind"]],
                ", ".join(model_title(n, short=True) for n in row["models"]),
                row["samples"],
                _range(row["network"]),
                _share(row["minimiser"]),
            )
            for row in held_out_structures(saved)
        ],
    )


def outside(saved):
    """The sample outside the library at every level of the intervention."""
    rows = []
    for level in outside_levels(saved):
        rows.append(
            (
                f"{level['alpha']:g}",
                _graph(level["minimiser"]),
                f"{_graph(level['forecast'])} ({level['share']:.0%})",
                f"{level['distance']:.2f} / {level['threshold']:.2f}",
                "да" if level["novel"] else "нет",
                "да" if level["j_forecast"] < level["j_empty"] else "нет",
                _graph(level["returned"]),
            )
        )
    _table(
        [
            "$\\alpha$",
            math(MINIMISER),
            "Прогноз сети (доля цепей)",
            "Расстояние / порог",
            "Далека от обучающих",
            f"$J({FORECAST}) < J({EMPTY_GRAPH})$",
            "Возвращённый граф",
        ],
        rows,
    )


def fallback(saved):
    """How often each check of the fallback rule fires, and how well the
    distance separates wrong forecasts from right ones."""
    found = saved.summary["fallback"]
    named = {
        f"тест, {KIND_TITLES[kind]}": found["test"][kind] for kind in KINDS
    }
    named["без одной модели ЛР1"] = found["held_out"]["lab"]
    named["без одного графа"] = found["held_out"]["structure"]
    _table(
        [
            "Выборки",
            "Далека от обучающих",
            f"$J({FORECAST}) \\geq J({EMPTY_GRAPH})$",
            f"Возвращён ${EMPTY_GRAPH}$",
        ],
        [
            (
                name,
                _share(values["novel"]["mean"]),
                _share(values["not_beating_empty"]["mean"]),
                _share(values["fired"]["mean"]),
            )
            for name, values in named.items()
        ],
    )
    titles = {"lab": "без одной модели ЛР1", "structure": "без одного графа"}
    _table(
        [
            "Выборки",
            "Прогнозов",
            "Доля неверных",
            "Далека, если прогноз неверен",
            "Далека, если прогноз верен",
            "Площадь под ROC-кривой расстояния",
        ],
        [
            (
                titles[study],
                values["forecasts"],
                _share(values["wrong"]),
                _share(values["novel_if_wrong"]),
                _share(values["novel_if_right"]),
                _share(values["auc"]),
            )
            for study, values in novelty_separation(saved).items()
        ],
    )


def cost(saved):
    """The laboratory 3 sampler against a forecast of the network."""
    found = saved.summary["cost"]
    graphs = found["distinct_graphs"]
    forecast = forecast_seconds_median(saved)
    _table(
        ["Величина", "Семплер ЛР3", "Прогноз сети"],
        [
            (
                "Графов, для которых вычислена $J$",
                f"медиана {graphs['median']:.0f}, среднее "
                f"{graphs['mean']:.0f}, максимум {graphs['max']:.0f}",
                f"2: ${FORECAST}$ и ${EMPTY_GRAPH}$",
            ),
            (
                "Секунд на выборку, медиана",
                f"{found['sampler_seconds']['median']:.3f}",
                f"{forecast:.4f}",
            ),
            (
                "Во сколько раз семплер дольше, медиана",
                f"{found['sampler_over_forecast_median']:.0f}",
                "",
            ),
            (
                "То же с построением строк регрессии",
                f"{found['with_preparation_median']:.0f}",
                "",
            ),
        ],
    )
    print(f"Выборок: {found['samples']} из тестовой части.")

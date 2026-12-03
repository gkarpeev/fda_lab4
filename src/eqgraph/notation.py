"""Display notation and Russian titles of laboratory 4, in one place.

The code names the fields u and v; figures and tables show them as a and
b, because in laboratory 3 u_e is the instability of edge e and one symbol
must not carry two meanings. A label is matplotlib mathtext and Markdown
LaTeX at once, so figures and tables print the same symbols; ``math``
puts it between dollar signs.
"""

from .collection import models
from .config import DEFAULT_CONFIG
from .equations import EQUATIONS
from .library import EDGES

FIELD_LABELS = {"u": "a", "v": "b"}
CHILD_LABELS = {"u": r"\dot a", "v": r"\dot b"}
TERM_LABELS = {
    "u": "a",
    "v": "b",
    "u_x": r"\partial a",
    "u_xx": r"\Delta a",
    "u*u_x": r"a\,\partial a",
    "v_x": r"\partial b",
    "f": "f",
    "f_t": r"\dot f",
}


def _edge_label(edge):
    return rf"{CHILD_LABELS[edge.child]} \leftarrow {TERM_LABELS[edge.term]}"


EDGE_LABELS = {edge.name: _edge_label(edge) for edge in EDGES}
EMPTY_GRAPH = r"\varnothing"
# The true graph, the minimiser of J and the forecast of the network.
TRUE_GRAPH = r"G^{\circ}"
MINIMISER = "G^*"
FORECAST = r"\hat G"

# Lab models by name; a synthetic equation is titled by its topic.
LAB_TITLES = {
    "lab01-navier-stokes": "Навье — Стокс (тема 1)",
    "lab02-turbine": "турбина (тема 2)",
    "lab04-maxwell": "Максвелл (тема 4)",
    "lab06-rlc": "RLC-контур (тема 6)",
    "lab08-wave": "волна (тема 8)",
    "lab09-membrane": "мембрана (тема 9)",
    "lab09-heat": "теплопроводность (тема 9)",
    "lab10-maze": "лабиринт (тема 10)",
    "lab11-euler": "Эйлер (тема 11)",
    "lab07-elasticity": "упругость (тема 7)",
}
# Topics of the synthetic equations shortened for an axis, by number.
SHORT_TOPICS = {
    1: "гидродинамика",
    2: "аэродинамика",
    3: "метка и считыватель",
    4: "волна Максвелла",
    5: "маятник с трением",
    6: "RLC-контур",
    7: "колебания стержня",
    8: "волна с затуханием",
    9: "диссипация температуры",
    10: "акустическая волна",
    11: "уравнения Эйлера",
}
# How the samples of a model were obtained (LabModel.kind for the labs).
ORIGIN_TITLES = {
    "synthetic": "синтетическое уравнение",
    "generated": "по уравнениям проекта",
    "published": "опубликованное моделирование",
    "measured": "измерение",
}
KIND_TITLES = {
    "synthetic": "синтетические уравнения",
    "lab": "проекты ЛР1",
    "outside": "вне библиотеки",
}
PART_TITLES = {
    "train": "обучение",
    "validation": "валидация",
    "test": "тест",
    "outside": "вне библиотеки",
}
SOURCE_TITLES = {"full": "полный", "empty": "пустой", "random": "случайный"}


def math(label):
    return f"${label}$"


def graph_label(mask):
    """A graph as a set of edge labels, e.g. {ȧ ← b, ḃ ← a}; ∅ if empty."""
    names = [edge.name for edge, present in zip(EDGES, mask) if present]
    if not names:
        return EMPTY_GRAPH
    return r"\{" + r",\ ".join(EDGE_LABELS[name] for name in names) + r"\}"


def _model_titles():
    """Full and short title of every model of the collection."""
    titles = {}
    for kind, index, name, topic, *_ in models(DEFAULT_CONFIG):
        if kind == "synthetic":
            full = f"{EQUATIONS[index - 1].topic} (тема {topic})"
            titles[name] = (full, f"{SHORT_TOPICS[topic]} (тема {topic})")
        else:
            titles[name] = (LAB_TITLES[name], LAB_TITLES[name])
    return titles


MODEL_TITLES = _model_titles()


def model_title(name, short=False):
    """Russian title of a model; ``short`` for an axis."""
    full, brief = MODEL_TITLES[str(name)]
    return brief if short else full


def configuration_title(source, beta):
    return f"{SOURCE_TITLES[source]}, β = {beta:g}"

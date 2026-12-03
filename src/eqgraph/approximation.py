"""A sample of the collection and its approximation by a graph.

The sample is rebuilt from its seeds, as the experiment rebuilds it. The
weights of a graph are its least-squares fit on the weak-form rows
(``collection.graph_fit``), so they are the weights that J sees. A table
without space coordinates is also solved forward: the model "graph +
weights" starts from the first measured state and runs with the known
input on the time grid of the sample. For samples with space coordinates
this laboratory has no forward solver; their approximation is the
weak-form fit itself, the left side y of each child against X w.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from .collection import graph_fit, make_samples
from .cost import sample_key
from .evaluate import scorer_of
from .library import CHILDREN, EDGES, TERMS
from .simulate import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE


@dataclass(frozen=True)
class Solution:
    """Measured and modelled fields of a table on its time grid; ``error``
    is ||modelled - measured|| / ||measured|| per field and ``noise_ratio``
    the root mean square of the difference in units of the known noise."""

    t: np.ndarray
    measured: dict
    modelled: dict
    error: dict
    noise_ratio: dict


@dataclass(frozen=True)
class Approximation:
    """Least-squares weights of ``graph`` on a sample, R^2 per child (NaN
    for a child the sample lacks), the left side y of each child with its
    fit X w, and the forward solution of a table without space."""

    graph: np.ndarray
    weights: np.ndarray
    r2: np.ndarray
    left: dict
    fitted: dict
    solution: Solution | None


def rebuild(arrays, row, config):
    """The sample of a collection row and its scorer, from their seeds.

    The least-squares weights of the stored minimiser must come out as
    stored: otherwise the rebuilt sample is not the one of the collection.
    """
    key, level = sample_key(arrays, row, config)
    sample = make_samples(key, config)[2][level]
    scorer, _ = scorer_of(sample, key, level, config)
    weights = scorer.fit(arrays["minimiser"][row])
    stored = arrays["minimiser_weights"][row]
    if not np.allclose(weights, stored, rtol=1e-9, atol=0):
        raise ValueError(f"Sample {row}: the rebuilt sample differs")
    return sample, scorer


def linear_model(weights, fields):
    """d s / dt = A s + B (f, f_t) for the state s of ``fields`` (u, then
    v): the model of a table without space as matrices A and B."""
    matrix = np.zeros((len(fields), len(fields)))
    inputs = np.zeros((len(fields), 2))
    for edge, weight in zip(EDGES, weights):
        if weight == 0:
            continue
        quantity, time_order, space_order = TERMS[edge.term]
        if space_order or quantity not in (*fields, "f"):
            raise ValueError(f"{edge.name} needs a column the table lacks")
        row = fields.index(edge.child)
        if quantity == "f":
            inputs[row, time_order] += weight
        else:
            matrix[row, fields.index(quantity)] += weight
    return matrix, inputs


def forward_solution(sample, weights):
    """Solution of the model with these weights from the first measured
    state; the known input is interpolated between the grid points."""
    if len(sample.axes) != 1:
        raise ValueError("A forward solution needs a table without space")
    (t,) = sample.axes
    fields = [name for name in CHILDREN if name in sample.fields]
    matrix, inputs = linear_model(weights, fields)
    if inputs.any() and "f" not in sample.known:
        raise ValueError("The model uses the input f; the table has none")
    known = CubicSpline(t, sample.known.get("f", np.zeros_like(t)))
    slope = known.derivative()

    def change(time, state):
        return matrix @ state + inputs @ np.array([known(time), slope(time)])

    start = np.array([sample.fields[name][0] for name in fields])
    solved = solve_ivp(
        change,
        (t[0], t[-1]),
        start,
        t_eval=t,
        method="DOP853",
        rtol=RELATIVE_TOLERANCE,
        atol=ABSOLUTE_TOLERANCE,
    )
    if solved.status != 0:
        raise RuntimeError(f"Integration failed: {solved.message}")
    measured = {name: sample.fields[name] for name in fields}
    modelled = dict(zip(fields, solved.y))
    difference = {name: modelled[name] - measured[name] for name in fields}
    return Solution(
        t=t,
        measured=measured,
        modelled=modelled,
        error={
            name: float(
                np.linalg.norm(difference[name])
                / np.linalg.norm(measured[name])
            )
            for name in fields
        },
        noise_ratio={
            name: float(
                np.sqrt(np.mean(difference[name] ** 2)) / sample.noise[name]
            )
            for name in fields
        },
    )


def approximate(arrays, row, graph, config):
    """``Approximation`` of collection row ``row`` by ``graph``."""
    graph = np.asarray(graph, dtype=bool)
    sample, scorer = rebuild(arrays, row, config)
    weights, r2, fitted = graph_fit(scorer, graph)
    left = {child: part.y for child, part in scorer.rows.items()}
    solution = None
    if len(sample.axes) == 1:
        solution = forward_solution(sample, weights)
    return Approximation(graph, weights, r2, left, fitted, solution)

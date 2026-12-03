"""Candidate edges of the common model form; the edge list lives only here.

A sample is a table with time t, an optional periodic coordinate x, a field
u, an optional second field v and an optional known input f(t). A model is a
set of edges "term -> child" with one weight per edge:

    u_t = sum of w_e * term_e over the edges into u_t,
    v_t = sum of w_e * term_e over the edges into v_t.

Every term is a derivative of a quantity that the table holds. The same
description drives the simulator (strong form) and the weak-form rows, so
the two cannot disagree about what a term means.

On a grid with two or three coordinates a name stands for a class of
operators (operators.py): u_xx is the Laplacian, u*u_x the advection
div(u w), u_x and v_x a first-order operator (gradient, divergence or curl)
and the recipe of each sample says which one.
"""

from dataclasses import dataclass

import numpy as np

CHILDREN = ("u", "v")
# term -> (quantity, order of the t derivative, order of the x derivative).
# u*u_x is the x derivative of u^2/2; written so, the weak form can move the
# derivative from the noisy data onto the test function.
TERMS = {
    "u": ("u", 0, 0),
    "v": ("v", 0, 0),
    "u_x": ("u", 0, 1),
    "u_xx": ("u", 0, 2),
    "u*u_x": ("u^2/2", 0, 1),
    "v_x": ("v", 0, 1),
    "f": ("f", 0, 0),
    "f_t": ("f", 1, 0),
}
# Optional columns a quantity needs; t and u are in every table.
QUANTITY_NEEDS = {"u": (), "u^2/2": (), "v": ("v",), "f": ("f",)}
OPTIONAL_COLUMNS = ("x", "v", "f")


@dataclass(frozen=True)
class Edge:
    """Candidate edge: a library term that enters the rate of a child."""

    child: str
    term: str

    @property
    def name(self):
        return f"{self.child}_t <- {self.term}"

    @property
    def needs(self):
        """Optional columns a table must have for this edge to exist."""
        quantity, _, space_order = TERMS[self.term]
        columns = set(QUANTITY_NEEDS[quantity])
        if self.child == "v":
            columns.add("v")
        if space_order > 0:
            columns.add("x")
        return frozenset(columns)


EDGES = (
    Edge("u", "v"),
    Edge("u", "u"),
    Edge("u", "u_x"),
    Edge("u", "u_xx"),
    Edge("u", "u*u_x"),
    Edge("u", "v_x"),
    Edge("v", "u"),
    Edge("v", "v"),
    Edge("v", "u_x"),
    Edge("v", "u_xx"),
    Edge("v", "f"),
    Edge("v", "f_t"),
)
EDGE_NAMES = tuple(edge.name for edge in EDGES)


def available(columns):
    """Edges that a table with these optional columns can carry."""
    unknown = set(columns) - set(OPTIONAL_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown columns: {sorted(unknown)}")
    return np.array([edge.needs <= set(columns) for edge in EDGES])


def child_edges(child):
    """Indices of the candidate edges that enter the rate of ``child``."""
    if child not in CHILDREN:
        raise ValueError(f"Unknown child {child!r}")
    return tuple(i for i, edge in enumerate(EDGES) if edge.child == child)


def mask_of(names):
    """Mask of the edges with the given names, e.g. ``["u_t <- v"]``."""
    unknown = set(names) - set(EDGE_NAMES)
    if unknown:
        raise ValueError(f"Unknown edges: {sorted(unknown)}")
    return np.array([name in names for name in EDGE_NAMES])


def describe(mask):
    """Short text form of a graph, e.g. ``{u_t <- v, v_t <- u}``."""
    names = [name for name, present in zip(EDGE_NAMES, mask) if present]
    return "{" + ", ".join(names) + "}" if names else "{}"

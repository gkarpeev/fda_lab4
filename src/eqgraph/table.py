"""A 1-D sample in the common tabular form, as the simulator returns it.

The table is the special case of a sample (sample.py) on the grid (t) or
(t, x) that supplies its own recipe: every term of library.TERMS is one
weak-form piece.
"""

from dataclasses import dataclass

import numpy as np

from .library import (
    CHILDREN,
    EDGES,
    OPTIONAL_COLUMNS,
    TERMS,
    available,
    child_edges,
    mask_of,
)
from .sample import Sample, is_uniform
from .weakform import ChildRecipe, Piece, tiling, window_power

MEASURED = ("u", "v")
# Quantities of library.TERMS as coefficient * product of fields.
PRODUCTS = {
    "u": (1.0, ("u",)),
    "v": (1.0, ("v",)),
    "u^2/2": (0.5, ("u", "u")),
    "f": (1.0, ("f",)),
}


@dataclass(frozen=True)
class Table:
    """A sample on a grid: one row per time, one column per point of x.

    Fields have shape (len(t), len(x)); a table without x keeps a single
    column. x is a uniform periodic grid [0, L). ``noise`` maps every
    measured field to the known standard deviation of its measurement
    error. The input f(t) is known exactly.
    """

    t: np.ndarray
    x: np.ndarray | None
    u: np.ndarray
    v: np.ndarray | None
    f: np.ndarray | None
    noise: dict

    def __post_init__(self):
        # The weak form integrates with constant cells, so the grid must be
        # uniform; a silently uneven grid would bias every row.
        if not is_uniform(self.t) or (
            self.x is not None and not is_uniform(self.x)
        ):
            raise ValueError("t and x must be uniform grids")
        shape = (len(self.t), 1 if self.x is None else len(self.x))
        for name in MEASURED:
            values = getattr(self, name)
            if values is None:
                continue
            if values.shape != shape:
                raise ValueError(f"{name} has shape {values.shape}, {shape}")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} contains non-finite values")
        if self.f is not None and self.f.shape != (len(self.t),):
            raise ValueError("f must hold one value per time")
        measured = {
            name for name in MEASURED if getattr(self, name) is not None
        }
        if set(self.noise) != measured:
            raise ValueError("Give the known noise of every measured field")
        if any(value < 0 for value in self.noise.values()):
            raise ValueError("Noise standard deviations cannot be negative")

    @property
    def columns(self):
        """Optional columns present in the table."""
        return frozenset(
            name
            for name in OPTIONAL_COLUMNS
            if getattr(self, name) is not None
        )

    @property
    def length(self):
        """Period L of the coordinate x."""
        if self.x is None:
            raise ValueError("The table has no coordinate x")
        return len(self.x) * (self.x[1] - self.x[0])


def recipe_1d(columns, unavailable=()):
    """Recipe of a 1-D table: each term of library.TERMS is one piece.

    ``unavailable`` names edges the columns allow but the sample does not
    define, e.g. f_t of a step input, which is identically zero.
    """
    allowed = available(columns) & ~mask_of(unavailable)
    with_x = "x" in columns

    def term(quantity, time_order, space_order):
        coefficient, factors = PRODUCTS[quantity]
        orders = (time_order, space_order) if with_x else (time_order,)
        return ((Piece(coefficient, factors, orders),),)

    recipe = {}
    for child in CHILDREN:
        if child == "v" and "v" not in columns:
            continue
        terms = {
            edge: term(*TERMS[EDGES[edge].term])
            for edge in child_edges(child)
            if allowed[edge]
        }
        recipe[child] = ChildRecipe(left=term(child, 1, 0), terms=terms)
    return recipe


def table_sample(table, config, unavailable=()):
    """The table as a sample on the grid (t) or (t, x) with its recipe."""
    fields = {name: getattr(table, name) for name in table.noise}
    known = {}
    if table.x is None:
        axes, periods = (table.t,), (None,)
        windows = (tiling(table.t, config.time_windows_without_x),)
        fields = {name: values[:, 0] for name, values in fields.items()}
        if table.f is not None:
            known["f"] = table.f
    else:
        axes, periods = (table.t, table.x), (None, table.length)
        windows = (
            tiling(table.t, config.time_windows),
            tiling(table.x, config.space_windows, table.length),
        )
        if table.f is not None:
            known["f"] = np.broadcast_to(table.f[:, None], table.u.shape)
    recipe = recipe_1d(table.columns, unavailable)
    return Sample(
        axes=axes,
        periods=periods,
        fields=fields,
        noise=dict(table.noise),
        known=known,
        recipe=recipe,
        windows=windows,
        power=window_power(recipe, config.window_power),
    )

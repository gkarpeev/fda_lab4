"""Weak-form regression rows of a sample on a grid of any dimension.

A test function psi = product over axes of phi((z - c) / h), with
phi(s) = (1 - s^2)^p on |s| < 1, vanishes on the border of its window with
its derivatives up to the order p - 1. Integration by parts therefore moves
every derivative from the noisy data onto psi without boundary terms:

    integral of psi * d^o q = (-1)^|o| * integral of (d^o psi) * q,

where o holds one derivative order per axis (t first) and q is a pointwise
quantity of the fields: u, u0 * u1, m0 * m1 / rho. The left side of the
equation of a child and each candidate term are sums of such pieces, one
sum per component of a vector equation. A component gives a block of rows,
one row per window; the windows do not overlap, so rows use disjoint data
and their noise is independent. All integrals are taken in ``rows``.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial

from .library import CHILDREN, EDGE_NAMES, EDGES

# A column below this share of the largest one is zero up to rounding.
ZERO_COLUMN = 1e-12


@dataclass(frozen=True)
class Piece:
    """coefficient * d^orders (product of ``factors`` / ``divisor``)."""

    coefficient: float
    factors: tuple[str, ...]
    orders: tuple[int, ...]
    divisor: str | None = None


@dataclass(frozen=True)
class ChildRecipe:
    """The equation of one child: its left side and every available term.

    A term is a tuple of blocks, one per component of the equation; a block
    is a tuple of pieces whose sum is that component. ``terms`` maps the
    index of an available edge to its term.
    """

    left: tuple
    terms: dict


@dataclass(frozen=True)
class Windows:
    """Windows along one axis: their centres and common half-width."""

    centres: np.ndarray
    half: float


@dataclass(frozen=True)
class Rows:
    """Regression y = X w of one child over its available edges."""

    edges: tuple
    X: np.ndarray
    y: np.ndarray

    @property
    def count(self):
        return len(self.y)


def check_recipe(recipe, names, dims):
    """Errors for a recipe that does not fit the sample."""
    for child, part in recipe.items():
        if child not in CHILDREN:
            raise ValueError(f"Unknown child {child!r}")
        if not part.terms:
            raise ValueError(f"The child {child} has no candidate terms")
        for edge, term in part.terms.items():
            if EDGES[edge].child != child:
                raise ValueError(
                    f"{EDGE_NAMES[edge]} is not an edge of {child}"
                )
            if len(term) != len(part.left):
                raise ValueError(
                    f"{EDGE_NAMES[edge]}: one block per component"
                )
        for term in (part.left, *part.terms.values()):
            for piece in (piece for block in term for piece in block):
                if len(piece.orders) != dims or min(piece.orders) < 0:
                    raise ValueError(f"{piece}: one order per axis")
                used = set(piece.factors) | ({piece.divisor} - {None})
                if not used <= names:
                    raise ValueError(f"{piece}: unknown field")


def recipe_edges(recipe):
    """Mask of the candidate edges that the recipe defines."""
    mask = np.zeros(len(EDGES), dtype=bool)
    for part in recipe.values():
        mask[list(part.terms)] = True
    return mask


def window_power(recipe, minimum):
    """Power p of phi for a recipe: at least ``minimum``, and k + 2 for the
    highest order k that a piece takes along one axis.

    With p = k + 2 the integrand phi^(k) * q is smooth enough at the border
    of the window for a quadrature error of order h^4; with p = k + 1 it
    has a kink there and the error falls only as h^2 (10 % for a third
    derivative over 20 grid steps).
    """
    highest = max(
        max(piece.orders)
        for part in recipe.values()
        for term in (part.left, *part.terms.values())
        for block in term
        for piece in block
    )
    return max(minimum, highest + 2)


def bump(s, order, power):
    """d^order/ds^order of phi(s) = (1 - s^2)^p on |s| < 1, zero outside.

    Derivatives below p vanish on the border: integration by parts leaves
    no boundary term, and the integrand of an order below p stays
    continuous there, which keeps the quadrature accurate.
    """
    if not 0 <= order < power:
        raise ValueError(f"A derivative of order {order} needs p > {order}")
    phi = Polynomial([1.0, 0.0, -1.0]) ** power
    return np.where(np.abs(s) < 1, phi.deriv(order)(s), 0.0)


def tiling(points, count, period=None, margin=0.0):
    """``count`` equal windows over [points[0], points[-1]] or the period.

    ``margin`` (bounded axes only) leaves that length free at both ends,
    which shifts the tiling of a smaller number of windows inwards.
    """
    if period is not None and margin:
        raise ValueError("A periodic axis is tiled over its whole period")
    span = points[-1] - points[0] - 2 * margin if period is None else period
    half = span / (2 * count)
    first = points[0] + margin
    return Windows(first + half * (2 * np.arange(count) + 1), half)


def sliding(points, width):
    """Every window of ``width`` grid steps that lies inside the axis."""
    half = width * (points[1] - points[0]) / 2
    return Windows(points[: len(points) - width] + half, half)


def window_matrices(points, windows, power):
    """Derivatives of phi along one axis, one row per window.

    Row k of the matrix of order n holds the n-th derivative of
    phi((z - c_k) / h) with respect to z, i.e. already divided by h^n.
    Windows lie inside their axis (``Sample`` checks it), so on a periodic
    axis no window crosses the border and offsets need no wrap.
    """
    scaled = (points[None, :] - windows.centres[:, None]) / windows.half
    return [
        bump(scaled, order, power) / windows.half**order
        for order in range(power)
    ]


def rows(sample):
    """Weak-form regressions of every child of the recipe: {child: Rows}."""
    matrices = [
        window_matrices(points, windows, sample.power)
        for points, windows in zip(sample.axes, sample.windows)
    ]
    cell = 1.0
    for points in sample.axes:
        cell *= points[1] - points[0]
    integrals = {}

    def integral(piece):
        key = (piece.factors, piece.divisor, piece.orders)
        if key not in integrals:
            values = sample.quantity(piece.factors, piece.divisor)
            for axis, order in enumerate(piece.orders):
                contracted = np.tensordot(
                    matrices[axis][order], values, axes=(1, axis)
                )
                values = np.moveaxis(contracted, 0, axis)
            integrals[key] = (-1) ** sum(piece.orders) * cell * values
        return integrals[key]

    def column(term):
        blocks = []
        for block in term:
            values = sum(
                piece.coefficient * integral(piece) for piece in block
            )
            keep = sample.allowed
            blocks.append(values.ravel() if keep is None else values[keep])
        return np.concatenate(blocks)

    result = {}
    for child, part in sample.recipe.items():
        edges = tuple(sorted(part.terms))
        X = np.column_stack([column(part.terms[edge]) for edge in edges])
        y = column(part.left)
        norms = np.linalg.norm(X, axis=0)
        scale = max(norms.max(), np.linalg.norm(y))
        for edge, norm in zip(edges, norms):
            # A term that vanishes on this sample (f_t of a step input) must
            # be declared unavailable in the recipe, never fitted silently;
            # rounding leaves such a column at about 1e-16 of the others.
            if norm <= ZERO_COLUMN * scale:
                raise ValueError(f"{EDGE_NAMES[edge]} vanishes on this sample")
        result[child] = Rows(edges, X, y)
    return result

"""Operators of the common form, written as sums of weak-form pieces.

The twelve edge names of library.py are operator classes; the recipe of a
sample says which operator a name is in that sample:

* u_xx is the Laplacian of u;
* u*u_x is the advection div(u w) by a transport velocity w;
* v_x, and u_x in the equation of v, is the first-order operator of the
  partner field: gradient, divergence or curl;
* u_x in the equation of u is the derivative along the main direction
  (the first coordinate), or curl u when the partner enters by a curl.

Axis 0 of a piece is t and coordinate a is axis a + 1. A term is a tuple of
blocks, one per component; a block is a tuple of pieces whose sum it is.
"""

from dataclasses import replace

from .library import EDGE_NAMES
from .weakform import ChildRecipe, Piece


def field(names, dims):
    """The field itself, one block per component name."""
    return tuple((Piece(1.0, (name,), (0,) * (dims + 1)),) for name in names)


def _shifted(piece, axis, order, factor=1.0):
    orders = list(piece.orders)
    orders[axis] += order
    return replace(
        piece, coefficient=factor * piece.coefficient, orders=tuple(orders)
    )


def derivative(term, axis, order=1):
    """d^order / d(axis)^order of every block; axis 0 is t."""
    return tuple(
        tuple(_shifted(piece, axis, order) for piece in block)
        for block in term
    )


def laplacian(term):
    """Sum of the second derivatives along every coordinate."""
    dims = len(term[0][0].orders) - 1
    return tuple(
        tuple(
            _shifted(piece, axis, 2)
            for axis in range(1, dims + 1)
            for piece in block
        )
        for block in term
    )


def gradient(name, dims):
    """Gradient of a scalar field, one block per coordinate."""
    (block,) = field((name,), dims)
    return tuple(derivative((block,), axis)[0] for axis in range(1, dims + 1))


def curl(term):
    """Curl of a vector term in three dimensions.

    (curl F)_c = d_a F_b - d_b F_a for every cyclic (c, a, b).
    """
    if len(term) != 3 or len(term[0][0].orders) != 4:
        raise ValueError("The curl needs three components in three dimensions")
    blocks = []
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        blocks.append(
            tuple(_shifted(piece, a + 1, 1) for piece in term[b])
            + tuple(_shifted(piece, b + 1, 1, -1.0) for piece in term[a])
        )
    return tuple(blocks)


def advection(names, velocity, divisor=None):
    """div(q w) of every component q: sum over j of d_j (q w_j / divisor)."""
    dims = len(velocity)
    return tuple(
        tuple(
            _shifted(Piece(1.0, (name, w), (0,) * (dims + 1), divisor), j, 1)
            for j, w in enumerate(velocity, start=1)
        )
        for name in names
    )


def child(left, named_terms):
    """ChildRecipe from terms keyed by edge name (e.g. "u_t <- u_xx")."""
    return ChildRecipe(
        left=left,
        terms={EDGE_NAMES.index(name): t for name, t in named_terms.items()},
    )


def second_order_recipe(name, dims):
    """One measured field with a second-order equation in time.

    v is defined as u_t, so u has no equation of its own: only the child v
    exists, with the left side u_tt and the candidates u, v, u_x, u_xx.
    """
    u = field((name,), dims)
    return {
        "v": child(
            derivative(u, 0, 2),
            {
                "v_t <- u": u,
                "v_t <- v": derivative(u, 0),
                "v_t <- u_x": derivative(u, 1),
                "v_t <- u_xx": laplacian(u),
            },
        )
    }


def curled(recipe):
    """The recipe tested with solenoidal functions: the curl of each term.

    With w = curl(psi e_c), integral of w . F = integral of psi (curl F)_c,
    and the curl of a gradient vanishes: an unmeasured pressure drops out.
    """
    return {
        name: ChildRecipe(
            left=curl(part.left),
            terms={edge: curl(term) for edge, term in part.terms.items()},
        )
        for name, part in recipe.items()
    }

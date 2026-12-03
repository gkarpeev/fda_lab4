"""N-D weak form: every operator against direct integration of known fields.

The weak-form rows move derivatives onto the test function; the reference
integrates psi times the strong-form value, computed analytically or by
Fourier differentiation of smooth periodic fields (exact up to 1e-12), with
an einsum that shares no code with ``rows``. The two quadratures differ by
the discretisation error of the windows, which grows with the derivative
order moved onto psi; a wrong sign, factor or axis differs by the scale.
"""

from dataclasses import replace

import numpy as np
import pytest

from eqgraph.library import EDGE_NAMES
from eqgraph.operators import (
    advection,
    child,
    curl,
    curled,
    derivative,
    field,
    gradient,
    laplacian,
)
from eqgraph.sample import Sample
from eqgraph.weakform import (
    ChildRecipe,
    Piece,
    Windows,
    bump,
    rows,
    sliding,
    tiling,
    window_matrices,
    window_power,
)

E, H = ("u0", "u1", "u2"), ("v0", "v1", "v2")


def spectral(values, axis, order=1):
    """Fourier derivative along a periodic axis of length 2 pi."""
    count = values.shape[axis]
    numbers = np.fft.fftfreq(count, 1 / count)
    shape = [1] * values.ndim
    shape[axis] = count
    factor = ((1j * numbers) ** order).reshape(shape)
    return np.real(
        np.fft.ifft(np.fft.fft(values, axis=axis) * factor, axis=axis)
    )


def direct(sample, values):
    """cell * integral of psi times ``values`` for every kept window."""
    matrices = [
        window_matrices(points, windows, sample.power)[0]
        for points, windows in zip(sample.axes, sample.windows)
    ]
    cell = np.prod([points[1] - points[0] for points in sample.axes])
    grid, windows = "tabc"[: len(matrices)], "TABC"[: len(matrices)]
    pairs = ",".join(w + g for w, g in zip(windows, grid))
    result = cell * np.einsum(f"{pairs},{grid}->{windows}", *matrices, values)
    return result.ravel() if sample.allowed is None else result[sample.allowed]


def assert_column(sample, column, blocks, tolerance):
    expected = np.concatenate([direct(sample, block) for block in blocks])
    scale = np.abs(expected).max()
    np.testing.assert_allclose(
        column, expected, rtol=0, atol=tolerance * scale
    )


def periodic_sample(fields, known, recipe, shape, counts, allowed=None):
    t = np.linspace(0, 1, shape[0])
    space = 2 * np.pi * np.arange(shape[1]) / shape[1]
    dims = len(shape) - 1
    return Sample(
        axes=(t,) + (space,) * dims,
        periods=(None,) + (2 * np.pi,) * dims,
        fields=fields,
        noise=dict.fromkeys(fields, 0.0),
        known=known,
        recipe=recipe,
        windows=(tiling(t, counts[0]),)
        + tuple(tiling(space, c, 2 * np.pi) for c in counts[1:]),
        power=window_power(recipe, 4),
        allowed=allowed,
    )


@pytest.fixture(scope="module")
def plane():
    """Velocity, pressure and density on the periodic square."""
    t, x = np.linspace(0, 1, 65), 2 * np.pi * np.arange(96) / 96
    T, X, Y = np.meshgrid(t, x, x, indexing="ij")
    one, two = X + 2 * Y - 0.5 * T, 2 * X - Y + T
    values = {
        "u0": np.sin(one) + 0.3 * np.cos(two),
        "u1": np.cos(2 * X + Y + 0.7 * T),
        "v": np.sin(X - Y + T),
    }
    rates = {
        "u0": -0.5 * np.cos(one) - 0.3 * np.sin(two),
        "u1": -0.7 * np.sin(2 * X + Y + 0.7 * T),
    }
    return values, rates, {"rho": 2 + np.cos(X) * np.sin(Y)}


def test_two_dimensional_momentum_terms(plane):
    values, rates, known = plane
    names = ("u0", "u1")
    recipe = {
        "u": child(
            derivative(field(names, 2), 0),
            {
                "u_t <- u": field(names, 2),
                "u_t <- u_x": derivative(field(names, 2), 1),
                "u_t <- u_xx": laplacian(field(names, 2)),
                "u_t <- u*u_x": advection(names, names, divisor="rho"),
                "u_t <- v_x": gradient("v", 2),
            },
        )
    }
    sample = periodic_sample(values, known, recipe, (65, 96, 96), (4, 3, 3))
    part = rows(sample)["u"]
    strong = {
        "u_t <- u": [values[n] for n in names],
        "u_t <- u_x": [spectral(values[n], 1) for n in names],
        "u_t <- u_xx": [
            spectral(values[n], 1, 2) + spectral(values[n], 2, 2)
            for n in names
        ],
        "u_t <- u*u_x": [
            sum(
                spectral(values[n] * values[w] / known["rho"], axis)
                for axis, w in enumerate(names, start=1)
            )
            for n in names
        ],
        "u_t <- v_x": [spectral(values["v"], 1), spectral(values["v"], 2)],
    }
    for edge, column in zip(part.edges, part.X.T):
        assert_column(sample, column, strong[EDGE_NAMES[edge]], 2e-3)
    assert_column(sample, part.y, [rates[n] for n in names], 2e-3)
    assert part.count == 2 * 4 * 3 * 3


def test_pieces_that_differ_only_in_the_divisor_are_integrated_apart(plane):
    """u0 / rho and u0 have equal factors and orders: an integral cached
    without the divisor would give both columns the same values."""
    values, _, known = plane
    orders = (0, 0, 0)
    recipe = {
        "u": child(
            derivative(field(("u0",), 2), 0),
            {
                "u_t <- u": ((Piece(1.0, ("u0",), orders, "rho"),),),
                "u_t <- u_x": ((Piece(1.0, ("u0",), orders),),),
            },
        )
    }
    sample = periodic_sample(values, known, recipe, (65, 96, 96), (2, 3, 3))
    part = rows(sample)["u"]
    strong = {
        "u_t <- u": values["u0"] / known["rho"],
        "u_t <- u_x": values["u0"],
    }
    for edge, column in zip(part.edges, part.X.T):
        assert_column(sample, column, [strong[EDGE_NAMES[edge]]], 1e-12)


@pytest.fixture(scope="module")
def space():
    """Two smooth periodic vector fields in the cube."""
    t, x = np.linspace(0, 1, 17), 2 * np.pi * np.arange(40) / 40
    T, X, Y, Z = np.meshgrid(t, x, x, x, indexing="ij")
    e = (
        np.sin(Y + Z - T) + 0.5 * np.cos(2 * X),
        np.cos(X - Z + 0.5 * T) * np.sin(Y),
        np.sin(X + Y + T) + 0.2 * np.cos(Z),
    )
    h = (np.cos(X + 2 * Z), np.sin(Y - X + T), np.cos(X) * np.cos(Y))
    fields = dict(zip(E, e)) | dict(zip(H, h))
    rates = (
        -np.cos(Y + Z - T),
        -0.5 * np.sin(X - Z + 0.5 * T) * np.sin(Y),
        np.cos(X + Y + T),
    )
    return fields | {"rates": rates}


def fields_of(space):
    return {name: space[name] for name in E + H}


def curl_of(components):
    """Fourier curl of three components on axes 1, 2, 3 (x, y, z)."""
    f = components
    return (
        spectral(f[2], 2) - spectral(f[1], 3),
        spectral(f[0], 3) - spectral(f[2], 1),
        spectral(f[1], 1) - spectral(f[0], 2),
    )


def test_curl_helper_and_third_derivatives(space):
    """curl, Laplace, curl of Laplace (order 3) and of the advection."""
    e = [space[n] for n in E]
    h = [space[n] for n in H]
    laplace = [sum(spectral(c, axis, 2) for axis in (1, 2, 3)) for c in e]
    advected = [
        sum(spectral(e[i] * e[j], j + 1) for j in range(3)) for i in range(3)
    ]
    terms = {
        "u_t <- u": (field(E, 3), e, 1e-3),
        "u_t <- u_x": (curl(field(E, 3)), curl_of(e), 2e-3),
        "u_t <- u_xx": (curl(laplacian(field(E, 3))), curl_of(laplace), 2e-2),
        "u_t <- u*u_x": (curl(advection(E, E)), curl_of(advected), 5e-3),
        "u_t <- v_x": (curl(field(H, 3)), curl_of(h), 2e-3),
    }
    recipe = {
        "u": child(
            curl(field(H, 3)),
            {name: term for name, (term, _, _) in terms.items()},
        )
    }
    sample = periodic_sample(
        fields_of(space), {}, recipe, (17, 40, 40, 40), (1, 2, 2, 2)
    )
    part = rows(sample)["u"]
    for edge, column in zip(part.edges, part.X.T):
        _, strong, tolerance = terms[EDGE_NAMES[edge]]
        assert_column(sample, column, strong, tolerance)


def test_a_curled_recipe_takes_the_curl_of_its_left_side_too(space):
    """Tested with w = curl(psi e_c), the row of u_t is psi (curl u_t)_c."""
    recipe = curled(
        {"u": child(derivative(field(E, 3), 0), {"u_t <- u": field(E, 3)})}
    )
    sample = periodic_sample(
        fields_of(space), {}, recipe, (17, 40, 40, 40), (1, 2, 2, 2)
    )
    part = rows(sample)["u"]
    assert_column(sample, part.y, curl_of(space["rates"]), 2e-3)
    assert_column(sample, part.X[:, 0], curl_of([space[n] for n in E]), 2e-3)


def test_the_curl_removes_a_pressure_gradient(space):
    """curl(grad p) cancels piece by piece, so an unmeasured pressure
    drops out of a curled equation; as a term it would vanish."""
    names = ("u0", "u1", "u2")
    pressure = {"v": space["v0"]}
    recipe = curled(
        {
            "u": child(
                derivative(field(names, 3), 0),
                {"u_t <- v_x": gradient("v", 3)},
            )
        }
    )
    sample = periodic_sample(
        {**{n: space[n] for n in names}, **pressure},
        {},
        recipe,
        (17, 40, 40, 40),
        (1, 2, 2, 2),
    )
    with pytest.raises(ValueError, match="u_t <- v_x vanishes"):
        rows(sample)


def test_the_power_grows_with_the_highest_derivative_along_an_axis():
    """p = 4 up to second derivatives; the curl of a Laplacian
    takes a third derivative along one axis and needs p = 5."""
    vector = field(E, 3)
    assert window_power({"u": child(derivative(vector, 0), {})}, 4) == 4
    second = {
        "u": child(derivative(vector, 0), {"u_t <- u_xx": laplacian(vector)})
    }
    assert window_power(second, 4) == 4
    assert window_power(curled(second), 4) == 5


def test_bump_derivatives_match_finite_differences():
    s = np.linspace(-1.2, 1.2, 24001)
    step = s[1] - s[0]
    for order in range(1, 4):
        values = bump(s, order, 4)
        numeric = np.gradient(bump(s, order - 1, 4), step)
        inside = np.abs(s) < 0.999
        np.testing.assert_allclose(values[inside], numeric[inside], atol=1e-5)
        assert np.all(values[np.abs(s) >= 1] == 0)
    with pytest.raises(ValueError, match="needs p > 4"):
        bump(s, 4, 4)


def test_kept_windows_select_their_rows(plane):
    values, _, known = plane
    recipe = {
        "u": child(
            derivative(field(("u0",), 2), 0), {"u_t <- u": field(("u0",), 2)}
        )
    }
    full = periodic_sample(values, known, recipe, (65, 96, 96), (2, 3, 3))
    allowed = np.zeros((2, 3, 3), dtype=bool)
    allowed[0, 1, 2] = allowed[1, 0, 0] = True
    kept = periodic_sample(
        values, known, recipe, (65, 96, 96), (2, 3, 3), allowed
    )
    order = np.flatnonzero(allowed.ravel())
    np.testing.assert_array_equal(rows(kept)["u"].y, rows(full)["u"].y[order])


def test_sliding_windows_start_at_every_point():
    points = np.linspace(-1, 1, 21)
    windows = sliding(points, 4)
    assert len(windows.centres) == 21 - 4
    assert windows.half == pytest.approx(0.2)
    np.testing.assert_allclose(windows.centres - windows.half, points[:17])


def test_a_margin_shifts_a_tiling_by_half_a_window():
    """The shifted tilings of the turbine: count - 1 windows with a margin
    of half a window sit between the windows of the plain tiling."""
    points = np.linspace(0, 12, 49)
    plain = tiling(points, 4)
    shifted = tiling(points, 3, margin=plain.half)
    assert shifted.half == pytest.approx(plain.half)
    np.testing.assert_allclose(
        shifted.centres, (plain.centres[:-1] + plain.centres[1:]) / 2
    )
    with pytest.raises(ValueError, match="whole period"):
        tiling(points, 3, period=12.0, margin=1.0)


def test_windows_must_lie_inside_their_axis(plane):
    """Integration by parts leaves no boundary term only if every window
    lies inside its axis. A periodic axis spans one period from its first
    point, and the offsets are not wrapped, so no window may cross it."""
    values, _, known = plane
    recipe = {
        "u": child(
            derivative(field(("u0",), 2), 0), {"u_t <- u": field(("u0",), 2)}
        )
    }
    sample = periodic_sample(values, known, recipe, (65, 96, 96), (2, 3, 3))
    time, space, other = sample.windows
    crossing = Windows(space.centres + space.half, space.half)
    longer = Windows(time.centres, 1.01 * time.half)
    for windows in ((time, crossing, other), (longer, space, other)):
        with pytest.raises(ValueError, match="beyond its axis"):
            replace(sample, windows=windows)


def test_recipes_that_do_not_fit_the_sample_are_errors(plane):
    values, _, known = plane
    u = field(("u0",), 2)

    def sample(recipe):
        return periodic_sample(values, known, recipe, (65, 96, 96), (2, 2, 2))

    with pytest.raises(ValueError, match="not an edge of u"):
        sample({"u": child(derivative(u, 0), {"v_t <- u": u})})
    with pytest.raises(ValueError, match="one block per component"):
        sample(
            {
                "u": child(
                    derivative(u, 0), {"u_t <- u": field(("u0", "u1"), 2)}
                )
            }
        )
    with pytest.raises(ValueError, match="unknown field"):
        sample({"u": child(derivative(u, 0), {"u_t <- u": field(("w",), 2)})})
    with pytest.raises(ValueError, match="one order per axis"):
        bad = ((Piece(1.0, ("u0",), (0, 1)),),)
        sample({"u": ChildRecipe(left=derivative(u, 0), terms={1: bad})})
    with pytest.raises(ValueError, match="no candidate terms"):
        sample({"u": ChildRecipe(left=derivative(u, 0), terms={})})

"""Weak-form rows of 1-D tables: the stored reference rows, integration by
parts, recovery of the true weights."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from eqgraph.config import DEFAULT_CONFIG
from eqgraph.equations import EQUATIONS
from eqgraph.library import EDGES
from eqgraph.regression import fit
from eqgraph.simulate import Forcing, simulate
from eqgraph.synthetic import make_setup
from eqgraph.table import Table, table_sample
from eqgraph.weakform import rows, tiling, window_matrices

PINNED = Path(__file__).parent / "data" / "eqgraph_rows_1d.npz"


def test_1d_rows_match_reference():
    """tests/data/eqgraph_rows_1d.npz holds four small random tables and
    their reference rows, computed by a 1-D code. The N-D code sums the
    same products in another order, so rows agree up to rounding (1e-16)."""
    pinned = np.load(PINNED)
    time_windows, space_windows, ode_windows, power = pinned["windows"]
    config = replace(
        DEFAULT_CONFIG,
        time_windows=int(time_windows),
        space_windows=int(space_windows),
        time_windows_without_x=int(ode_windows),
        window_power=int(power),
    )
    labels = {key.split("/")[0] for key in pinned.files if "/" in key}
    assert labels == {"x_v", "v_f", "x", "x_v_f"}
    for label in sorted(labels):

        def stored(name):
            key = f"{label}/{name}"
            return pinned[key] if key in pinned.files else None

        noise = {"u": 0.1} | ({"v": 0.2} if stored("v") is not None else {})
        table = Table(
            stored("t"),
            stored("x"),
            stored("u"),
            stored("v"),
            stored("f"),
            noise,
        )
        computed = rows(table_sample(table, config))
        assert {f"{label}/{c}/X" for c in computed} == {
            key
            for key in pinned.files
            if key.startswith(f"{label}/") and key.endswith("/X")
        }
        for child, part in computed.items():
            assert part.edges == tuple(stored(f"{child}/edges"))
            for name in ("X", "y"):
                expected = stored(f"{child}/{name}")
                np.testing.assert_allclose(
                    getattr(part, name),
                    expected,
                    rtol=0,
                    atol=1e-13 * np.abs(expected).max(),
                )


def direct_rows(sample, strong):
    """cell * integral of psi times the strong-form values of every term."""
    matrices = [
        window_matrices(points, windows, sample.power)[0]
        for points, windows in zip(sample.axes, sample.windows)
    ]
    cell = np.prod([points[1] - points[0] for points in sample.axes])
    if len(matrices) == 1:
        return {k: cell * matrices[0] @ v for k, v in strong.items()}
    time, space = matrices
    return {k: cell * (time @ v @ space.T).ravel() for k, v in strong.items()}


def assert_rows_match(sample, strong):
    """Both sides are quadratures of the same integral and differ by the
    discretisation error of the windows: up to 5e-4 of the scale for u_xx,
    whose psi_xx vanishes only quadratically on the border at p = 4. A
    wrong sign or factor would differ by the scale itself."""
    expected = direct_rows(sample, strong)
    for child, part in rows(sample).items():
        columns = [EDGES[e].term for e in part.edges] + [f"{child}_t"]
        values = np.column_stack([part.X, part.y])
        for column, name in zip(values.T, columns):
            scale = np.abs(expected[name]).max()
            np.testing.assert_allclose(
                column, expected[name], atol=2e-3 * scale, err_msg=name
            )


def test_every_term_of_a_table_with_x_and_v():
    t = np.linspace(0, 2, DEFAULT_CONFIG.time_points)
    x = 2 * np.pi * np.arange(256) / 256
    T, X = np.meshgrid(t, x, indexing="ij")
    first, second, third = X - 0.7 * T, 2 * X + 0.3 * T, 3 * X + T
    u = np.sin(first) + 0.5 * np.cos(second)
    u_x = np.cos(first) - np.sin(second)
    v = np.cos(third) + 0.2 * np.sin(X)
    strong = {
        "u": u,
        "v": v,
        "u_x": u_x,
        "u_xx": -np.sin(first) - 2 * np.cos(second),
        "u*u_x": u * u_x,
        "v_x": -3 * np.sin(third) + 0.2 * np.cos(X),
        "u_t": -0.7 * np.cos(first) - 0.15 * np.sin(second),
        "v_t": -np.sin(third),
    }
    table = Table(t, x, u, v, None, {"u": 0.0, "v": 0.0})
    assert_rows_match(table_sample(table, DEFAULT_CONFIG), strong)


def test_every_term_of_a_table_with_an_input():
    t = np.linspace(0, 30, DEFAULT_CONFIG.time_points_without_x)
    forcing = Forcing(np.array([1.0, 0.4]), np.array([0.9, 2.2]), np.zeros(2))
    u, v = np.sin(1.1 * t), np.cos(0.6 * t)
    strong = {
        "u": u,
        "v": v,
        "f": forcing.value(t),
        "f_t": forcing.rate(t),
        "u_t": 1.1 * np.cos(1.1 * t),
        "v_t": -0.6 * np.sin(0.6 * t),
    }
    table = Table(
        t, None, u[:, None], v[:, None], forcing.value(t), {"u": 0, "v": 0}
    )
    assert_rows_match(table_sample(table, DEFAULT_CONFIG), strong)


def test_a_term_that_vanishes_must_be_declared_unavailable():
    """f_t of a step input is zero up to rounding: fitting it would be a
    silent guess, so the rows refuse it until the recipe drops it."""
    t = np.linspace(0, 30, DEFAULT_CONFIG.time_points_without_x)
    table = Table(
        t,
        None,
        np.sin(t)[:, None],
        np.cos(t)[:, None],
        np.ones_like(t),
        {"u": 0.0, "v": 0.0},
    )
    with pytest.raises(ValueError, match="v_t <- f_t vanishes"):
        rows(table_sample(table, DEFAULT_CONFIG))
    sample = table_sample(table, DEFAULT_CONFIG, unavailable=("v_t <- f_t",))
    assert 11 not in rows(sample)["v"].edges


@pytest.mark.parametrize("equation", EQUATIONS, ids=lambda e: str(e.number))
def test_noise_free_rows_recover_the_true_weights(equation):
    rng = np.random.default_rng(equation.number)
    setup = make_setup(equation, rng, DEFAULT_CONFIG)
    sample = table_sample(simulate(setup), DEFAULT_CONFIG)
    for child, part in rows(sample).items():
        edges = np.array(part.edges)
        true = setup.weights[edges] != 0
        if not true.any():
            # Only the static pressure field of equations 1, 2 and 11.
            assert np.abs(part.y).max() < 1e-9 * np.abs(part.X).max()
            continue
        weights = fit(part.X[:, true], part.y)
        np.testing.assert_allclose(
            weights, setup.weights[edges[true]], rtol=2e-3
        )


def test_windows_do_not_overlap_so_rows_are_independent():
    grids = (
        (np.linspace(0, 1, 257), 16, None),
        (2 * np.pi * np.arange(256) / 256, 8, 2 * np.pi),
    )
    for points, count, period in grids:
        values = window_matrices(points, tiling(points, count, period), 4)[0]
        # Rounding can leave a border point a hair inside two windows with
        # a weight near 1e-40; such weights do not couple the rows.
        support = values > 1e-12 * values.max()
        assert not np.any(support.sum(axis=0) > 1)
        # Equal windows: every row has the same noise variance.
        np.testing.assert_allclose(
            (values**2).sum(axis=1), (values[0] ** 2).sum(), rtol=1e-12
        )
        assert support.any(axis=0).mean() > 0.9

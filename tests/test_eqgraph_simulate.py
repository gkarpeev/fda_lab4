"""The simulator against analytic solutions; the eleven equations."""

import numpy as np
import pytest

from eqgraph.config import DEFAULT_CONFIG
from eqgraph.equations import EQUATIONS
from eqgraph.library import EDGE_NAMES, available, mask_of
from eqgraph.simulate import Forcing, Setup, simulate
from eqgraph.synthetic import fourier_field, make_setup

GRID = 2 * np.pi * np.arange(128) / 128
# Fields are of order one; 1e-7 is a hundred-thousandth of the 1 % noise
# yet far below any error of a wrong sign or factor.
TOLERANCE = 1e-7


def weights_of(named):
    """Weights on all candidate edges from {edge name: weight}."""
    weights = np.zeros(len(EDGE_NAMES))
    for name, value in named.items():
        weights[EDGE_NAMES.index(name)] = value
    return weights


def modes(x, amplitudes, phases):
    numbers = np.arange(1, len(amplitudes) + 1)
    return np.cos(np.multiply.outer(x, numbers) + phases) @ amplitudes


def test_heat_modes_decay_exponentially():
    kappa, t = 0.07, np.linspace(0, 2, 41)
    amplitudes, phases = np.array([1.0, 0.5, 0.3]), np.array([0.2, 1.0, 2.5])
    setup = Setup(
        weights_of({"u_t <- u_xx": kappa}),
        t,
        GRID,
        modes(GRID, amplitudes, phases),
        None,
        None,
    )
    numbers = np.arange(1, 4)
    decay = np.exp(-kappa * np.outer(t, numbers**2))
    expected = np.einsum(
        "tk,xk->tx",
        decay * amplitudes,
        np.cos(np.outer(GRID, numbers) + phases),
    )
    np.testing.assert_allclose(simulate(setup).u, expected, atol=TOLERANCE)


def test_damped_oscillator_without_coordinate():
    omega, gamma, t = 1.3, 0.4, np.linspace(0, 20, 401)
    setup = Setup(
        weights_of(
            {"u_t <- v": 1.0, "v_t <- u": -(omega**2), "v_t <- v": -gamma}
        ),
        t,
        None,
        np.array([1.0]),
        np.array([-0.5]),
        None,
    )
    damped = np.sqrt(omega**2 - gamma**2 / 4)
    slope = (-0.5 + gamma / 2) / damped
    expected = np.exp(-gamma * t / 2) * (
        np.cos(damped * t) + slope * np.sin(damped * t)
    )
    table = simulate(setup)
    assert table.u.shape == (len(t), 1)
    np.testing.assert_allclose(table.u[:, 0], expected, atol=TOLERANCE)


def test_waves_travel_both_ways():
    """u_t = -c v_x, v_t = -c u_x: u + v moves right and u - v left."""
    speed, t = 0.8, np.linspace(0, 3, 31)

    def right(x):
        return modes(x, np.array([1.0, 0.4]), np.array([0.3, 1.1]))

    def left(x):
        return modes(x, np.array([0.6, 0.0, 0.2]), np.array([2.0, 0.0, 0.5]))

    setup = Setup(
        weights_of({"u_t <- v_x": -speed, "v_t <- u_x": -speed}),
        t,
        GRID,
        (right(GRID) + left(GRID)) / 2,
        (right(GRID) - left(GRID)) / 2,
        None,
    )
    table = simulate(setup)
    ahead = right(GRID[None, :] - speed * t[:, None])
    behind = left(GRID[None, :] + speed * t[:, None])
    np.testing.assert_allclose(table.u, (ahead + behind) / 2, atol=TOLERANCE)
    np.testing.assert_allclose(table.v, (ahead - behind) / 2, atol=TOLERANCE)


def test_burgers_follows_the_cole_hopf_solution():
    """u_t + u u_x = nu u_xx is solved by u = -2 nu phi_x / phi when
    phi_t = nu phi_xx (the Cole - Hopf substitution)."""
    nu, t = 0.2, np.linspace(0, 1, 21)
    numbers = np.arange(1, 4)
    amplitudes, phases = np.array([0.8, 0.4, 0.2]), np.array([0.0, 1.0, 2.0])
    decay = np.exp(-nu * np.outer(t, numbers**2)) * amplitudes
    angles = np.outer(GRID, numbers) + phases
    phi = 2 + decay @ np.cos(angles).T
    phi_x = -(decay * numbers) @ np.sin(angles).T
    expected = -2 * nu * phi_x / phi
    setup = Setup(
        weights_of({"u_t <- u*u_x": -1.0, "u_t <- u_xx": nu}),
        t,
        GRID,
        expected[0],
        None,
        None,
    )
    np.testing.assert_allclose(simulate(setup).u, expected, atol=TOLERANCE)


def test_known_input_and_its_rate():
    """v_t = a f + b f_t, u_t = v: integrate the sinusoids by hand."""
    forcing = Forcing(
        amplitudes=np.array([1.0, 0.5]),
        frequencies=np.array([0.7, 2.0]),
        phases=np.array([0.3, 1.0]),
    )
    a, b, t = 0.6, -0.4, np.linspace(0, 10, 201)
    setup = Setup(
        weights_of({"u_t <- v": 1.0, "v_t <- f": a, "v_t <- f_t": b}),
        t,
        None,
        np.array([0.2]),
        np.array([0.1]),
        forcing,
    )
    amplitudes, frequencies, phases = (
        forcing.amplitudes,
        forcing.frequencies,
        forcing.phases,
    )
    angles = np.multiply.outer(t, frequencies) + phases
    integral = (np.cos(phases) - np.cos(angles)) @ (amplitudes / frequencies)
    double = (
        np.outer(t, np.cos(phases))
        - (np.sin(angles) - np.sin(phases)) / frequencies
    ) @ (amplitudes / frequencies)
    start = forcing.value(0.0)
    v = 0.1 + a * integral + b * (forcing.value(t) - start)
    u = 0.2 + 0.1 * t + a * double + b * (integral - start * t)
    table = simulate(setup)
    np.testing.assert_allclose(table.v[:, 0], v, atol=TOLERANCE)
    np.testing.assert_allclose(table.u[:, 0], u, atol=TOLERANCE)
    np.testing.assert_allclose(table.f, forcing.value(t))


def test_blow_up_is_an_error_that_names_the_cause():
    setup = Setup(
        weights_of({"u_t <- u": 50.0}),
        np.linspace(0, 1, 11),
        None,
        np.array([1.0]),
        None,
        None,
    )
    with pytest.raises(RuntimeError, match="blow-up"):
        simulate(setup)


def test_a_shock_is_an_error_not_a_silent_oscillation():
    """Inviscid Burgers with u0 = sin x breaks at t = 1."""
    setup = Setup(
        weights_of({"u_t <- u*u_x": -1.0}),
        np.linspace(0, 1.05, 22),
        GRID,
        np.sin(GRID),
        None,
        None,
    )
    with pytest.raises(RuntimeError, match="under-resolved"):
        simulate(setup)


def test_edges_that_need_absent_columns_are_rejected():
    setup = Setup(
        weights_of({"u_t <- u_x": 1.0}),
        np.linspace(0, 1, 5),
        None,
        np.array([1.0]),
        None,
        None,
    )
    with pytest.raises(ValueError, match="need absent columns"):
        simulate(setup)


def test_availability_follows_the_columns():
    def names(columns):
        return {n for n, ok in zip(EDGE_NAMES, available(columns)) if ok}

    assert names({"x"}) == {
        "u_t <- u",
        "u_t <- u_x",
        "u_t <- u_xx",
        "u_t <- u*u_x",
    }
    assert names({"v", "f"}) == {
        "u_t <- v",
        "u_t <- u",
        "v_t <- u",
        "v_t <- v",
        "v_t <- f",
        "v_t <- f_t",
    }
    assert len(names({"x", "v"})) == 10
    assert len(names({"x", "v", "f"})) == 12


# Physics of the reduced equations: the sign of every weight, and the
# coefficients fixed by the equation itself (kinematics q_t = i, x_t = v,
# u_t = v; convection -u u_x).
SIGNS = {
    "u_t <- u_xx": 1,  # viscosity, heat conduction
    "v_t <- u_xx": 1,  # elasticity: squared speed of sound
    "v_t <- u": -1,  # restoring force of a spring or a capacitor
    "v_t <- v": -1,  # friction, resistance, attenuation
    "u_t <- v_x": -1,  # pressure gradient; Maxwell and acoustic waves
    "v_t <- u_x": -1,  # Maxwell and acoustic waves
    "v_t <- f": 1,  # external force or source voltage
    "v_t <- f_t": -1,  # induced voltage of the mutual inductance
}
FIXED = {"u_t <- v": 1.0, "u_t <- u*u_x": -1.0}


@pytest.mark.parametrize("equation", EQUATIONS, ids=lambda e: str(e.number))
def test_every_equation_draws_its_true_graph(equation):
    for seed in range(3):
        rng = np.random.default_rng(seed)
        setup = make_setup(equation, rng, DEFAULT_CONFIG)
        np.testing.assert_array_equal(setup.graph, mask_of(equation.truth))
        assert setup.columns == equation.columns
        assert np.all(available(setup.columns)[setup.graph])
        for name in equation.truth:
            weight = setup.weights[EDGE_NAMES.index(name)]
            if name in FIXED:
                assert weight == FIXED[name], name
            else:
                assert np.sign(weight) == SIGNS[name], name
        table = simulate(setup)
        assert np.abs(table.u).max() < 1e3


def test_initial_fields_hold_several_modes_with_peak_one():
    field = fourier_field(np.random.default_rng(3), GRID, 6)
    spectrum = np.abs(np.fft.rfft(field))
    assert np.abs(field).max() == pytest.approx(1.0)
    assert np.count_nonzero(spectrum > 1e-9 * spectrum.max()) == 6
    assert spectrum[0] < 1e-9 * spectrum.max()

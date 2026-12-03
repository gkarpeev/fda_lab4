"""Synthetic base samples of the eleven equations.

Initial fields hold several Fourier modes and inputs several frequencies:
with a single mode u_xx is proportional to u and the true graph could not
be told from another one.
"""

import numpy as np

from .equations import EQUATIONS
from .library import EDGE_NAMES
from .simulate import Forcing, Setup, measure, simulate
from .table import table_sample

FORCING_FREQUENCIES = 3


def fourier_field(rng, x, modes):
    """Zero-mean periodic field of ``modes`` harmonics with peak one.

    Amplitudes fall as 1/k^2 and their random factors stay in [0.5, 1]: no
    draw is dominated by a high mode, which would steepen the nonlinear
    equations into a front, yet u, u_x and u_xx are far from proportional.
    """
    numbers = np.arange(1, modes + 1)
    amplitudes = rng.uniform(0.5, 1.0, size=modes) / numbers**2
    phases = rng.uniform(0, 2 * np.pi, size=modes)
    field = np.cos(np.outer(x, numbers) + phases) @ amplitudes
    return field / np.abs(field).max()


def make_setup(equation, rng, config):
    """Draw parameters, initial fields and input of one sample."""
    values = np.asarray(equation.draw(rng), dtype=float)
    if values.shape != (len(equation.truth),) or np.any(values == 0):
        raise ValueError(
            f"Equation {equation.number}: one non-zero weight per true edge"
        )
    weights = np.zeros(len(EDGE_NAMES))
    for name, value in zip(equation.truth, values):
        weights[EDGE_NAMES.index(name)] = value
    u_peak, v_peak = equation.peaks
    if "x" in equation.columns:
        t = np.linspace(0, equation.duration, config.time_points)
        x = 2 * np.pi * np.arange(config.space_points) / config.space_points
        u0 = u_peak * fourier_field(rng, x, config.modes)
        v0 = v_peak * fourier_field(rng, x, config.modes)
    else:
        t = np.linspace(0, equation.duration, config.time_points_without_x)
        x = None
        u0 = u_peak * rng.normal(size=1)
        v0 = v_peak * rng.normal(size=1)
    forcing = None
    if "f" in equation.columns:
        forcing = Forcing(
            amplitudes=rng.uniform(0.5, 1.5, FORCING_FREQUENCIES),
            frequencies=rng.uniform(*equation.band, FORCING_FREQUENCIES),
            phases=rng.uniform(0, 2 * np.pi, FORCING_FREQUENCIES),
        )
    return Setup(
        weights=weights,
        t=t,
        x=x,
        u0=u0,
        v0=v0 if "v" in equation.columns else None,
        forcing=forcing,
    )


def synthetic_sample(number, config, rng):
    """Setup and measured sample of equation ``number``."""
    setup = make_setup(EQUATIONS[number - 1], rng, config)
    table = measure(simulate(setup), config.noise_fraction, rng)
    return setup, table_sample(table, config)

"""One simulator for every model of the common form.

The state is u (and v) on the periodic grid of x; x derivatives are taken
in Fourier space and ``solve_ivp`` steps in time. A table without x is the
same code with a single point and no x derivatives. An unsuccessful
integration, non-finite values, unbounded growth or a spectrum the grid
cannot resolve raise an error that names the cause.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .library import EDGES, TERMS, available, describe
from .table import Table

RELATIVE_TOLERANCE = 1e-10
ABSOLUTE_TOLERANCE = 1e-12
GROWTH_LIMIT = 1e6
# The top third of the Fourier modes is the resolution margin. Against a
# four times finer grid the error of a solution stays below its amplitude
# in the margin, so the limit keeps the error a thousand times below the
# measurement noise (1 % of the peak).
MARGIN_SHARE = 1 / 3
RESOLUTION_LIMIT = 1e-5


@dataclass(frozen=True)
class Forcing:
    """Known input f(t) = sum_k a_k sin(w_k t + p_k) and its rate f_t."""

    amplitudes: np.ndarray
    frequencies: np.ndarray
    phases: np.ndarray

    def _angles(self, t):
        return np.multiply.outer(t, self.frequencies) + self.phases

    def value(self, t):
        return np.sin(self._angles(t)) @ self.amplitudes

    def rate(self, t):
        return np.cos(self._angles(t)) @ (self.amplitudes * self.frequencies)


@dataclass(frozen=True)
class Setup:
    """Everything needed to simulate one sample.

    ``weights`` holds one value per candidate edge, zero for absent edges.
    Initial fields have one value per point of x (a single value without x).
    """

    weights: np.ndarray
    t: np.ndarray
    x: np.ndarray | None
    u0: np.ndarray
    v0: np.ndarray | None
    forcing: Forcing | None

    @property
    def columns(self):
        present = {"x": self.x, "v": self.v0, "f": self.forcing}
        return frozenset(
            name for name, part in present.items() if part is not None
        )

    @property
    def graph(self):
        return np.asarray(self.weights) != 0


def wavenumbers(x):
    """Angular wavenumbers of ``rfft`` on the periodic grid x."""
    step = x[1] - x[0]
    return 2 * np.pi * np.fft.rfftfreq(len(x), d=step)


def x_derivative(values, numbers, order):
    """Spectral derivative of the given order along the last axis."""
    if order == 0:
        return values
    factor = (1j * numbers) ** order
    if order % 2 == 1 and values.shape[-1] % 2 == 0:
        # The Nyquist mode of a real field has no sign of direction; an odd
        # derivative of it is not real, so it is dropped.
        factor[-1] = 0.0
    spectrum = np.fft.rfft(values, axis=-1) * factor
    return np.fft.irfft(spectrum, n=values.shape[-1], axis=-1)


def _rate_function(setup):
    size = len(setup.u0)
    numbers = None if setup.x is None else wavenumbers(setup.x)
    active = [(e, w) for e, w in zip(EDGES, setup.weights) if w != 0]

    def rate(time, state):
        u = state[:size]
        quantities = {"u": u, "u^2/2": 0.5 * u * u, "v": state[size:]}
        rates = {"u": np.zeros(size), "v": np.zeros(size)}
        for edge, weight in active:
            quantity, time_order, space_order = TERMS[edge.term]
            if quantity == "f":
                forcing = setup.forcing
                value = (
                    forcing.rate(time) if time_order else forcing.value(time)
                )
            else:
                value = x_derivative(
                    quantities[quantity], numbers, space_order
                )
            rates[edge.child] += weight * value
        if setup.v0 is None:
            return rates["u"]
        return np.concatenate([rates["u"], rates["v"]])

    return rate


def check_resolution(name, values, axis=-1):
    """An error if the top modes along a periodic ``axis`` are not tiny."""
    spectrum = np.moveaxis(np.abs(np.fft.rfft(values, axis=axis)), axis, -1)
    margin = int(np.ceil(spectrum.shape[-1] * (1 - MARGIN_SHARE)))
    ratio = spectrum[..., margin:].max() / spectrum.max()
    if ratio > RESOLUTION_LIMIT:
        raise RuntimeError(
            f"{name} is under-resolved: the highest modes reach {ratio:.1e} "
            "of the peak (a steepening front or a shock); shorten the time "
            "span or refine the grid"
        )


def simulate(setup):
    """Noise-free table of the model ``setup.weights`` on ``setup.t``."""
    graph = setup.graph
    missing = graph & ~available(setup.columns)
    if missing.any():
        raise ValueError(f"Edges {describe(missing)} need absent columns")
    start = setup.u0 if setup.v0 is None else np.r_[setup.u0, setup.v0]
    solution = solve_ivp(
        _rate_function(setup),
        (setup.t[0], setup.t[-1]),
        start,
        t_eval=setup.t,
        method="DOP853",
        rtol=RELATIVE_TOLERANCE,
        atol=ABSOLUTE_TOLERANCE,
    )
    if solution.status != 0:
        raise RuntimeError(f"Integration failed: {solution.message}")
    states = solution.y.T
    if not np.all(np.isfinite(states)):
        raise RuntimeError("The solution is not finite (blow-up)")
    if np.abs(states).max() > GROWTH_LIMIT * max(1.0, np.abs(start).max()):
        raise RuntimeError(
            f"The solution grew more than {GROWTH_LIMIT:.0e} times (blow-up)"
        )
    size = len(setup.u0)
    fields = {"u": states[:, :size]}
    if setup.v0 is not None:
        fields["v"] = states[:, size:]
    if setup.x is not None:
        for name, values in fields.items():
            check_resolution(name, values)
    return Table(
        t=setup.t,
        x=setup.x,
        u=fields["u"],
        v=fields.get("v"),
        f=None if setup.forcing is None else setup.forcing.value(setup.t),
        noise=dict.fromkeys(fields, 0.0),
    )


def measure(clean, fraction, rng):
    """Add measurement noise: its standard deviation is ``fraction`` of the
    peak of each field, as in laboratory 3 (1 %)."""
    noisy, noise = {}, {}
    for name in clean.noise:
        values = getattr(clean, name)
        noise[name] = fraction * float(np.abs(values).max())
        noisy[name] = values + noise[name] * rng.standard_normal(values.shape)
    return Table(
        t=clean.t,
        x=clean.x,
        u=noisy["u"],
        v=noisy.get("v"),
        f=clean.f,
        noise=noise,
    )

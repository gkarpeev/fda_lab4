"""The eleven equations of laboratory 1 reduced to the common form.

Each equation states its true graph and draws its physical parameters from
a range; units make fields and rates of order one. Several topics share a
graph and differ in the ranges.
"""

from dataclasses import dataclass
from typing import Callable

from .library import mask_of


@dataclass(frozen=True)
class Equation:
    """A topic of laboratory 1 as a model of the common form.

    ``draw(rng)`` returns the weights of the true edges in the order of
    ``truth``. ``peaks`` are the largest absolute values of the initial u
    and v; ``band`` is the frequency range of the input f.
    """

    number: int
    topic: str
    formula: str
    meaning: str
    columns: frozenset
    truth: tuple
    draw: Callable
    duration: float
    peaks: tuple = (1.0, 1.0)
    band: tuple | None = None

    @property
    def graph(self):
        return mask_of(self.truth)


def _navier_stokes(viscosity, density):
    """Convection, viscosity and the gradient of a static pressure field."""

    def draw(rng):
        return (-1.0, rng.uniform(*viscosity), -1.0 / rng.uniform(*density))

    return draw


def _tag_reader(rng):
    """Natural frequency 1/sqrt(L C), loss R / L, coupling M / L."""
    frequency = rng.uniform(0.8, 1.25)
    loss, coupling = rng.uniform([0.05, 0.1], [0.3, 0.5])
    return (1.0, -(frequency**2), -loss, -coupling)


def _maxwell_wave(rng):
    permittivity, permeability = rng.uniform(0.5, 2.0, size=2)
    return (-1.0 / permittivity, -1.0 / permeability)


def _mass_spring(rng):
    mass, stiffness, damping = rng.uniform([0.5, 0.5, 0.1], [2.0, 2.0, 0.5])
    return (1.0, -stiffness / mass, -damping / mass, 1.0 / mass)


def _rlc(rng):
    """A circuit with less loss than the spring: a sharper resonance."""
    inductance, capacitance, resistance = rng.uniform(
        [0.5, 0.5, 0.02], [2.0, 2.0, 0.2]
    )
    return (
        1.0,
        -1.0 / (inductance * capacitance),
        -resistance / inductance,
        1.0 / inductance,
    )


def _rod(rng):
    """Young's modulus over density: the squared speed of sound."""
    return (1.0, rng.uniform(0.5, 2.0))


def _damped_wave(rng):
    return (1.0, rng.uniform(0.5, 2.0), -rng.uniform(0.2, 1.0))


def _heat(rng):
    return (rng.uniform(0.02, 0.1),)


def _acoustics(rng):
    """Bulk modulus K and density rho."""
    modulus, density = rng.uniform(1.0, 3.0, size=2)
    return (-modulus, -1.0 / density)


def _euler(rng):
    return (-1.0, -1.0 / rng.uniform(1.0, 3.0))


WITH_X_AND_V = frozenset({"x", "v"})
WITH_V_AND_F = frozenset({"v", "f"})
NAVIER_STOKES = ("u_t <- u*u_x", "u_t <- u_xx", "u_t <- v_x")
OSCILLATOR = ("u_t <- v", "v_t <- u", "v_t <- v", "v_t <- f")
WAVE = ("u_t <- v_x", "v_t <- u_x")
PRESSURE = "u — скорость, v = p — давление (заданное неподвижное поле)"

EQUATIONS = (
    Equation(
        number=1,
        topic="Навье — Стокс: гидродинамика",
        formula="u_t = -u u_x + nu u_xx - p_x / rho",
        meaning=PRESSURE,
        columns=WITH_X_AND_V,
        truth=NAVIER_STOKES,
        # Reynolds number U / nu from 3.3 to 10 at the peak velocity U = 1.
        draw=_navier_stokes(viscosity=(0.1, 0.3), density=(1.0, 3.0)),
        duration=1.0,
    ),
    Equation(
        number=2,
        topic="Навье — Стокс: аэродинамика",
        formula="u_t = -u u_x + nu u_xx - p_x / rho",
        meaning=PRESSURE,
        columns=WITH_X_AND_V,
        truth=NAVIER_STOKES,
        # Reynolds number from 10 to 16 at U = 0.4. A larger one steepens the
        # flow into a front before the viscous term leaves a trace above the
        # noise; a weaker pressure keeps the slow flow from steepening.
        draw=_navier_stokes(viscosity=(0.025, 0.04), density=(2.0, 5.0)),
        duration=1.0,
        peaks=(0.4, 1.0),
    ),
    Equation(
        number=3,
        topic="Максвелл: связь метки и считывателя",
        formula="q_t = i; i_t = -q / (L C) - (R / L) i - (M / L) f_t",
        meaning="u = q — заряд, v = i — ток метки, f — ток считывателя",
        columns=WITH_V_AND_F,
        truth=("u_t <- v", "v_t <- u", "v_t <- v", "v_t <- f_t"),
        draw=_tag_reader,
        duration=60.0,
        band=(0.3, 3.0),
    ),
    Equation(
        number=4,
        topic="Максвелл: распространение волны",
        formula="E_t = -H_x / eps; H_t = -E_x / mu",
        meaning="u = E — электрическое поле, v = H — магнитное поле",
        columns=WITH_X_AND_V,
        truth=WAVE,
        draw=_maxwell_wave,
        duration=2.0,
    ),
    Equation(
        number=5,
        topic="Пружинный маятник с трением",
        formula="x_t = v; v_t = -(k / m) x - (c / m) v + F / m",
        meaning="u = x — смещение, v — скорость, f = F — внешняя сила",
        columns=WITH_V_AND_F,
        truth=OSCILLATOR,
        draw=_mass_spring,
        duration=60.0,
        band=(0.3, 3.0),
    ),
    Equation(
        number=6,
        topic="RLC-контур",
        formula="q_t = i; i_t = -q / (L C) - (R / L) i + E / L",
        meaning="u = q — заряд, v = i — ток, f = E — ЭДС источника",
        columns=WITH_V_AND_F,
        truth=OSCILLATOR,
        draw=_rlc,
        duration=60.0,
        band=(0.3, 3.0),
    ),
    Equation(
        number=7,
        topic="Упругость: продольные колебания стержня",
        formula="u_t = v; v_t = (E / rho) u_xx",
        meaning="u — смещение, v — скорость",
        columns=WITH_X_AND_V,
        truth=("u_t <- v", "v_t <- u_xx"),
        draw=_rod,
        duration=2.0,
    ),
    Equation(
        number=8,
        topic="Распространение волны с затуханием",
        formula="u_t = v; v_t = c^2 u_xx - gamma v",
        meaning="u — смещение, v — скорость",
        columns=WITH_X_AND_V,
        truth=("u_t <- v", "v_t <- u_xx", "v_t <- v"),
        draw=_damped_wave,
        duration=2.0,
    ),
    Equation(
        number=9,
        topic="Диссипация температуры",
        formula="u_t = kappa u_xx",
        meaning="u — температура",
        columns=frozenset({"x"}),
        truth=("u_t <- u_xx",),
        draw=_heat,
        duration=2.0,
    ),
    Equation(
        number=10,
        topic="Рассеяние акустической волны",
        formula="p_t = -K w_x; w_t = -p_x / rho",
        meaning="u = p — давление, v = w — скорость частиц",
        columns=WITH_X_AND_V,
        truth=WAVE,
        draw=_acoustics,
        duration=2.0,
    ),
    Equation(
        number=11,
        topic="Уравнения Эйлера (до образования ударной волны)",
        formula="u_t = -u u_x - p_x / rho",
        meaning=PRESSURE,
        columns=WITH_X_AND_V,
        truth=("u_t <- u*u_x", "u_t <- v_x"),
        draw=_euler,
        # Without viscosity the flow breaks into a shock; this span stays in
        # the smooth stage for every draw (checked by the simulator).
        duration=0.4,
        peaks=(0.5, 1.0),
    ),
)

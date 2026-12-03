"""Laboratory 1 projects whose samples follow from their own formulas.

Lab 4 (Maxwell, the analytic benchmark of the lab), lab 6 (RLC circuit),
lab 8 (wave in a cube) and lab 9 (membrane and heat) have exact solutions,
so their samples are generated from those formulas with the parameters of
the labs. Base samples differ in the initial amplitudes and phases and in
the measurement noise (1 % of the peak of each field). Each
generator states the scales that bring fields and rates to order one and
the weights the true graph should have in those units.
"""

import numpy as np

from .operators import (
    child,
    curl,
    derivative,
    field,
    laplacian,
    second_order_recipe,
)
from .sample import Sample, add_noise, peak_noise
from .simulate import measure
from .table import Table, table_sample
from .weakform import tiling, window_power


def noisy_sample(clean, groups, axes, periods, counts, recipe, config, rng):
    """Generated fields with measurement noise, windows tiling every axis."""
    noise = peak_noise(clean, groups, config.noise_fraction)
    windows = tuple(
        tiling(points, count, period)
        for points, count, period in zip(axes, counts, periods)
    )
    return Sample(
        axes=axes,
        periods=periods,
        fields=add_noise(clean, noise, rng),
        noise=noise,
        known={},
        recipe=recipe,
        windows=windows,
        power=window_power(recipe, config.window_power),
    )


def lab_amplitudes(rng, values):
    """Amplitudes of the lab times a factor in [0.5, 1.5], random signs."""
    values = np.asarray(values, dtype=float)
    factors = rng.uniform(0.5, 1.5, len(values))
    return values * factors * rng.choice([-1.0, 1.0], len(values))


# Lab 6: L q'' + R q' + q / C = V f(t) with R = 10 Ohm, L = 1 mH, C = 1 uF
# and a step f = 1 of V = 1 V on [0, 2 ms]. Scales: time sqrt(LC), charge
# CV, current CV / sqrt(LC); then q'' + 2 zeta q' + q = f.
RLC_R, RLC_L, RLC_C, RLC_DURATION = 10.0, 1e-3, 1e-6, 2e-3
ZETA = RLC_R / 2 * np.sqrt(RLC_C / RLC_L)
RLC_WEIGHTS = {
    "u_t <- v": 1.0,
    "v_t <- u": -1.0,
    "v_t <- v": -2 * ZETA,
    "v_t <- f": 1.0,
}


def rlc(base, config, rng):
    """Step response from a random initial state; f_t of a step is zero.

    Base samples differ only in their random stream, as for every
    generated lab.
    """
    t = np.linspace(
        0, RLC_DURATION / np.sqrt(RLC_L * RLC_C), config.time_points_without_x
    )
    q0, i0 = rng.uniform(-1.0, 1.0, 2)
    damped = np.sqrt(1 - ZETA**2)
    a, b = q0 - 1.0, (i0 + ZETA * (q0 - 1.0)) / damped
    decay, cos, sin = np.exp(-ZETA * t), np.cos(damped * t), np.sin(damped * t)
    q = 1.0 + decay * (a * cos + b * sin)
    i = decay * ((damped * b - ZETA * a) * cos - (ZETA * b + damped * a) * sin)
    clean = Table(
        t=t,
        x=None,
        u=q[:, None],
        v=i[:, None],
        f=np.ones_like(t),
        noise={"u": 0.0, "v": 0.0},
    )
    table = measure(clean, config.noise_fraction, rng)
    return table_sample(table, config, unavailable=("v_t <- f_t",))


# Lab 4: transverse plane waves in a periodic cube, eps_r = 4, e as u and h
# as v. Scales: length = cube / (2 pi), time = length / c; then
# e_t = curl(h) / eps_r and h_t = -curl(e). The three modes of the lab share
# |k|, which makes Laplace(e) proportional to e; a fourth mode has |k|^2 = 5.
EPSILON = 4.0
MAXWELL_MODES = (
    ((1, 1, 0), (1, -1, 0), 1.0),
    ((0, 1, 1), (0, 1, -1), 0.7),
    ((1, 0, 1), (1, 0, -1), 0.4),
    ((2, 0, 1), (1, 0, -2), 0.5),
)
MAXWELL_WEIGHTS = {"u_t <- v_x": 1 / EPSILON, "v_t <- u_x": -1.0}
E, H = ("u0", "u1", "u2"), ("v0", "v1", "v2")
MAXWELL_RECIPE = {
    "u": child(
        derivative(field(E, 3), 0),
        {
            "u_t <- v": field(H, 3),
            "u_t <- u": field(E, 3),
            "u_t <- u_x": curl(field(E, 3)),
            "u_t <- u_xx": laplacian(field(E, 3)),
            "u_t <- v_x": curl(field(H, 3)),
        },
    ),
    "v": child(
        derivative(field(H, 3), 0),
        {
            "v_t <- u": field(E, 3),
            "v_t <- v": field(H, 3),
            "v_t <- u_x": curl(field(E, 3)),
            "v_t <- u_xx": laplacian(field(E, 3)),
        },
    ),
}


def maxwell(base, config, rng, points=20, times=97, duration=8.0):
    """Four plane waves with random amplitudes and phases; e and h as the
    three components of u and v."""
    x = 2 * np.pi * np.arange(points) / points
    t = np.linspace(0, duration, times)
    where = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1)
    e = np.zeros((times, points, points, points, 3))
    h = np.zeros_like(e)
    amplitudes = lab_amplitudes(rng, [mode[2] for mode in MAXWELL_MODES])
    for (k, polarisation, _), amplitude in zip(MAXWELL_MODES, amplitudes):
        k, a = np.array(k, float), np.array(polarisation, float)
        a *= amplitude / np.linalg.norm(a)
        omega = np.linalg.norm(k) / np.sqrt(EPSILON)
        phase = rng.uniform(0, 2 * np.pi)
        angle = (where @ k)[None] - omega * t[:, None, None, None] + phase
        e += np.cos(angle)[..., None] * a
        h += np.cos(angle)[..., None] * (np.cross(k, a) / omega)
    clean = {name: e[..., i] for i, name in enumerate(E)}
    clean.update({name: h[..., i] for i, name in enumerate(H)})
    period = 2 * np.pi
    return noisy_sample(
        clean,
        (E, H),
        (t, x, x, x),
        (None, period, period, period),
        (8, 2, 2, 2),
        MAXWELL_RECIPE,
        config,
        rng,
    )


# Lab 8: u_tt = c^2 Laplace(u) on [0, 1]^3, u = 0 on the border, c = 1,
# u_t(0) = 0, t in [0, 2]. The lab's single mode makes Laplace(u)
# proportional to u, so two more modes are added. Scales: length and time
# 1 / pi, so c stays one.
WAVE_MODES = (((1, 1, 1), 1.0), ((2, 1, 1), 0.5), ((1, 2, 2), 0.3))
WAVE_WEIGHTS = {"v_t <- u_xx": 1.0}


def wave(base, config, rng, points=33, times=129):
    """Three standing modes with random amplitudes; only u is measured."""
    x, t = np.linspace(0, np.pi, points), np.linspace(0, 2 * np.pi, times)
    u = np.zeros((times, points, points, points))
    amplitudes = lab_amplitudes(rng, [mode[1] for mode in WAVE_MODES])
    for (n, _), amplitude in zip(WAVE_MODES, amplitudes):
        shape = np.einsum("i,j,k->ijk", *(np.sin(order * x) for order in n))
        u += amplitude * np.multiply.outer(
            np.cos(np.linalg.norm(n) * t), shape
        )
    return noisy_sample(
        {"u": u},
        (("u",),),
        (t, x, x, x),
        (None,) * 4,
        (8, 2, 2, 2),
        second_order_recipe("u", 3),
        config,
        rng,
    )


# Lab 9: membrane u_tt + 2 gamma u_t = c^2 Laplace(u), c = 1, gamma = 0.15,
# u_t(0) = 0; heat theta_t = alpha Laplace(theta) - beta theta, alpha =
# 0.05, beta = 0.1; both on [0, 1]^2 with zero border, modes (1, 1) and
# (2, 1) with amplitudes 1 and 0.3, 41 x 41 points, 241 times on [0, 4].
# Scales: length 1 / pi; time 1 / pi for the membrane (c stays one), 1 for
# heat (its rates are already of order one).
GAMMA, ALPHA, BETA = 0.15, 0.05, 0.10
PLATE_MODES = (((1, 1), 1.0), ((2, 1), 0.3))
DAMPING = GAMMA / np.pi  # gamma in the units of the membrane samples
DIFFUSIVITY = ALPHA * np.pi**2  # alpha in the units of the heat samples
MEMBRANE_WEIGHTS = {"v_t <- u_xx": 1.0, "v_t <- v": -2 * DAMPING}
HEAT_WEIGHTS = {"u_t <- u_xx": DIFFUSIVITY, "u_t <- u": -BETA}
SCALAR = field(("u",), 2)
HEAT_RECIPE = {
    "u": child(
        derivative(SCALAR, 0),
        {
            "u_t <- u": SCALAR,
            "u_t <- u_x": derivative(SCALAR, 1),
            "u_t <- u_xx": laplacian(SCALAR),
        },
    )
}


def plate(config, rng, kind, points=41, times=241):
    """Membrane or heat on the square from the lab's two modes."""
    x = np.linspace(0, np.pi, points)
    duration = 4 * np.pi if kind == "membrane" else 4.0
    t = np.linspace(0, duration, times)
    u = np.zeros((times, points, points))
    amplitudes = lab_amplitudes(rng, [mode[1] for mode in PLATE_MODES])
    for (n, _), amplitude in zip(PLATE_MODES, amplitudes):
        shape = np.outer(np.sin(n[0] * x), np.sin(n[1] * x))
        square = n[0] ** 2 + n[1] ** 2
        if kind == "membrane":
            omega = np.sqrt(square - DAMPING**2)
            history = np.exp(-DAMPING * t) * (
                np.cos(omega * t) + DAMPING / omega * np.sin(omega * t)
            )
        else:
            history = np.exp(-(DIFFUSIVITY * square + BETA) * t)
        u += amplitude * np.multiply.outer(history, shape)
    recipe = second_order_recipe("u", 2) if kind == "membrane" else HEAT_RECIPE
    return noisy_sample(
        {"u": u},
        (("u",),),
        (t, x, x),
        (None,) * 3,
        (16, 2, 2),
        recipe,
        config,
        rng,
    )


def membrane(base, config, rng):
    return plate(config, rng, "membrane")


def heat(base, config, rng):
    return plate(config, rng, "heat")

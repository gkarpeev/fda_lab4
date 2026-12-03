"""Flows of laboratory 1: Navier-Stokes (labs 1 and 2) and Euler (lab 11).

The momentum equation u_t = -div(u u) + nu Laplace(u) - grad(p) / rho is
written with the operator classes of operators.py: u*u_x is the advection
div(u u), u_xx the Laplacian, v_x the gradient of the pressure. Lab 1 is
generated with the lab's own model; lab 2 is a measurement of velocity
without pressure, so its equation is tested with solenoidal functions (the
curl of every piece) and the pressure drops out; lab 11 is a published
simulation of compressible gas.
"""

import numpy as np
from scipy.integrate import solve_ivp

from .labdata import load, uniform_axis
from .operators import (
    advection,
    child,
    curled,
    derivative,
    field,
    gradient,
    laplacian,
)
from .sample import Sample, add_noise, peak_noise
from .simulate import check_resolution
from .weakform import tiling, window_power

U2, U3 = ("u0", "u1"), ("u0", "u1", "u2")


def momentum_recipe(names, dims, divisor=None, pressure=True):
    """Candidate terms of the momentum equation of a velocity or momentum."""
    u = field(names, dims)
    terms = {
        "u_t <- u": u,
        "u_t <- u_x": derivative(u, 1),
        "u_t <- u_xx": laplacian(u),
        "u_t <- u*u_x": advection(names, names, divisor),
    }
    if pressure:
        terms["u_t <- v_x"] = gradient("v", dims)
    return {"u": child(derivative(u, 0), terms)}


# Lab 1: incompressible flow, rho = 1, nu = 0.01, no force, on the periodic
# unit square (the domain of the PDEBench data of the lab), from a smooth
# random vorticity with peak velocity 1. Scales: length 1 / (2 pi) and
# velocity 1, so nu becomes 0.02 pi; p solves Laplace(p) = -div div(u u).
NS_VISCOSITY = 0.01 * 2 * np.pi
NS_WEIGHTS = {
    "u_t <- u*u_x": -1.0,
    "u_t <- u_xx": NS_VISCOSITY,
    "u_t <- v_x": -1.0,
}
NS_RECIPE = momentum_recipe(U2, 2)


def _initial_vorticity(rng, x, modes):
    """Cosines with wavenumbers 0 < |k| <= modes, amplitudes ~ 1/|k|."""
    vorticity = np.zeros((len(x), len(x)))
    for a in range(-modes, modes + 1):
        for b in range(0, modes + 1):
            square = a * a + b * b
            # (a, b) and (-a, -b) give the same cosine: keep one of them.
            if (b == 0 and a <= 0) or square > modes * modes:
                continue
            angle = np.add.outer(a * x, b * x) + rng.uniform(0, 2 * np.pi)
            vorticity += rng.normal() / np.sqrt(square) * np.cos(angle)
    return vorticity


def navier_stokes(
    base, config, rng, points=64, times=129, duration=2.0, modes=4
):
    """Pseudo-spectral vorticity solver; velocity and pressure as fields."""
    x = 2 * np.pi * np.arange(points) / points
    t = np.linspace(0, duration, times)
    shape = (points, points)
    kx = np.fft.fftfreq(points, 1 / points)[:, None]
    ky = np.fft.rfftfreq(points, 1 / points)[None, :]
    square = kx**2 + ky**2
    inverse = np.divide(
        1.0, square, out=np.zeros_like(square), where=square > 0
    )
    # Products are cut to the lower two thirds of the modes (dealiasing).
    lower = (np.abs(kx) < points / 3) & (ky < points / 3)

    def spatial(spectrum):
        return np.fft.irfft2(spectrum, s=shape)

    def velocity(w_hat):
        # Stream function: Laplace(psi) = -w; u = psi_y, v = -psi_x.
        stream = w_hat * inverse
        return spatial(1j * ky * stream), spatial(-1j * kx * stream)

    def rate(_, state):
        w_hat = np.fft.rfft2(state.reshape(shape))
        u, v = velocity(w_hat)
        advected = u * spatial(1j * kx * w_hat) + v * spatial(1j * ky * w_hat)
        change = (
            -np.fft.rfft2(advected) * lower - NS_VISCOSITY * square * w_hat
        )
        return spatial(change).ravel()

    vorticity = _initial_vorticity(rng, x, modes)
    u, v = velocity(np.fft.rfft2(vorticity))
    vorticity /= max(np.abs(u).max(), np.abs(v).max())
    solution = solve_ivp(
        rate,
        (0, duration),
        vorticity.ravel(),
        t_eval=t,
        method="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )
    if solution.status != 0:
        raise RuntimeError(f"Integration failed: {solution.message}")
    w_hat = np.fft.rfft2(solution.y.T.reshape(times, *shape))
    u, v = velocity(w_hat)
    pairs = kx**2 * np.fft.rfft2(u * u) + 2 * kx * ky * np.fft.rfft2(u * v)
    pairs += ky**2 * np.fft.rfft2(v * v)
    clean = {"u0": u, "u1": v, "v": spatial(-pairs * inverse)}
    for name, values in clean.items():
        for axis in (1, 2):
            check_resolution(name, values, axis)
    noise = peak_noise(clean, (U2, ("v",)), config.noise_fraction)
    period = 2 * np.pi
    return Sample(
        axes=(t, x, x),
        periods=(None, period, period),
        fields=add_noise(clean, noise, rng),
        noise=noise,
        known={},
        recipe=NS_RECIPE,
        windows=(tiling(t, 8), tiling(x, 4, period), tiling(x, 4, period)),
        power=window_power(NS_RECIPE, config.window_power),
    )


# Lab 2: velocity in the wake of a model turbine (DataverseNO, doi:10.18710/
# SX0ZQT, CC0), 86 consecutive frames at 500 Hz on a 53 x 33 x 33 grid with
# step 1.60075 mm; flow along x, U = 0.4 m/s, nu = 9e-7 m^2/s. Scales:
# length = grid step, velocity U, time = step / U. A real measurement: no
# noise is added, and the intervention uses 1 % of the peak velocity since
# the measurement error is not published. Base samples: five disjoint time
# blocks of 17 steps, each with four tilings of windows (the second to the
# fourth shifted by half a window along x, y or z); tilings of one block
# share data, so the block is the group of the split.
TURBINE_FILE = "turbine/measurement_crop.npz"
TURBINE_U, TURBINE_STEP, TURBINE_NU = 0.4, 1.60075e-3, 9e-7
TURBINE_WEIGHTS = {
    "u_t <- u*u_x": -1.0,
    "u_t <- u_xx": TURBINE_NU / (TURBINE_U * TURBINE_STEP),
}
TURBINE_RECIPE = curled(momentum_recipe(U3, 3, pressure=False))
TURBINE_BLOCK, TURBINE_BLOCKS, TURBINE_WINDOWS = 17, 5, (4, 3, 3)


def turbine(base, config, rng=None):
    """Base sample ``base``: time block base // 4, tiling base % 4.

    The measurement gets no added noise, so no random stream is used.
    """
    block, shifted = divmod(base, 4)
    data = load(TURBINE_FILE)
    frames = slice(block * TURBINE_BLOCK, (block + 1) * TURBINE_BLOCK + 1)
    time_scale = TURBINE_STEP / TURBINE_U
    t = uniform_axis(data["times"], "times", 1e-6)[frames] / time_scale
    space = [
        uniform_axis(data[name], name, 1e-6) / TURBINE_STEP for name in "xyz"
    ]
    windows = [tiling(t, 1)]
    for axis, (points, count) in enumerate(zip(space, TURBINE_WINDOWS), 1):
        if axis == shifted:
            half = (points[-1] - points[0]) / (2 * count)
            windows.append(tiling(points, count - 1, margin=half))
        else:
            windows.append(tiling(points, count))
    velocity = data["velocity"][frames] / TURBINE_U
    fields = {name: velocity[..., i] for i, name in enumerate(U3)}
    return Sample(
        axes=(t, *space),
        periods=(None,) * 4,
        fields=fields,
        noise=peak_noise(fields, (U3,), config.noise_fraction),
        known={},
        recipe=TURBINE_RECIPE,
        windows=tuple(windows),
        power=window_power(TURBINE_RECIPE, config.window_power),
    )


# Lab 11: compressible Euler gas, The Well euler_multi_quadrants_openBC
# (CC-BY-4.0), seven frames of one trajectory averaged from 512 x 512 to
# 64 x 64 cells by the lab; frames 2 to 6 have a uniform step (0.03).
# Momentum as u, pressure as v, density as a known field; the momentum
# equation m_t = -div(m m / rho) - grad(p). Scales: length and time 1 / 10
# (fields are of order one already). Base samples: the left and the right
# half of the square (the groups of the split), eight noise realisations
# each.
EULER_FILE = "euler/well_sample.npz"
EULER_WEIGHTS = {"u_t <- u*u_x": -1.0, "u_t <- v_x": -1.0}
EULER_RECIPE = momentum_recipe(U2, 2, divisor="rho")
EULER_SCALE, EULER_REALISATIONS = 10.0, 8


def euler(base, config, rng):
    """Base sample ``base``: half base // 8 of the square, fresh noise."""
    half = base // EULER_REALISATIONS
    data = load(EULER_FILE)
    frames = slice(2, 7)
    t = uniform_axis(data["time"][frames], "time", 1e-6) * EULER_SCALE
    x = uniform_axis(data["x"], "x", 1e-4) * EULER_SCALE
    y = uniform_axis(data["y"], "y", 1e-4) * EULER_SCALE
    cells = slice(32 * half, 32 * half + 32)  # along x, the first axis
    conserved = data["conserved"][frames, cells]
    clean = {
        "u0": conserved[..., 1],
        "u1": conserved[..., 2],
        "v": data["pressure"][frames, cells],
    }
    noise = peak_noise(clean, (U2, ("v",)), config.noise_fraction)
    return Sample(
        axes=(t, x[cells], y),
        periods=(None,) * 3,
        fields=add_noise(clean, noise, rng),
        noise=noise,
        known={"rho": conserved[..., 0]},
        recipe=EULER_RECIPE,
        windows=(tiling(t, 1), tiling(x[cells], 4), tiling(y, 8)),
        power=window_power(EULER_RECIPE, config.window_power),
    )

"""Lab 10: acoustic scattering in a maze, a published simulation.

The Well, acoustic_scattering_maze (CC-BY-4.0): seven pressure trajectories
of 101 frames on a 256 x 256 grid of [-1, 1]^2, with walls (density
1e6 + 3) in a fluid (density 3, c^2 = 4/3). Inside the fluid
p_tt = c^2 Laplace(p); the walls break this equation, so only windows that
lie entirely in the fluid are used. Only p is measured: v is p_t and only
the child v exists. Scales: length and time 1/32 (c is unchanged), p
divided by its peak. Base samples: four time windows of 25 steps of every
trajectory, each with fresh measurement noise.
"""

from functools import lru_cache

import numpy as np

from .labdata import load, uniform_axis
from .operators import second_order_recipe
from .sample import Sample, add_noise, peak_noise
from .weakform import sliding, tiling, window_power

MAZE_FILES = tuple(
    f"maze/well_{name}.npz"
    for name in (
        "train_0",
        "valid_0",
        "valid_1",
        "valid_2",
        "test_0",
        "test_1",
        "test_2",
    )
)
FLUID_DENSITY, SOUND_SQUARE = 3.0, 4 / 3
MAZE_WEIGHTS = {"v_t <- u_xx": SOUND_SQUARE}
MAZE_RECIPE = second_order_recipe("u", 2)
BOX, TIME_WINDOWS, STEPS, SCALE = 16, 4, 25, 32.0


@lru_cache(maxsize=len(MAZE_FILES))
def fluid_boxes(name, width=BOX):
    """Starts (i, j) of boxes of width + 1 points that lie in the fluid.

    Boxes are taken greedily, row by row; two boxes may share a border
    line, where every test function vanishes, but no inner point, so the
    rows of different boxes use disjoint data.
    """
    data = load(name)
    fluid = data["rho"] == FLUID_DENSITY
    if not np.allclose(data["c"][fluid] ** 2, SOUND_SQUARE, rtol=1e-5):
        raise ValueError(f"{name}: the fluid does not have c^2 = 4/3")
    size = fluid.shape[0] - width
    used = np.zeros(fluid.shape, dtype=bool)
    starts = np.zeros((size, size), dtype=bool)
    for i in range(size):
        for j in range(size):
            inner = (slice(i + 1, i + width), slice(j + 1, j + width))
            box = fluid[i : i + width + 1, j : j + width + 1]
            if box.all() and not used[inner].any():
                used[inner] = True
                starts[i, j] = True
    starts.setflags(write=False)
    return starts


def maze(base, config, rng):
    """Base sample ``base``: trajectory base // 4, time window base % 4."""
    trajectory, window = divmod(base, TIME_WINDOWS)
    name = MAZE_FILES[trajectory]
    data = load(name)
    frames = slice(STEPS * window, STEPS * (window + 1) + 1)
    t = uniform_axis(data["t"], "t", 1e-3)[frames] * SCALE
    side = data["p"].shape[1]
    x = (-1 + (np.arange(side) + 0.5) * 2 / side) * SCALE
    pressure = data["p"][frames].astype(float)
    clean = {"u": pressure / np.abs(pressure).max()}
    noise = peak_noise(clean, (("u",),), config.noise_fraction)
    return Sample(
        axes=(t, x, x),
        periods=(None, None, None),
        fields=add_noise(clean, noise, rng),
        noise=noise,
        known={},
        recipe=MAZE_RECIPE,
        windows=(tiling(t, 1), sliding(x, BOX), sliding(x, BOX)),
        power=window_power(MAZE_RECIPE, config.window_power),
        allowed=fluid_boxes(name)[None],
    )

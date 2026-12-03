"""A sample on a grid of any dimension, its noise and the intervention.

A sample holds measured fields on a uniform grid (axis t, then 0 to 3
coordinates), exact known fields (an input f, a density), the known noise
of every measured field, the recipe of its equations and the windows of its
test functions. Vector fields are stored by component (u0, u1, u2).
"""

from dataclasses import dataclass, replace

import numpy as np

from emlab.intervention import conditional_noise

from .weakform import check_recipe

# A step may differ from the first one by this share: the weak form
# integrates with constant cells, so an uneven grid would bias every row.
UNIFORM_TOLERANCE = 1e-9


def is_uniform(points, tolerance=UNIFORM_TOLERANCE):
    steps = np.diff(points)
    return len(points) > 1 and np.allclose(steps, steps[0], rtol=tolerance)


@dataclass(frozen=True)
class Sample:
    """Measured fields on a grid with the recipe of their equations.

    ``periods`` holds one entry per axis: the period of a periodic
    coordinate, None for t and for bounded coordinates. ``windows`` places
    the test functions along every axis; ``allowed`` (if given) keeps a
    subset of the windows, e.g. those that lie entirely in the fluid.
    """

    axes: tuple
    periods: tuple
    fields: dict
    noise: dict
    known: dict
    recipe: dict
    windows: tuple
    power: int
    allowed: np.ndarray | None = None

    def __post_init__(self):
        dims = len(self.axes)
        if not 1 <= dims <= 4 or self.periods[0] is not None:
            raise ValueError("Axes are t and up to three coordinates")
        if len(self.periods) != dims or len(self.windows) != dims:
            raise ValueError("Give a period and windows for every axis")
        if not all(is_uniform(points) for points in self.axes):
            raise ValueError("Every axis must be a uniform grid")
        for name, values in {**self.fields, **self.known}.items():
            if values.shape != self.shape:
                raise ValueError(f"{name} has shape {values.shape}")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} contains non-finite values")
        if set(self.noise) != set(self.fields):
            raise ValueError("Give the noise of every measured field")
        if any(not value >= 0 for value in self.noise.values()):
            raise ValueError("Noise standard deviations cannot be negative")
        counts = tuple(len(windows.centres) for windows in self.windows)
        if self.allowed is not None and self.allowed.shape != counts:
            raise ValueError(f"allowed must have the shape {counts}")
        for axis, (points, period, windows) in enumerate(
            zip(self.axes, self.periods, self.windows)
        ):
            # Integration by parts leaves no boundary term only inside the
            # axis. A periodic axis spans one period from its first point;
            # the rows do not wrap offsets, so no window may cross it.
            end = points[-1] if period is None else points[0] + period
            slack = UNIFORM_TOLERANCE * (end - points[0])
            low = windows.centres - windows.half
            high = windows.centres + windows.half
            if low.min() < points[0] - slack or high.max() > end + slack:
                raise ValueError(f"A window of axis {axis} is beyond its axis")
        check_recipe(self.recipe, {*self.fields, *self.known}, dims)

    @property
    def shape(self):
        return tuple(len(points) for points in self.axes)

    def quantity(self, factors, divisor=None):
        """Pointwise product of the named fields, divided by ``divisor``."""
        columns = {**self.fields, **self.known}
        values = columns[factors[0]]
        for name in factors[1:]:
            values = values * columns[name]
        if divisor is not None:
            values = values / self.known[divisor]
        return values


def peak_noise(fields, groups, fraction):
    """Noise sd of every component: ``fraction`` of the peak of its field.

    ``groups`` lists the components of every physical field; components of
    a vector field share its peak, as one instrument measures them all.
    """
    noise = {}
    for names in groups:
        level = fraction * max(float(np.abs(fields[n]).max()) for n in names)
        noise.update({name: level for name in names})
    return noise


def add_noise(fields, noise, rng):
    """Fields plus independent normal errors with the given sd."""
    return {
        name: fields[name] + level * rng.standard_normal(fields[name].shape)
        for name, level in noise.items()
    }


def standard_noise(sample, rng):
    """Standard normal draws for every measured field of the sample."""
    return {
        name: rng.standard_normal(sample.fields[name].shape)
        for name in sample.noise
    }


def intervene(sample, alpha, noise):
    """Add alpha * (known noise) * Z to every measured field.

    The laboratory 2 intervention, applied to each field; the known noise
    of the result grows to sqrt(1 + alpha^2) times the old one. Known
    fields stay exact.
    """
    changed = {
        name: conditional_noise(
            sample.fields[name], sample.noise[name], alpha, noise[name]
        )
        for name in sample.noise
    }
    scaled = {
        name: value * float(np.hypot(1.0, alpha))
        for name, value in sample.noise.items()
    }
    return replace(sample, fields=changed, noise=scaled)

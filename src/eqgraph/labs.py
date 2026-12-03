"""The laboratory 1 projects in the collection, next to the synthetic ones.

Nine samples of eight labs inside the library: topics 1, 2, 4, 6, 8, 9
(membrane and heat), 10 and 11. A model gives its base samples, its true
graph with the weights expected in the units of its samples, and the size
of a group: consecutive base samples that share data (tilings of one time
block, noise realisations of one field) go to the same part of the split.

Lab 7 (elasticity) is the sample outside the library: its model is not in
the library, so it has no true graph and belongs to no part of the split.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import lab_elastic, lab_flows, lab_generated, lab_maze
from .library import EDGE_NAMES, mask_of


@dataclass(frozen=True)
class LabModel:
    """How to build the base samples of one lab project."""

    name: str
    topic: int
    kind: str  # "generated", "published" or "measured"
    # True edge -> expected weight in the units of the samples; None for a
    # sample outside the library, which has no true graph (not the empty
    # graph: the empty graph is a model, "no truth" is the lack of one).
    weights: dict | None
    bases: int
    make: Callable  # (base, config, rng) -> Sample
    per_group: int = 1

    @property
    def truth(self):
        return None if self.weights is None else mask_of(self.weights)

    @property
    def expected(self):
        """Expected weights on all candidate edges, zero for absent ones."""
        if self.weights is None:
            return None
        return np.array([self.weights.get(name, 0.0) for name in EDGE_NAMES])


def lab_models(config):
    """The lab models with ``config.lab_base_samples`` base samples each;
    data sets that give fewer keep all they give."""
    count = config.lab_base_samples
    flows, generated = lab_flows, lab_generated
    return (
        LabModel(
            "lab01-navier-stokes",
            1,
            "generated",
            flows.NS_WEIGHTS,
            count,
            flows.navier_stokes,
        ),
        LabModel(
            "lab02-turbine",
            2,
            "measured",
            flows.TURBINE_WEIGHTS,
            min(count, 4 * flows.TURBINE_BLOCKS),
            flows.turbine,
            per_group=4,
        ),
        LabModel(
            "lab04-maxwell",
            4,
            "generated",
            generated.MAXWELL_WEIGHTS,
            count,
            generated.maxwell,
        ),
        LabModel(
            "lab06-rlc",
            6,
            "generated",
            generated.RLC_WEIGHTS,
            count,
            generated.rlc,
        ),
        LabModel(
            "lab08-wave",
            8,
            "generated",
            generated.WAVE_WEIGHTS,
            count,
            generated.wave,
        ),
        LabModel(
            "lab09-membrane",
            9,
            "generated",
            generated.MEMBRANE_WEIGHTS,
            count,
            generated.membrane,
        ),
        LabModel(
            "lab09-heat",
            9,
            "generated",
            generated.HEAT_WEIGHTS,
            count,
            generated.heat,
        ),
        LabModel(
            "lab10-maze",
            10,
            "published",
            lab_maze.MAZE_WEIGHTS,
            min(count, len(lab_maze.MAZE_FILES) * lab_maze.TIME_WINDOWS),
            lab_maze.maze,
        ),
        LabModel(
            "lab11-euler",
            11,
            "published",
            flows.EULER_WEIGHTS,
            min(count, 2 * flows.EULER_REALISATIONS),
            flows.euler,
            per_group=flows.EULER_REALISATIONS,
        ),
    )


def outside_models(config):
    """Models outside the library: one record of lab 7, one base sample."""
    return (
        LabModel(
            "lab07-elasticity",
            7,
            "measured",
            None,
            1,
            lab_elastic.elastic,
        ),
    )

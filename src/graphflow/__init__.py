"""Discrete flow matching that forecasts a graph from a condition vector.

A graph is a boolean vector z over K candidate edges; a sample has a
condition c and a distribution over target graphs z_1. The mixture path
joins a source graph z_0 (full, empty or random) and z_1: every edge of z_t
is taken from z_1 with probability t and from z_0 otherwise. A network
learns p(z_1^k = 1 | z_t, t, c) by cross-entropy, whose minimiser is the
posterior. Sampling makes N Euler steps of the jump process with velocity
u_t^k(x | z) = (p(z_1^k = x | z) - [z^k = x]) / (1 - t): at step n every
available edge is redrawn from the posterior with probability 1 / (N - n).
The N + 1 graphs of a chain are the sequence of forecast graphs.

References: Gat et al., "Discrete Flow Matching", NeurIPS 2024,
arXiv:2407.15595; Campbell et al., "Generative Flows on Discrete
State-Spaces", ICML 2024, arXiv:2402.04997.
"""

from .data import Dataset, all_graphs, graph_frequencies, total_variation
from .model import EdgeDenoiser, IdealDenoiser
from .path import (
    SOURCES,
    draw_path,
    draw_source,
    draw_targets,
    edge_posterior,
    path_distribution,
)
from .sample import (
    Trajectories,
    euler_distributions,
    euler_matrix,
    euler_schedule,
    most_frequent_graph,
    sample_trajectories,
)
from .train import (
    TrainingResult,
    TrainingSettings,
    denoising_loss,
    train_denoiser,
)

__all__ = [
    "SOURCES",
    "Dataset",
    "EdgeDenoiser",
    "IdealDenoiser",
    "Trajectories",
    "TrainingResult",
    "TrainingSettings",
    "all_graphs",
    "denoising_loss",
    "draw_path",
    "draw_source",
    "draw_targets",
    "edge_posterior",
    "euler_distributions",
    "euler_matrix",
    "euler_schedule",
    "graph_frequencies",
    "most_frequent_graph",
    "path_distribution",
    "sample_trajectories",
    "total_variation",
    "train_denoiser",
]

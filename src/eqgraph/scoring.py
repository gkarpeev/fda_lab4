"""Objective of a graph for one sample: accuracy, complexity and stability.

    J(G) = chi2(G) / 2 + ln(m) / 2 * (|G| + lambda * sum over e in G of u_e)

as in laboratory 3, summed over the children u_t and v_t that the sample
has; m is the number of rows of the child. Each child has its own
regression, so every term splits over the children and the subgraph of a
child is fitted, bootstrapped and cached on its own.

chi2 = RSS / s^2 with s^2 the residual variance of the largest available
graph of the child, the classical estimate of the noise from the full model
(Mallows' Cp). The windows do not overlap, so the rows are independent and
s^2 estimates the noise variance of a row when the true edges are present.
"""

from dataclasses import dataclass

import numpy as np

from emlab.lab3_scoring import Loss

from . import regression
from .library import CHILDREN, child_edges, describe
from .regression import fit, residual_bootstrap, residual_sum
from .sample import intervene, standard_noise
from .weakform import recipe_edges, rows

# Each child has six candidate terms; the target takes the next slot.
TARGET = len(child_edges("u"))


@dataclass(frozen=True)
class Features:
    """What the meta-model sees of a sample.

    ``cosines[c]`` is the cosine matrix of the six term columns of child c
    and its target (slot ``TARGET``); slots of absent terms are zero. With
    ``signal[c] = y'y / s^2`` they give chi2 of every subgraph
    (``chi2_from_features``). ``instability`` holds u_e in the largest
    available graph.
    """

    cosines: np.ndarray
    signal: np.ndarray
    available: np.ndarray
    instability: np.ndarray


class SampleScorer:
    """Evaluate the graphs of one sample; results are cached by subgraph.

    Bootstrap indices and intervention noise are drawn once from ``rng``
    and reused for every graph, so J is a deterministic function of the
    graph, which Metropolis-Hastings requires.
    """

    def __init__(self, sample, config, rng):
        self.config = config
        self.available = recipe_edges(sample.recipe)
        self.rows = rows(sample)
        self.counts = {child: part.count for child, part in self.rows.items()}
        self.edge_price = {
            child: 0.5 * np.log(count) for child, count in self.counts.items()
        }
        # Children with equal numbers of rows share the resampling indices.
        # In 1-D both children have one row per window, so a draw resamples
        # windows.
        self.indices = {
            count: rng.integers(
                0, count, size=(config.bootstrap_replicates, count)
            )
            for count in sorted(set(self.counts.values()))
        }
        self.moved = [
            rows(
                intervene(
                    sample,
                    config.intervention_alpha,
                    standard_noise(sample, rng),
                )
            )
            for _ in range(config.intervention_repeats)
        ]
        self.variance = {}
        for child, part in self.rows.items():
            free = part.count - part.X.shape[1]
            self.variance[child] = residual_sum(part.X, part.y) / free
            if not self.variance[child] > 0:
                raise ValueError(
                    f"No residual noise in {child}_t: cannot scale chi2"
                )
        self._fits = {}
        self._instability = {}

    def _split(self, mask):
        """Edges of each child present in the graph, as tuples of indices."""
        mask = np.asarray(mask, dtype=bool)
        if np.any(mask & ~self.available):
            missing = describe(mask & ~self.available)
            raise ValueError(
                f"Edges {missing} are not available in this sample"
            )
        return {
            child: tuple(e for e in child_edges(child) if mask[e])
            for child in self.rows
        }

    @staticmethod
    def _design(part, present):
        columns = [part.edges.index(edge) for edge in present]
        return part.X[:, columns], part.y

    def _child_fit(self, child, present):
        key = (child, present)
        if key not in self._fits:
            X, y = self._design(self.rows[child], present)
            weights = fit(X, y) if present else np.zeros(0)
            residual = y - X @ weights
            chi2 = float(residual @ residual) / self.variance[child]
            self._fits[key] = (weights, chi2)
        return self._fits[key]

    def _child_instability(self, child, present):
        key = (child, present)
        if key not in self._instability:
            X, y = self._design(self.rows[child], present)
            indices = self.indices[self.counts[child]]
            baseline = residual_bootstrap(X, y, indices)
            moved = [
                residual_bootstrap(
                    *self._design(part[child], present), indices
                )
                for part in self.moved
            ]
            self._instability[key] = regression.instability(baseline, moved)
        return self._instability[key]

    def fit(self, mask):
        """Weights of the graph on all candidate edges, zero for absent."""
        weights = np.zeros(len(self.available))
        for child, present in self._split(mask).items():
            weights[list(present)] = self._child_fit(child, present)[0]
        return weights

    def chi2(self, mask):
        return sum(
            self._child_fit(child, present)[1]
            for child, present in self._split(mask).items()
        )

    def instability(self, mask):
        """u_e of the present edges inside the graph, zero for absent."""
        values = np.zeros(len(self.available))
        for child, present in self._split(mask).items():
            if present:
                values[list(present)] = self._child_instability(child, present)
        return values

    def parts(self, mask, weight=None):
        """Accuracy, complexity and stability of a graph, in nats.

        With ``weight == 0`` no intervention is evaluated at all.
        """
        weight = self.config.stability_weight if weight is None else weight
        split = self._split(mask)
        complexity = sum(
            self.edge_price[child] * len(present)
            for child, present in split.items()
        )
        stability = 0.0
        if weight > 0:
            unstable = self.instability(mask)
            stability = weight * sum(
                self.edge_price[child] * unstable[list(present)].sum()
                for child, present in split.items()
            )
        return Loss(
            accuracy=0.5 * self.chi2(mask),
            complexity=complexity,
            stability=stability,
        )

    def loss(self, weight=None):
        """Loss function of the sampler for a given stability weight."""
        return lambda mask: self.parts(mask, weight).total

    def informed_weights(self, mask):
        """Laboratory 3 proposal: unstable present edges are offered for
        deletion more often; absent edges keep the unit weight."""
        weights = np.ones(len(self.available))
        present = np.asarray(mask, dtype=bool)
        unstable = self.instability(mask)
        weights[present] = self.config.proposal_floor + unstable[present]
        return weights

    def features(self):
        """Sufficient statistics of chi2 for every subgraph, plus u_e."""
        size = TARGET + 1
        cosines = np.zeros((len(CHILDREN), size, size))
        signal = np.zeros(len(CHILDREN))
        for index, child in enumerate(CHILDREN):
            if child not in self.rows:
                continue
            part = self.rows[child]
            columns = np.column_stack([part.X, part.y])
            norms = np.linalg.norm(columns, axis=0)
            if not np.all(norms > 0):
                raise ValueError(f"A column of {child}_t is identically zero")
            unit = columns / norms
            slots = [child_edges(child).index(e) for e in part.edges]
            slots.append(TARGET)
            cosines[index][np.ix_(slots, slots)] = unit.T @ unit
            signal[index] = part.y @ part.y / self.variance[child]
        return Features(
            cosines=cosines,
            signal=signal,
            available=self.available.copy(),
            instability=self.instability(self.available),
        )


def chi2_from_features(features, mask):
    """chi2 of a graph from the features alone.

    For unit columns, RSS / y'y = 1 - c' C^-1 c, where C holds the cosines
    between the present terms and c their cosines with the target.
    """
    mask = np.asarray(mask, dtype=bool)
    if np.any(mask & ~features.available):
        raise ValueError("The graph uses edges that the sample does not have")
    total = 0.0
    for index, child in enumerate(CHILDREN):
        slots = [slot for slot, e in enumerate(child_edges(child)) if mask[e]]
        matrix = features.cosines[index]
        target = matrix[slots, TARGET]
        explained = (
            target @ np.linalg.solve(matrix[np.ix_(slots, slots)], target)
            if slots
            else 0.0
        )
        total += features.signal[index] * (1.0 - explained)
    return total

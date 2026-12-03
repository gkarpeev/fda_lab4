"""What the flow network sees of a sample and what it learns to forecast.

The condition vector is built only from the features that the collection
stores for every sample (scoring.Features and the row counts); the mask of
available edges goes to graphflow separately. The targets mix the true
graph with the draws of the laboratory 3 sampler.
"""

import numpy as np

from graphflow import Dataset

from .library import CHILDREN, EDGES
from .scoring import TARGET, Features, chi2_from_features

# The strict upper triangle of a child's 7 x 7 cosine matrix (six terms and
# the target): its diagonal is 1 for a present column and 0 for an absent
# slot, which the mask of available edges already says.
UPPER = np.triu_indices(TARGET + 1, k=1)


def _log_or_zero(values, log):
    """log of positive values; zero marks a child that the sample lacks."""
    values = np.asarray(values, dtype=float)
    return log(values, out=np.zeros_like(values), where=values > 0)


def removal_gains(arrays):
    """g_e = [chi2(A minus e) - chi2(A)] / (ln(m) / 2) for the largest
    available graph A and every available edge e; m is the row count of the
    child of e, ln(m) / 2 the price of one edge in J. Zero for an
    unavailable edge. Only the stored features are used."""
    gains = np.zeros(arrays["available"].shape)
    for row, available in enumerate(arrays["available"]):
        features = Features(
            cosines=arrays["cosines"][row],
            signal=arrays["signal"][row],
            available=available,
            instability=arrays["instability"][row],
        )
        full = chi2_from_features(features, available)
        for edge in np.flatnonzero(available):
            smaller = available.copy()
            smaller[edge] = False
            rows = arrays["rows"][row, CHILDREN.index(EDGES[edge].child)]
            gain = chi2_from_features(features, smaller) - full
            gains[row, edge] = gain / (0.5 * np.log(rows))
    return gains


def condition_vectors(arrays, removal=False):
    """Condition vector of every sample of the collection arrays.

    An absent column, a child that the sample lacks and an unavailable
    edge give zeros. With ``removal`` the vector ends with log10(1 + g_e)
    of ``removal_gains``: the logarithm keeps the scale of edges near their
    price, where the choice is made, while raw gains of true edges reach
    10^6.
    """
    cosines = arrays["cosines"]
    blocks = [
        cosines[:, index][:, UPPER[0], UPPER[1]]
        for index in range(len(CHILDREN))
    ]
    blocks.append(_log_or_zero(arrays["signal"], np.log10))
    blocks.append(arrays["instability"])
    blocks.append(_log_or_zero(arrays["rows"], np.log))
    if removal:
        blocks.append(np.log10(1.0 + removal_gains(arrays)))
    return np.column_stack(blocks)


def training_targets(truth, draws, beta):
    """Candidate graphs (n, 1 + D, K) and their weights (n, 1 + D).

    The true graph has weight beta (see Configuration) and each of the
    D sampler draws (1 - beta) / D: beta = 1 learns the true structure,
    beta = 0 the laboratory 3 posterior pi(G) ~ exp(-J).
    """
    if not 0 <= beta <= 1:
        raise ValueError(f"beta must lie in [0, 1], got {beta}")
    count = draws.shape[1]
    targets = np.concatenate([truth[:, None, :], draws], axis=1)
    weights = np.full(targets.shape[:2], (1.0 - beta) / count)
    weights[:, 0] = beta
    return targets, weights


def dataset(arrays, conditions, rows, beta):
    """graphflow Dataset of the samples ``rows`` (indices) with targets
    of weight beta on the truth."""
    if not arrays["has_truth"][rows].all():
        raise ValueError(
            "A sample without a true graph (outside the library) cannot be "
            "learned"
        )
    targets, weights = training_targets(
        arrays["truth"][rows], arrays["draws"][rows], beta
    )
    return Dataset(
        conditions[rows], arrays["available"][rows], targets, weights
    )

"""Training targets of a sample: the minimiser of J and draws from pi(G).

The laboratory 3 sampler runs over the edges available in the table from
the full, the empty and a random graph, with the laboratory 3 proposal
(deletions weighted by the instability). A table has at most ten available
edges, so every graph is also enumerated: the exact minimiser of J and the
exact pi(G) ~ exp(-J) check what the chains found.
"""

from dataclasses import dataclass

import numpy as np

from graphmh import (
    Proposal,
    all_masks,
    best_visited,
    gibbs_distribution,
    metropolis_hastings,
    total_variation,
    visit_frequencies,
)


@dataclass(frozen=True)
class Targets:
    """Graphs over all candidate edges (unavailable ones always absent)."""

    minimiser: np.ndarray
    minimiser_without_stability: np.ndarray
    draws: np.ndarray
    sampler_found_minimiser: bool
    total_variation: float


def embed(available, sub):
    """Graph on all candidate edges from a graph on the available ones."""
    mask = np.zeros(len(available), dtype=bool)
    mask[available] = sub
    return tuple(mask.tolist())


def exact_losses(scorer, weight):
    """J of every graph on the available edges, in the order of all_masks."""
    loss = scorer.loss(weight)
    count = int(scorer.available.sum())
    return np.array(
        [loss(embed(scorer.available, sub)) for sub in all_masks(count)]
    )


def lab3_chains(scorer, config, rng):
    """The laboratory 3 sampler: chains from the full, the empty and a
    random graph, with the proposal weighted by the instability.

    ``scorer`` needs ``available``, ``loss`` and ``informed_weights``.
    """
    available = scorer.available
    count = int(available.sum())
    # The chains move over the available edges only; J and the proposal
    # weights are defined on all candidate edges.
    full_loss = scorer.loss(config.stability_weight)

    def loss(sub):
        return full_loss(embed(available, sub))

    def flip_weights(sub):
        return scorer.informed_weights(embed(available, sub))[available]

    proposal = Proposal(
        flip_weights=flip_weights, swap_probability=config.swap_probability
    )
    starts = (
        (True,) * count,
        (False,) * count,
        tuple(bool(value) for value in rng.integers(0, 2, count)),
    )
    return [
        metropolis_hastings(loss, proposal, start, config.steps, rng)
        for start in starts
    ]


def sample_targets(scorer, config, rng):
    """Run three chains, keep thinned draws, compare with enumeration."""
    available = scorer.available
    masks = all_masks(int(available.sum()))
    losses = exact_losses(scorer, config.stability_weight)
    minimiser = masks[int(np.argmin(losses))]
    without = masks[int(np.argmin(exact_losses(scorer, 0.0)))]
    chains = lab3_chains(scorer, config, rng)
    best, _ = best_visited(chains)
    draws = np.concatenate(
        [chain.states[config.burn_in + 1 :: config.thin] for chain in chains]
    )
    return Targets(
        minimiser=np.array(embed(available, minimiser)),
        minimiser_without_stability=np.array(embed(available, without)),
        draws=np.array([embed(available, draw) for draw in draws]),
        sampler_found_minimiser=best == minimiser,
        total_variation=total_variation(
            visit_frequencies(draws), gibbs_distribution(losses)
        ),
    )

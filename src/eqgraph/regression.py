"""Linear least squares, residual bootstrap and the stability of an edge.

The rules are those of laboratories 2 and 3; only the arithmetic is new.
Laboratory 2 refits every bootstrap resample with an iterative optimiser.
For a linear model the refit is a projection, so the B estimates come from
one matrix product; tests compare both on a common regression.
"""

import numpy as np

from emlab.intervention import marginal_w1


def fit(X, y):
    """Least squares weights; dependent columns are an error, not a guess."""
    weights, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        raise ValueError(
            f"Columns are linearly dependent (rank {rank} < {X.shape[1]})"
        )
    return weights


def residual_sum(X, y):
    """Residual sum of squares of the least squares fit."""
    residual = y - X @ fit(X, y)
    return float(residual @ residual)


def residual_bootstrap(X, y, indices):
    """Laboratory 2 residual bootstrap of a linear regression.

    Centred residuals are resampled by the rows of ``indices`` and added to
    the fitted values; each resample is refitted. Since pinv(X) X = I, the
    refit equals the fitted weights plus pinv(X) applied to the resampled
    residuals. Returns the B x k draws.
    """
    weights = fit(X, y)
    residual = y - X @ weights
    residual -= residual.mean()
    return weights + residual[indices] @ np.linalg.pinv(X).T


def stability_ratio(baseline, moved):
    """rho_e = mean over realisations of W1(P_e, P'_e) / W1(P_e, delta_0).

    ``baseline`` holds the bootstrap draws before the intervention and
    ``moved`` one array of draws per noise realisation. The denominator,
    the mean absolute value of the draws, is the distance to the value that
    removes the edge (zero); the ratio is "the share of the way to deletion"
    that the intervention travels, as in laboratory 3.
    """
    shift = np.mean([marginal_w1(baseline, draws)[0] for draws in moved], 0)
    removal = np.abs(baseline).mean(axis=0)
    return np.divide(
        shift, removal, out=np.full_like(shift, np.inf), where=removal > 0
    )


def instability(baseline, moved):
    """u_e = min(1, rho_e); a parameter that never moves counts as unstable.

    Laboratory 3 also declared unstable a parameter stuck to a bound; the
    weights here have no bounds, so only a zero spread remains to check.
    """
    identified = baseline.std(axis=0) > 0
    ratio = stability_ratio(baseline, moved)
    return np.where(identified, np.minimum(ratio, 1.0), 1.0)

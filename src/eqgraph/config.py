"""Settings of laboratory 4: data, weak form, objective, sampler, splits."""

from dataclasses import dataclass

from emlab.lab3_config import DEFAULT_CONFIG as LAB3


@dataclass(frozen=True)
class Lab4Config:
    """One place for every number of the collection and its scoring."""

    seed: int = 20261202
    # Data: known measurement noise as a share of the field peak (laboratory
    # 3 used 1 %), grids, and the number of Fourier modes of initial fields.
    noise_fraction: float = 0.01
    space_points: int = 256
    time_points: int = 257
    time_points_without_x: int = 2049
    modes: int = 6
    # Weak form: windows tile the table; phi(s) = (1 - s^2)^p.
    time_windows: int = 16
    space_windows: int = 8
    time_windows_without_x: int = 64
    window_power: int = 4
    # Objective and intervention exactly as in laboratory 3.
    bootstrap_replicates: int = LAB3.bootstrap_replicates
    intervention_alpha: float = LAB3.intervention_alpha
    intervention_repeats: int = LAB3.intervention_repeats
    stability_weight: float = LAB3.stability_weight
    # Sampler: the laboratory 3 proposal; three starts (full, empty, random).
    proposal_floor: float = LAB3.proposal_floor
    swap_probability: float = LAB3.swap_probability
    steps: int = 1000
    burn_in: int = 100
    thin: int = 10
    # Collection: base samples per synthetic equation and per generated lab
    # project, intervention levels of their copies, shares of train /
    # validation / test.
    base_samples: int = 60
    lab_base_samples: int = 60
    copy_levels: tuple[float, ...] = (1.0, 2.0, 4.0)
    split: tuple[float, float, float] = (0.7, 0.15, 0.15)
    # A model with fewer groups trains on its validation share: with the
    # shares above it could spare one group at most, and the other models
    # validate the network anyway.
    validation_groups: int = 7

    def __post_init__(self):
        if not 0 < self.noise_fraction < 1:
            raise ValueError("The noise must be a share of the peak in (0, 1)")
        if self.bootstrap_replicates < 2 or self.intervention_repeats < 1:
            raise ValueError("Use at least two bootstrap draws and one repeat")
        if self.intervention_alpha <= 0 or min(self.copy_levels) <= 0:
            raise ValueError("An intervention must add noise")
        if not 0 <= self.burn_in < self.steps or self.thin < 1:
            raise ValueError("Burn-in must be shorter than the chain")
        if abs(sum(self.split) - 1) > 1e-12 or min(self.split) <= 0:
            raise ValueError("Split shares must be positive and sum to one")


DEFAULT_CONFIG = Lab4Config()

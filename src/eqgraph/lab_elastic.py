"""Lab 7: uniaxial tension of a silicone, a sample outside the library.

Soft Robotics Materials Database (ODbL-1.0): a pull-to-failure test of
Ecoflex 00-30 at a constant crosshead speed (450 mm/min on a 33 mm
specimen). As in the lab, the stretch is 1 + engineering strain and the
nominal stress is the engineering stress; the time column of the file
breaks after 40.9 s (40.10, 40.11, ... follow), so the time is rebuilt from
its first step of 0.1 s; the record is cut at the peak stress (failure
follows) and keeps loaded points only: 705 points, stretch up to 17.07,
stress up to 1.36 MPa, 70.4 s.

The stretch is u and the stress v, with no input. Hyperelasticity relates v
to u; it is not one of the rate equations of the library, so the sample has
no true graph and shows what a method returns outside the library. A real
measurement: no noise is added, and the intervention uses 1 % of the peak
of each field, as for the turbine. Scales: time by the duration of the
record, each field by its peak.
"""

import numpy as np

from .labdata import checked_path
from .sample import peak_noise
from .table import Table, table_sample

ELASTIC_FILE = "elastic/Ecoflex_00-30.csv"
TIME, STRAIN = "Time (s)", "Engineering Strain"
STRESS = "Engineering Stress (MPa)"
# The strain steps of the file differ by 0.75 % at most.
STEP_TOLERANCE = 0.02


def read_test(path=None):
    """Time (s), stretch and nominal stress (MPa) as the lab prepares them."""
    path = checked_path(ELASTIC_FILE) if path is None else path
    lines = path.read_text("utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith(TIME)]
    if len(starts) != 1:
        raise ValueError(f"{path}: expected one table header, found {starts}")
    names = lines[starts[0]].split(";")
    values = np.array(
        [
            [float(item) for item in line.split(";")]
            for line in lines[starts[0] + 1 :]
            if line.strip()
        ]
    )
    time, strain, stress = (
        values[:, names.index(name)] for name in (TIME, STRAIN, STRESS)
    )
    # At a constant crosshead speed equal strain steps mean equal time
    # steps; that is what justifies rebuilding the broken time column.
    steps = np.diff(strain)
    if np.ptp(steps) > STEP_TOLERANCE * steps.mean():
        raise ValueError(f"{path}: the strain step is not constant")
    t = time[0] + (time[1] - time[0]) * np.arange(len(time))
    end = int(np.argmax(stress)) + 1
    t, stretch, stress = t[:end], 1.0 + strain[:end], stress[:end]
    # The lab drops unloaded points; here they would leave holes in the
    # uniform time grid, so they are an error instead.
    if np.any(stretch <= 1.0) or np.any(stress <= 0.0):
        raise ValueError(f"{path}: unloaded points before the peak stress")
    return t, stretch, stress


def elastic(base, config, rng=None):
    """The single record as a table: u = stretch, v = stress.

    No noise is added, so no random stream is used; the noise of the
    sample is the declared 1 % of the peak that the intervention scales.
    """
    t, stretch, stress = read_test()
    fields = {"u": stretch / stretch.max(), "v": stress / stress.max()}
    table = Table(
        t=(t - t[0]) / (t[-1] - t[0]),
        x=None,
        u=fields["u"][:, None],
        v=fields["v"][:, None],
        f=None,
        noise=peak_noise(fields, (("u",), ("v",)), config.noise_fraction),
    )
    return table_sample(table, config)

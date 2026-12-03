"""Raw arrays of other laboratories, checked against data/lab4/manifest.json.

The files are copies of arrays published in the repositories of other
students or in open data sets; the manifest gives the source, the commit or
DOI, the licence and the sha256 of each. Only numpy arrays are read
(allow_pickle=False); no code of those repositories is imported or run.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "lab4"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_path(name, root=DATA):
    """Path of a raw file whose sha256 matches the manifest."""
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    if name not in manifest["files"]:
        raise KeyError(f"{name} is not listed in {root / 'manifest.json'}")
    path = root / "raw" / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; data/lab4/manifest.json says where to get it"
        )
    expected = manifest["files"][name]["sha256"]
    found = sha256(path)
    if found != expected:
        raise ValueError(
            f"{path} differs from the manifest: sha256 {found}, "
            f"expected {expected}"
        )
    return path


@lru_cache(maxsize=2)
def load(name, root=DATA):
    """Arrays of a checked raw file; kept per process, read-only."""
    with np.load(checked_path(name, root), allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    for values in arrays.values():
        values.setflags(write=False)
    return arrays


def uniform_axis(points, name, tolerance):
    """The uniform grid that ``points`` approximate, or an error.

    Stored coordinates carry rounding (float32 times, for example); the
    weak form needs exactly constant cells, so the grid is rebuilt from
    its ends after checking that no point is off by more than
    ``tolerance`` steps.
    """
    points = np.asarray(points, dtype=float)
    grid = np.linspace(points[0], points[-1], len(points))
    step = grid[1] - grid[0]
    error = np.abs(points - grid).max() / step
    if error > tolerance:
        raise ValueError(f"{name} is not uniform: off by {error:.2g} steps")
    return grid

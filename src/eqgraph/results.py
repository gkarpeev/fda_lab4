"""Save and load the collection.

The saved arrays carry a fingerprint of the settings and of the code that
produced them; loading with other settings or code is an error, so a stale
cache is never used by mistake.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy

from .labdata import DATA

OUTPUT_PATH = "results/lab4"
SOURCE_ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "eqgraph",
    "graphmh/sampler.py",
    "emlab/intervention.py",
    "emlab/lab3_scoring.py",
)
# Modules of eqgraph that forecast graphs from a built collection. They do
# not change the collection, so its fingerprint leaves them out; the
# experiment hashes them into its own (archive.py).
EXPERIMENT_MODULES = (
    "archive.py",
    "cost.py",
    "evaluate.py",
    "experiment.py",
    "features.py",
    "forecast.py",
    "inherit.py",
    "report.py",
)
# Modules of eqgraph that only read the saved results to make the figures,
# tables and numbers of the notebook. Neither fingerprint hashes them: they
# cannot change a result (no other module imports them, a test checks it),
# and the claims check compares the notebook with what they give now.
REPORT_MODULES = (
    "approximation.py",
    "facts.py",
    "notation.py",
    "notebook.py",
    "plots.py",
    "show.py",
)


def collection_sources():
    """Source files of the collection, in a fixed order."""
    skipped = EXPERIMENT_MODULES + REPORT_MODULES
    files = []
    for name in SOURCES:
        path = SOURCE_ROOT / name
        if path.is_dir():
            files += [
                file
                for file in sorted(path.glob("*.py"))
                if file.name not in skipped
            ]
        else:
            files.append(path)
    return files


def fingerprint(config):
    """Hash of the settings, library versions, source code and data list."""
    digest = hashlib.sha256()
    settings = {
        "config": asdict(config),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    digest.update(json.dumps(settings, sort_keys=True).encode())
    for file in collection_sources():
        digest.update(file.read_bytes())
    # The manifest holds the sha256 of every raw file the labs read.
    digest.update((DATA / "manifest.json").read_bytes())
    return digest.hexdigest()


def collection_path(root):
    return Path(root) / OUTPUT_PATH / "collection.npz"


def save(root, arrays, config):
    path = collection_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, fingerprint=fingerprint(config), **arrays)
    return path


def is_current(root, config):
    """Is a collection saved with exactly these settings and code?"""
    path = collection_path(root)
    if not path.exists():
        return False
    with np.load(path) as stored:
        return str(stored["fingerprint"]) == fingerprint(config)


def load(root, config):
    """Arrays of the saved collection; an error if they are stale."""
    path = collection_path(root)
    with np.load(path) as stored:
        if str(stored["fingerprint"]) != fingerprint(config):
            raise ValueError(
                f"{path} was built with other settings or code; rebuild it "
                "with scripts/build_lab4_collection.py"
            )
        return {
            name: stored[name]
            for name in stored.files
            if name != "fingerprint"
        }

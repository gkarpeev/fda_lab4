"""The saved experiment: arrays, summary and the main network.

As with the collection (results.py), the saved files carry a fingerprint:
of the collection, the experiment settings, torch and the code of the
experiment, graphflow and the script. Loading stale results is an error.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from graphflow import EdgeDenoiser

from .results import EXPERIMENT_MODULES, OUTPUT_PATH, SOURCE_ROOT, fingerprint

SCRIPT = SOURCE_ROOT.parent / "scripts" / "run_lab4_experiment.py"


def experiment_fingerprint(config, settings):
    """Hash of the collection, the settings, torch and the code."""
    digest = hashlib.sha256(fingerprint(config).encode())
    described = {"settings": asdict(settings), "torch": torch.__version__}
    digest.update(json.dumps(described, sort_keys=True).encode())
    files = [SOURCE_ROOT / "eqgraph" / name for name in EXPERIMENT_MODULES]
    files += sorted((SOURCE_ROOT / "graphflow").glob("*.py")) + [SCRIPT]
    for file in files:
        digest.update(file.read_bytes())
    return digest.hexdigest()


def experiment_path(root, name):
    return Path(root) / OUTPUT_PATH / name


def save_experiment(root, arrays, summary, model, stamp):
    """experiment.npz, experiment_summary.json and main_model.pt."""
    path = experiment_path(root, "experiment.npz")
    np.savez_compressed(path, fingerprint=stamp, **arrays)
    text = json.dumps({"fingerprint": stamp, **summary}, indent=2)
    path.with_name("experiment_summary.json").write_text(
        text, encoding="utf-8"
    )
    torch.save(
        {
            "fingerprint": stamp,
            "state": model.state_dict(),
            "shape": (model.edges, model.condition_size),
            "source": model.source,
        },
        path.with_name("main_model.pt"),
    )


def is_current(root, stamp):
    path = experiment_path(root, "experiment.npz")
    if not path.exists():
        return False
    with np.load(path) as stored:
        return str(stored["fingerprint"]) == stamp


def _check_current(stamp, config, settings, name):
    if str(stamp) != experiment_fingerprint(config, settings):
        raise ValueError(
            f"{OUTPUT_PATH}/{name} was made with other settings or code; "
            "rerun scripts/run_lab4_experiment.py"
        )


def load_experiment(root, config, settings):
    """Arrays of the saved experiment; an error if they are stale."""
    with np.load(experiment_path(root, "experiment.npz")) as stored:
        stamp = stored["fingerprint"]
        _check_current(stamp, config, settings, "experiment.npz")
        return {name: stored[name] for name in stored.files}


def load_main_model(root, config, settings):
    """The saved main network, ready to forecast; an error if it is stale."""
    saved = torch.load(experiment_path(root, "main_model.pt"))
    _check_current(saved["fingerprint"], config, settings, "main_model.pt")
    hidden, layers = settings.training.hidden, settings.training.layers
    model = EdgeDenoiser(*saved["shape"], saved["source"], hidden, layers)
    model.load_state_dict(saved["state"])
    return model

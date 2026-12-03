"""What the laboratory 4 notebook reads and what it computes live.

The notebook reads the saved collection and experiment; stale results are
an error (results.py, archive.py). Live, it computes only what is cheap:
the exact law of the Euler chain on three edges and the forecast of one
sample by the saved main network, which must repeat the stored chain.
"""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch

from graphflow import (
    SOURCES,
    Dataset,
    IdealDenoiser,
    euler_distributions,
    path_distribution,
    total_variation,
)

from .archive import (
    experiment_fingerprint,
    experiment_path,
    load_experiment,
    load_main_model,
)
from .collection import PARTS
from .config import DEFAULT_CONFIG, Lab4Config
from .evaluate import positions
from .experiment import ExperimentSettings
from .features import condition_vectors
from .forecast import forecast
from .results import REPORT_MODULES, SOURCE_ROOT, load

KERNEL_NAME = "emlab-lab4"
KERNEL_DISPLAY_NAME = "Python (EMLab — lab4)"
NOTEBOOK_PATH = "notebooks/lab4_graph_flow.ipynb"
NOTEBOOK_TIMEOUT_SECONDS = 600
# The example samples: the first test base sample of each of these models.
EXAMPLE_MODELS = ("lab06-rlc", "lab02-turbine")
# Numbers of Euler steps of the exact check; the network uses 32.
EXACT_STEPS = tuple(2**power for power in range(11))
# Target of the exact check: mass on 000 and 111 only. The edges are as
# dependent as they can be, so a chain that ignores the current graph
# lands on the six other graphs (tests/test_graphflow_exact.py).
EXACT_GRAPHS = np.array([[0, 0, 0], [1, 1, 1]], dtype=bool)
EXACT_WEIGHTS = np.array([0.5, 0.5])


@dataclass(frozen=True)
class Saved:
    """The collection arrays, the experiment arrays and summary, and the
    settings that made them."""

    arrays: dict
    experiment: dict
    summary: dict
    config: Lab4Config
    settings: ExperimentSettings


def notebook_stamp():
    """What the outputs of the notebook depend on: the fingerprint of the
    results and a hash of the report code with the laboratory 3 style.
    The builder stores it; the claims check compares it with the current
    one, so outputs of other results or code cannot pass as current."""
    digest = hashlib.sha256()
    files = [SOURCE_ROOT / "eqgraph" / name for name in REPORT_MODULES]
    for file in [*files, SOURCE_ROOT / "emlab" / "lab3_plots.py"]:
        digest.update(file.read_bytes())
    results = experiment_fingerprint(DEFAULT_CONFIG, ExperimentSettings())
    return {"results": results, "report": digest.hexdigest()}


def load_saved(root):
    """Saved results of the current code and settings; an error if stale."""
    config, settings = DEFAULT_CONFIG, ExperimentSettings()
    arrays = load(root, config)
    experiment = load_experiment(root, config, settings)
    path = experiment_path(root, "experiment_summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["fingerprint"] != experiment_fingerprint(config, settings):
        raise ValueError(
            f"{path} was made with other settings or code; rerun "
            "scripts/run_lab4_experiment.py"
        )
    return Saved(arrays, experiment, summary, config, settings)


def examples(arrays):
    """Row of the example sample of each model of ``EXAMPLE_MODELS``: its
    first test base sample (level 0, smallest row). The rule looks at the
    split only, so a wrong forecast is shown as well."""
    test = PARTS.index("test")
    rows = {}
    for name in EXAMPLE_MODELS:
        chosen = np.flatnonzero(
            (arrays["model"] == name)
            & (arrays["part"] == test)
            & (arrays["level"] == 0)
        )
        if len(chosen) == 0:
            raise ValueError(f"{name} has no test base sample")
        rows[name] = int(chosen[0])
    return rows


def stored_chain(saved, row):
    """The chain of the main network for collection row ``row``."""
    experiment = saved.experiment
    at = positions(experiment["rows"], [row])[0]
    return experiment["main_chain"][at], experiment["main_weights"][at]


def live_forecast(root, saved, row):
    """Forecast of one sample by the saved main network. It must repeat
    the stored chain: the network, its seed and the sample are those of
    the experiment."""
    model = load_main_model(root, saved.config, saved.settings)
    arrays = saved.arrays
    conditions = condition_vectors(arrays)
    # The experiment forecast in processes with one torch thread; another
    # number of threads may round the network output differently, and a
    # draw compares that output with a uniform number.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        made = forecast(
            model,
            conditions[[row]],
            arrays["available"][[row]],
            [row],
            int(saved.experiment["main_seed"]),
            saved.settings.forecast,
        )
    finally:
        torch.set_num_threads(threads)
    chain, _ = stored_chain(saved, row)
    if not np.array_equal(made.chain[0], chain):
        raise ValueError(
            f"Sample {row}: the saved network does not repeat its stored chain"
        )
    return made


@dataclass(frozen=True)
class MarginalPredictor:
    """The negative control: edge probabilities that ignore the current
    graph, the marginals of the target."""

    marginals: np.ndarray
    source: str

    def posterior(self, state, time, available, condition):
        return np.broadcast_to(self.marginals, state.shape)


def exact_check(steps=EXACT_STEPS):
    """Total variation between the exact law of the final graph of the
    Euler chain and the target law, for N steps: with the exact posterior
    from every source, and with the negative control. The control does not
    depend on the source; that is checked here, so one value stands for
    all sources."""
    available = np.ones(EXACT_GRAPHS.shape[1], dtype=bool)
    condition = np.zeros(1)
    data = Dataset(
        condition[None],
        available[None],
        EXACT_GRAPHS[None],
        EXACT_WEIGHTS[None],
    )
    marginals = EXACT_WEIGHTS @ EXACT_GRAPHS

    def distances(predictor):
        target = path_distribution(
            1.0, EXACT_GRAPHS, EXACT_WEIGHTS, available, predictor.source
        )
        finals = [
            euler_distributions(predictor, condition, available, n)[-1]
            for n in steps
        ]
        return np.array([total_variation(law, target) for law in finals])

    table = {
        source: distances(IdealDenoiser(data, source)) for source in SOURCES
    }
    controls = [
        distances(MarginalPredictor(marginals, source)) for source in SOURCES
    ]
    if not all(np.allclose(control, controls[0]) for control in controls):
        raise ValueError("The control depends on the source")
    return {"steps": np.array(steps), **table, "control": controls[0]}

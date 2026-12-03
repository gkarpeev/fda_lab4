"""Samples of the laboratory 1 projects: adapters, loaders, true weights.

Tests of the published and measured data read data/lab4/raw; a missing or
changed file makes them fail with the loader's message, never skip.
"""

import json
import shutil
from dataclasses import replace

import numpy as np
import pytest

from eqgraph import lab_flows, lab_maze
from eqgraph.config import DEFAULT_CONFIG
from eqgraph.labdata import DATA, checked_path, load, sha256
from eqgraph.labs import lab_models
from eqgraph.library import EDGE_NAMES
from eqgraph.regression import fit
from eqgraph.weakform import recipe_edges, rows

MODELS = lab_models(DEFAULT_CONFIG)
# Noise of 1e-15 of the peak: the weak form sees the fields as they are.
CLEAN = replace(DEFAULT_CONFIG, noise_fraction=1e-15)


def true_fit(sample, model):
    """Fitted weights of the true graph and R^2 = 1 - RSS / y'y."""
    result = {}
    for part in rows(sample).values():
        names = [EDGE_NAMES[e] for e in part.edges]
        true = [n for n in names if n in model.weights]
        columns = [names.index(n) for n in true]
        weights = fit(part.X[:, columns], part.y)
        residual = part.y - part.X[:, columns] @ weights
        r2 = 1 - residual @ residual / (part.y @ part.y)
        result.update({name: (w, r2) for name, w in zip(true, weights)})
    return result


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name)
def test_every_lab_sample_fits_the_common_form(model):
    sample = model.make(0, CLEAN, np.random.default_rng(0))
    available = recipe_edges(sample.recipe)
    assert np.all(available[model.truth]), "truth outside the available edges"
    np.testing.assert_array_equal(model.expected != 0, model.truth)
    assert all(part.count >= 64 for part in rows(sample).values())
    assert model.bases % model.per_group == 0
    # Units: fields and rates of order one.
    step = sample.axes[0][1] - sample.axes[0][0]
    for name, values in sample.fields.items():
        assert 0.1 < np.abs(values).max() < 10, name
        rate = np.sqrt(
            np.mean(np.diff(values, axis=0) ** 2) / np.mean(values**2)
        )
        assert 0.05 < rate / step < 5, name
        assert values.shape == sample.shape


# Quadrature error of the windows on noise-free fields (relative): it grows
# with the derivative moved onto the test function and falls with the grid
# steps per window; heat and membrane have 20 steps per window in space, as
# on the 41 x 41 grid of the lab, and the small damping or decay weight
# absorbs the error of the large Laplace term.
TOLERANCE = {
    "lab01-navier-stokes": 1e-2,
    "lab04-maxwell": 2e-3,
    "lab06-rlc": 1e-4,
    "lab08-wave": 3e-3,
    "lab09-membrane": 1.5e-2,
    "lab09-heat": 3e-2,
}


@pytest.mark.parametrize(
    "model", [m for m in MODELS if m.kind == "generated"], ids=lambda m: m.name
)
def test_generated_lab_samples_recover_their_weights_without_noise(model):
    for seed in range(3):
        sample = model.make(0, CLEAN, np.random.default_rng(seed))
        for name, (weight, r2) in true_fit(sample, model).items():
            assert weight == pytest.approx(
                model.weights[name], rel=TOLERANCE[model.name]
            ), name
            assert r2 > 0.999


def test_published_simulations_follow_their_equations():
    """Noise-free maze and Euler data: c^2 = 4/3 and weights -1 within the
    error of the windows and, for Euler, of cell averaging and the solver.
    An exchanged axis or a missing density would miss by far more."""
    by_name = {m.name: m for m in MODELS}
    maze = by_name["lab10-maze"]
    for base in range(0, maze.bases, 3):
        sample = maze.make(base, CLEAN, np.random.default_rng(0))
        weight, r2 = true_fit(sample, maze)["v_t <- u_xx"]
        assert weight == pytest.approx(4 / 3, rel=0.02) and r2 > 0.999
    euler = by_name["lab11-euler"]
    for base in (0, euler.bases - 1):
        sample = euler.make(base, CLEAN, np.random.default_rng(0))
        for name, (weight, r2) in true_fit(sample, euler).items():
            assert weight == pytest.approx(-1.0, rel=0.1), name
            assert r2 > 0.99


def test_maze_windows_lie_in_the_fluid_and_do_not_overlap():
    for name in lab_maze.MAZE_FILES:
        fluid = load(name)["rho"] == lab_maze.FLUID_DENSITY
        starts = np.argwhere(lab_maze.fluid_boxes(name))
        width = lab_maze.BOX
        assert len(starts) >= 64
        used = np.zeros(fluid.shape, dtype=int)
        for i, j in starts:
            assert fluid[i : i + width + 1, j : j + width + 1].all()
            used[i + 1 : i + width, j + 1 : j + width] += 1
        assert used.max() == 1, f"{name}: boxes share inner points"


def test_turbine_samples_are_the_measurement_without_added_noise():
    data = load(lab_flows.TURBINE_FILE)
    counts = []
    for base in range(4):
        sample = lab_flows.turbine(base, DEFAULT_CONFIG)
        frames = slice(0, lab_flows.TURBINE_BLOCK + 1)
        expected = data["velocity"][frames, ..., 0] / lab_flows.TURBINE_U
        np.testing.assert_array_equal(sample.fields["u0"], expected)
        peak = np.abs(data["velocity"][frames]).max() / lab_flows.TURBINE_U
        assert sample.noise["u0"] == pytest.approx(0.01 * peak)
        counts.append(tuple(len(w.centres) for w in sample.windows))
        for points, windows in zip(sample.axes, sample.windows):
            assert windows.centres.min() - windows.half >= points[0] - 1e-9
            assert windows.centres.max() + windows.half <= points[-1] + 1e-9
    assert counts == [(1, 4, 3, 3), (1, 3, 3, 3), (1, 4, 2, 3), (1, 4, 3, 2)]


@pytest.mark.parametrize(
    "name, axis", [("lab02-turbine", 0), ("lab11-euler", 1)]
)
def test_base_samples_that_share_data_share_their_group(name, axis):
    """Tilings of one time block of the turbine, and noise realisations of
    one half of the Euler square, use the same data: one group each, so
    the split cannot separate them. The start of the time or x axis tells
    which data a base sample uses."""
    model = {m.name: m for m in MODELS}[name]
    groups = {}
    for base in range(model.bases):
        sample = model.make(base, DEFAULT_CONFIG, np.random.default_rng(base))
        start = float(sample.axes[axis][0])
        groups.setdefault(start, set()).add(base // model.per_group)
    assert all(len(found) == 1 for found in groups.values())
    assert len(groups) == len(
        {b // model.per_group for b in range(model.bases)}
    )


def test_loaders_check_every_file_against_the_manifest(tmp_path):
    raw = tmp_path / "raw" / "maze"
    raw.mkdir(parents=True)
    name = "maze/well_test_1.npz"
    copy = raw / "well_test_1.npz"
    shutil.copy(DATA / "raw" / name, copy)
    manifest = {"files": {name: {"sha256": sha256(copy)}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert checked_path(name, tmp_path) == copy
    assert load(name, tmp_path)["p"].shape == (101, 256, 256)
    with pytest.raises(KeyError, match="not listed"):
        checked_path("maze/other.npz", tmp_path)
    with open(copy, "r+b") as stream:
        stream.seek(1000)
        stream.write(b"changed")
    with pytest.raises(ValueError, match="differs from the manifest"):
        checked_path(name, tmp_path)
    copy.unlink()
    with pytest.raises(FileNotFoundError, match="is missing"):
        checked_path(name, tmp_path)


def test_expected_weights_follow_the_parameters_of_the_labs():
    """Each adapter states its scales; these are the lab values in them."""
    by_name = {m.name: m.weights for m in MODELS}
    assert by_name["lab01-navier-stokes"] == pytest.approx(
        {"u_t <- u*u_x": -1, "u_t <- u_xx": 0.01 * 2 * np.pi, "u_t <- v_x": -1}
    )
    assert by_name["lab02-turbine"]["u_t <- u_xx"] == pytest.approx(
        9e-7 / (0.4 * 1.60075e-3)
    )
    assert by_name["lab04-maxwell"] == pytest.approx(
        {"u_t <- v_x": 1 / 4, "v_t <- u_x": -1}
    )
    assert by_name["lab06-rlc"]["v_t <- v"] == pytest.approx(
        -10 * np.sqrt(1e-6 / 1e-3)
    )
    assert by_name["lab09-membrane"]["v_t <- v"] == pytest.approx(
        -2 * 0.15 / np.pi
    )
    assert by_name["lab09-heat"] == pytest.approx(
        {"u_t <- u_xx": 0.05 * np.pi**2, "u_t <- u": -0.1}
    )
    assert by_name["lab10-maze"] == pytest.approx({"v_t <- u_xx": 4 / 3})


def test_components_of_a_vector_field_share_its_noise():
    by_name = {m.name: m for m in MODELS}
    sample = by_name["lab04-maxwell"].make(
        0, DEFAULT_CONFIG, np.random.default_rng(0)
    )
    for names in (("u0", "u1", "u2"), ("v0", "v1", "v2")):
        levels = {sample.noise[name] for name in names}
        peak = max(np.abs(sample.fields[name]).max() for name in names)
        assert len(levels) == 1
        assert levels.pop() == pytest.approx(0.01 * peak, rel=0.05)

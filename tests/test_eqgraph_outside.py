"""The sample outside the library: lab 7, a tension test of a silicone.

The tests of the record read data/lab4/raw; a missing or changed file makes
them fail with the loader's message, never skip.
"""

import numpy as np
import pytest

from eqgraph import collection
from eqgraph.collection import make_samples
from eqgraph.config import DEFAULT_CONFIG
from eqgraph.lab_elastic import elastic, read_test
from eqgraph.labs import outside_models
from eqgraph.library import mask_of
from eqgraph.weakform import recipe_edges, rows

HEADER = (
    "PARAMETER;INFO;URL;;\nMaterial;test;;;\n;;;;\n"
    "Time (s);True Strain;True Stress (MPa);Engineering Strain;"
    "Engineering Stress (MPa)\n"
)


def write_record(path, times, strains, stresses, header=HEADER):
    lines = [f"{t};0;0;{e};{s}\n" for t, e, s in zip(times, strains, stresses)]
    path.write_text(header + "".join(lines), encoding="utf-8")
    return path


def test_the_record_is_prepared_as_in_the_lab():
    """The numbers of the lab's notebook: 705 points over 70.4 s, stretch up
    to 17.07, stress up to 1.359 MPa."""
    t, stretch, stress = read_test()
    assert len(t) == 705
    np.testing.assert_allclose(np.diff(t), 0.1, rtol=1e-9)
    assert t[-1] - t[0] == pytest.approx(70.4)
    assert stretch.max() == pytest.approx(17.068, abs=1e-3)
    assert stress.max() == pytest.approx(1.3595, abs=1e-4)


def test_reading_rebuilds_the_time_and_cuts_at_the_peak(tmp_path):
    # A time column that breaks as in the file, and failure after the peak.
    path = write_record(
        tmp_path / "test.csv",
        [0.3, 0.4, 0.5, 0.1, 0.11],
        [0.05, 0.10, 0.15, 0.20, 0.25],
        [0.1, 0.2, 0.4, 0.3, 0.2],
    )
    t, stretch, stress = read_test(path)
    np.testing.assert_allclose(t, [0.3, 0.4, 0.5])
    np.testing.assert_allclose(stretch, [1.05, 1.10, 1.15])
    np.testing.assert_allclose(stress, [0.1, 0.2, 0.4])


@pytest.mark.parametrize(
    "strains, stresses, header, message",
    [
        ([0.05, 0.10, 0.20], [0.1, 0.2, 0.3], HEADER, "strain step"),
        ([0.0, 0.05, 0.10], [0.1, 0.2, 0.3], HEADER, "unloaded"),
        ([0.05, 0.10, 0.15], [0.0, 0.2, 0.3], HEADER, "unloaded"),
        ([0.05, 0.10, 0.15], [0.1, 0.2, 0.3], "Material;x\n", "header"),
    ],
)
def test_reading_rejects_a_record_it_cannot_rebuild(
    tmp_path, strains, stresses, header, message
):
    path = write_record(
        tmp_path / "test.csv", [0.3, 0.4, 0.5], strains, stresses, header
    )
    with pytest.raises(ValueError, match=message):
        read_test(path)


def test_the_sample_is_the_record_scaled_without_added_noise():
    t, stretch, stress = read_test()
    sample = elastic(0, DEFAULT_CONFIG)
    np.testing.assert_array_equal(sample.fields["u"], stretch / stretch.max())
    np.testing.assert_array_equal(sample.fields["v"], stress / stress.max())
    np.testing.assert_allclose(sample.axes[0], (t - t[0]) / 70.4)
    # The declared noise that the intervention scales: 1 % of the peak.
    assert sample.noise == pytest.approx({"u": 0.01, "v": 0.01})
    available = ["u_t <- v", "u_t <- u", "v_t <- u", "v_t <- v"]
    np.testing.assert_array_equal(
        recipe_edges(sample.recipe), mask_of(available)
    )
    assert [part.count for part in rows(sample).values()] == [64, 64]


def test_a_sample_outside_the_library_has_no_true_graph(monkeypatch):
    (model,) = outside_models(DEFAULT_CONFIG)
    assert model.truth is None and model.expected is None
    truth, weights, samples = make_samples(("outside", 0, 0), DEFAULT_CONFIG)
    assert truth is None and weights is None
    assert len(samples) == 1 + len(DEFAULT_CONFIG.copy_levels)
    # Inside the library a missing truth is an error, not the empty graph.
    monkeypatch.setitem(collection.LAB_MODELS, "lab", outside_models)
    with pytest.raises(ValueError, match="lacks a true graph"):
        make_samples(("lab", 0, 0), DEFAULT_CONFIG)

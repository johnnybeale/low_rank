"""checks on the illustrated examples and the independent noise calibration"""

from __future__ import annotations

import csv

import numpy as np
import pytest

from pdb_modelling.wilson_design import controls
from pdb_modelling.wilson_design.beam import MODEL
from pdb_modelling.wilson_design.settings import HERE


@pytest.mark.parametrize(
    ("example", "expected"),
    [
        (controls.EXAMPLES[0], (11.696509, 1.653987, 1.242406, 0.961299)),
        (controls.EXAMPLES[1], (173.120774, 16.296179, 8.061645, 0.504499)),
    ],
)
def test_archived_example_smoke(
    example: controls._Example, expected: tuple[float, float, float, float]
) -> None:
    # Evaluating only the measured delays changes both published population errors.
    path = controls.ARCHIVE / example.archive / example.filename
    scores = controls._score(path, example, "original")
    fields = ("step_error_pct", "population_error_pct", "i3_lifetime_ratio", "i4_peak_ratio")
    observed = [float(scores[key]) for key in fields]
    np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=1e-6)


def test_illustrated_fits() -> None:
    # The poor 3.0 Å fit reverses both biases in the archived example.
    for example in controls.EXAMPLES:
        path = HERE / f"example_{example.panel}.npz"
        scores = controls._score(path, example, MODEL)
        if example.panel == "4d":
            assert float(scores["i3_lifetime_ratio"]) < 1
            assert float(scores["i4_peak_ratio"]) > 1


def test_calibration_completeness() -> None:
    # The scale factors used to set k0 differ from the final counting law.
    with (HERE / "calibration_seeds.csv").open(encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    with (HERE / "calibration.csv").open(encoding="utf-8") as stream:
        summaries = list(csv.DictReader(stream))
    assert len(summaries) == 12
    assert len(records) == 120
    scales = sorted({float(r["scale"]) for r in records})
    np.testing.assert_allclose(scales, [3.8 / np.sqrt(2), 2.75, 3.8, 4.0], rtol=1e-12)
    for row in summaries:
        values = [
            r
            for r in records
            if r["scale"] == row["scale"] and r["cutoff"] == row["cutoff"]
        ]
        assert [int(r["seed"]) for r in values] == list(range(10))
        assert len({r["donor"] for r in values}) == 3
        median = np.median([float(r["riso_pct"]) for r in values])
        np.testing.assert_allclose(median, float(row["uniform_median_pct"]), rtol=1e-10)

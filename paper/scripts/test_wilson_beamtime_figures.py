"""check beamtime plots against the individual uniform Wilson B fits."""

from __future__ import annotations

import csv
from collections import defaultdict
from itertools import product
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
import pytest
from matplotlib.collections import LineCollection
from pypdf import PdfReader

from paper.scripts import wilson_beamtime_figures as plots

if TYPE_CHECKING:
    from pathlib import Path

Replicates: TypeAlias = dict[plots.Condition, list[dict[str, str]]]


@pytest.fixture(scope="module")
def replicates() -> Replicates:
    """Index individual scores independently of the median table."""
    rows: Replicates = defaultdict(list)
    with plots.MEDIANS.with_name("beam_scores.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["model"] == "uniform":
                key = float(row["resolution"]), int(row["occupancy_pct"]), int(row["delays"])
                rows[key].append(row)
    assert len(rows) == 48
    assert all(len(group) == 10 for group in rows.values())
    return rows


def test_heatmaps(replicates: Replicates) -> None:
    """Check the labels and the boundary separating medians above and below 10%."""
    figure = plots._heatmaps(plots._read_medians(plots.MEDIANS))
    for axes, delays in zip(figure.axes[:3], (10, 20, 30), strict=True):
        labels = {text.get_position(): text.get_text() for text in axes.texts}
        assert len(labels) == 16
        good = np.zeros((4, 4), dtype=bool)
        for col, resolution in enumerate((1.5, 2.0, 2.5, 3.0)):
            for row, occupancy in enumerate((30, 20, 10, 5)):
                group = replicates[resolution, occupancy, delays]
                median = float(np.median([float(p["step_error_pct"]) for p in group]))
                missing = sum(p["status"] == "missing_step" for p in group)
                good[row, col] = median <= 10
                number = f"{median:.1f}" if median < 10 else f"{median:.0f}"
                # The score ceiling alone does not imply that a step was missing.
                value = ">1000%" if median > 1000 else f"{number} %"
                assert labels[col + 0.5, row + 0.5] == value + ("†" if missing >= 5 else "")
        edges = {
            (
                float(np.asarray(line.get_xydata(), dtype=float)[:, 0].mean()),
                float(np.asarray(line.get_xydata(), dtype=float)[:, 1].mean()),
            )
            for line in axes.lines
        }
        expected = {(col + 0.5, row + 1) for row, col in np.argwhere(np.diff(good, axis=0))}
        expected |= {(col + 1, row + 0.5) for row, col in np.argwhere(np.diff(good, axis=1))}
        assert edges == expected


def test_ratio_plot(replicates: Replicates) -> None:
    """Check the two sets of asymmetric whiskers and the ordering of the three delays."""
    axes = plots._ratio_plot(plots._read_medians(plots.MEDIANS)).axes[0]
    lines = [line for line in axes.lines if str(line.get_label()).endswith("%")]
    series = product((1.5, 2.0, 2.5, 3.0), (20, 30))
    for index, ((resolution, occupancy), line) in enumerate(zip(series, lines, strict=True)):
        assert line.get_label() == f"{resolution:.1f} Å {occupancy}%"
        assert np.all(np.diff(line.get_xdata()) < 0)
        for dimension, variable in enumerate(("ratio", "step_error_pct")):
            values = [
                [float(row[variable]) for row in replicates[resolution, occupancy, delays]]
                for delays in (10, 20, 30)
            ]
            lower, centre, upper = np.quantile(values, (0.25, 0.5, 0.75), axis=1)
            bars = axes.collections[2 * index + dimension]
            assert isinstance(bars, LineCollection)
            bounds = np.asarray(bars.get_segments())[:, :, dimension].T
            np.testing.assert_allclose(
                np.asarray(line.get_xydata(), dtype=float)[:, dimension], centre, rtol=1e-10
            )
            np.testing.assert_allclose(bounds, [lower, upper], rtol=1e-10)


def test_export_smoke(tmp_path: Path) -> None:
    """Keep the current sampling diagram and avoid stacking panels on repeated exports."""
    plots.main(destination=tmp_path)
    for filename, size in (
        ("beamtime_analysis.pdf", (699, 250)),
        ("riso_vs_fit.pdf", (436, 240)),
        (plots.COMBINED.name, (1560, 488)),
    ):
        page = PdfReader(tmp_path / filename).pages[0]
        assert tuple(page.mediabox[2:]) == size
    combined = tmp_path / plots.COMBINED.name
    new = plots._replace_panel(combined, (tmp_path / "riso_vs_fit.pdf").read_bytes())
    assert new == combined.read_bytes()

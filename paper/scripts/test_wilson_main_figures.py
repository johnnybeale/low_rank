"""check figures 2 and 3 against the individual Wilson B fits."""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.collections import LineCollection

from paper.scripts import wilson_main_figures as plots

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes


def test_figures_smoke(tmp_path: Path) -> None:
    """Render both PDFs and check their names against the manuscript."""
    plots._write_figures(tmp_path)
    for name in ("data-type_comp.pdf", "variable-tests.pdf"):
        assert (tmp_path / name).read_bytes().startswith(b"%PDF-")


def _scores(path: Path) -> list[plots.Row]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if row["model"] == "uniform" and row.get("scale", "1") == "1" and int(row["seed"]) >= 0
        ]


def _check_series(ax: Axes, index: int, replicates: list[list[float]]) -> None:
    assert np.shape(replicates) == (len(replicates), 10)
    low, median, high = np.quantile(replicates, (0.25, 0.5, 0.75), axis=1)
    lines = [line for line in ax.lines if line.get_marker() in plots.INPUT_MARKERS]
    bars = ax.collections[index]
    assert isinstance(bars, LineCollection)
    np.testing.assert_allclose(np.asarray(lines[index].get_ydata()), median, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(bars.get_segments())[:, :, 1].T, [low, high], rtol=1e-10)


def test_inputs() -> None:
    """Use matched steps in 2a,b and retain fitted populations for missing steps in 2c,d."""
    noisy = _scores(plots.KINETICS / "scores.csv")
    rows = [row for row in noisy if row["occupancy_pct"] == "30"]
    missing = [row for row in rows if row["status"] == "missing_step"]
    assert len(missing) == 4
    assert all(
        row["input"] == "dI" and np.isclose(float(row["step_error_pct"]), 1000) for row in missing
    )
    fig = plots._input_figure(plots._summaries())
    for panel, ax in enumerate(fig.axes):
        metric = "step_error_pct" if panel < 2 else "population_error_pct"
        for index, name in enumerate(plots.INPUTS[panel % 2]):
            replicates = [
                [
                    float(row[metric])
                    for row in rows
                    if row["input"] == name and float(row["resolution"]) == d
                ]
                for d in plots.RESOLUTIONS
            ]
            _check_series(ax, index, replicates)


def test_design() -> None:
    """Check sorted decays in 3a,b and the two matched step examples in 3c,d."""
    fig = plots._design_figure(plots._summaries())
    for ax, path, variable, grid, metric in (
        (
            fig.axes[0],
            plots.KINETICS / "scores.csv",
            "occupancy_pct",
            plots.OCCUPANCIES,
            "decay_error_pct",
        ),
        (fig.axes[1], plots.DESIGN / "grid_scores.csv", "delays", plots.DELAYS, "error_pct"),
    ):
        rows = [row for row in _scores(path) if row["input"] == "qfofo"]
        for index, d in enumerate(reversed(plots.RESOLUTIONS)):
            replicates = [
                [
                    float(r[metric])
                    for r in rows
                    if float(r["resolution"]) == d and int(r[variable]) == x
                ]
                for x in grid
            ]
            _check_series(ax, index, replicates)
    for ax, expected in zip(fig.axes[2:], (2.41925793, 30.40328715), strict=True):
        curves = np.asarray([line.get_ydata() for line in ax.lines]).reshape(2, 6, 300)
        np.testing.assert_allclose(curves.sum(axis=1), 1, atol=1e-7)
        truth, fitted = curves
        np.testing.assert_allclose(50 * np.abs(fitted - truth).sum(axis=0).mean(), expected)

"""display the paired beamtime, delay and uncertainty comparisons"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Final, TypeAlias

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from ..wilson_kinetics.settings import SEEDS
from .settings import HERE

MODELS: Final = ("original", "uniform")
NAMES: Final = ("Original", "Uniform Wilson B")
RESOLUTIONS: Final = (1.5, 2.0, 2.5, 3.0)
OCCUPANCIES: Final = (5, 10, 20, 30)
DELAYS: Final = (10, 20, 30)
PATTERNS: Final = (129_600, 64_800, 43_200)
TARGET: Final = 10.0
CAP: Final = 1000.0
INK: Final = "#172f44"
MUTED: Final = "#4c6275"
GREEN: Final = "#006b60"
COLOURS: Final = LinearSegmentedColormap.from_list(
    "step_error", ["#82cdc0", "#eff5ee", "#f9c190", "#e58555"]
)
Record: TypeAlias = dict[str, str]
Key: TypeAlias = tuple[str, float, int, int]


class IncompleteFigureError(ValueError):
    """Missing or duplicated conditions would give a misleading comparison."""


def _read(source: Path) -> list[Record]:
    with source.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _matrix(rows: list[Record]) -> dict[Key, Record]:
    lookup = {
        (r["model"], float(r["resolution"]), int(r["occupancy_pct"]), int(r["delays"])): r
        for r in rows
    }
    expected = {
        (m, d, b, n) for m in MODELS for d in RESOLUTIONS for b in OCCUPANCIES for n in DELAYS
    }
    if (
        set(lookup) != expected
        or len(lookup) != len(rows)
        or any(int(r["n"]) != len(SEEDS) or not np.isfinite(float(r["median_err"])) for r in rows)
    ):
        msg = "Expected a complete beamtime experiment with ten replicates per condition"
        raise IncompleteFigureError(msg)
    return lookup


def _label(value: float, missing: int) -> str:
    if value > CAP:
        label = ">1000"
    elif value >= 100:
        label = f"{value:.0f}"
    elif value >= TARGET:
        label = f"{value:.1f}"
    else:
        label = f"{value:.2f}"
    return label + ("†" if missing * 2 >= len(SEEDS) else "")


def _heatmap(rows: list[Record]) -> Figure:
    values = _matrix(rows)
    figure = Figure(figsize=(11.2, 6.6), facecolor="white")
    figure.text(
        0.047,
        0.93,
        "Lifetime recovery in three days of beamtime",
        fontsize=19,
        fontweight="bold",
        color=INK,
    )
    figure.text(
        0.048,
        0.88,
        "Median pooled error (%) in five matched reaction steps   /   "
        "10 replicates   /   2.59 million indexed patterns",
        fontsize=11,
        color=MUTED,
    )
    norm = LogNorm(vmin=1.0, vmax=CAP, clip=True)
    figure.subplots_adjust(left=0.185, right=0.97, top=0.755, bottom=0.16, wspace=0.09, hspace=0.21)
    axes = figure.subplots(len(MODELS), len(DELAYS))
    for row, (model, title) in enumerate(zip(MODELS, NAMES, strict=True)):
        for col, (count, patterns) in enumerate(zip(DELAYS, PATTERNS, strict=True)):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(f"{count} delays", pad=28, fontsize=13, color=INK, weight="bold")
                ax.text(
                    0.5,
                    1.06,
                    f"{patterns:,} patterns per delay",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=10,
                    color=MUTED,
                )
            if col == 0:
                ax.text(
                    -0.29,
                    0.5,
                    title.replace("Uniform ", "Uniform\n"),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    color=INK if row == 0 else GREEN,
                    weight="bold",
                    fontsize=12,
                )
            ax.set_xlim(0, len(RESOLUTIONS))
            ax.set_ylim(len(OCCUPANCIES), 0)
            ax.set_xticks(np.arange(len(RESOLUTIONS)) + 0.5, [f"{d:.1f} Å" for d in RESOLUTIONS])
            ax.set_yticks(np.arange(len(OCCUPANCIES)) + 0.5, [f"{b}%" for b in OCCUPANCIES])
            ax.tick_params(length=0, pad=6, labelleft=col == 0, labelsize=10, colors=MUTED)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for i, b in enumerate(OCCUPANCIES):
                for j, d in enumerate(RESOLUTIONS):
                    record = values[model, d, b, count]
                    value = float(record["median_err"])
                    passed = value <= TARGET
                    ax.add_patch(
                        Rectangle(
                            (j + 0.025, i + 0.045),
                            0.95,
                            0.91,
                            facecolor=COLOURS(norm(value)),
                            edgecolor=GREEN if passed else "none",
                            linewidth=1.35,
                        )
                    )
                    ax.text(
                        j + 0.5,
                        i + 0.5,
                        _label(value, int(record["missing_steps"])),
                        fontsize=10.5,
                        ha="center",
                        va="center",
                        color=INK,
                        weight="bold" if passed else "normal",
                    )
    figure.text(
        0.048,
        0.069,
        "Rows show occupancy. Outlined cells meet the 10% error criterion.",
        color=GREEN,
        fontsize=10.5,
        weight="bold",
    )
    figure.text(
        0.048,
        0.029,
        "† At least five of ten fits lacked a positive rate for a simulated step."
        " Values above 1,000% share the darkest orange.",
        color=MUTED,
        fontsize=9.5,
    )
    return figure


def _records(folder: Path) -> Iterator[list[str | int | float]]:
    for r in _read(folder / "beam_scores.csv"):
        yield [
            r["model"],
            float(r["resolution"]),
            int(r["occupancy_pct"]),
            int(r["delays"]),
            int(r["seed"]),
            float(r["step_error_pct"]),
            float(r["population_error_pct"]),
            float(r["ratio"]),
            r["status"],
        ]
    for r in _read(folder / "grid_scores.csv"):
        if int(r["seed"]) >= 0:
            yield [
                r["model"],
                float(r["resolution"]),
                r["input"],
                int(r["delays"]),
                int(r["seed"]),
                float(r["error_pct"]),
                int(r["scale"]),
                int(r["initial_grid"]),
                r["status"],
            ]


def _render(folder: Path) -> None:
    _heatmap(_read(folder / "beam_medians.csv")).savefig(folder / "beamtime.png", dpi=160)
    template = (HERE / "explore.template.html").read_text(encoding="utf-8")
    payload = json.dumps(list(_records(folder)), allow_nan=False, separators=(",", ":"))
    (folder / "comparison.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")


if __name__ == "__main__":
    _render(HERE)

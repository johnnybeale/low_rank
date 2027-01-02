"""rebuild the three-day beamtime figures with Matplotlib and pypdf.

Run python -m paper.scripts.wilson_beamtime_figures from the repository root.
The combined PDF supplies the original vector sampling diagram and both titles.
Its right-hand panel is replaced on each run. The Keynote file is historical.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from io import BytesIO
from itertools import product
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeAlias

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogLocator
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

if TYPE_CHECKING:
    from matplotlib.axes import Axes

PAPER: Final = Path(__file__).resolve().parents[1]
MEDIANS: Final = PAPER.parent / "pdb_modelling/wilson_design/beam_medians.csv"
FIGURES: Final = PAPER / "figures"
COMBINED: Final = FIGURES / "scheme_riso_vs_fit.pdf"
DELAYS: Final = (10, 20, 30)
OCCUPANCIES: Final = (30, 20, 10, 5)
RATIO_OCCUPANCIES: Final = (20, 30)
WHITE_TEXT_THRESHOLD: Final = 25
RATIO_LIMITS: Final = (1.0, 2.4)
ERROR_LIMITS: Final = (0.6, 120.0)
RESOLUTIONS: Final = (1.5, 2.0, 2.5, 3.0)
REPLICATES: Final = 10
TARGET: Final = 10
CEILING: Final = 1000
POINTS_PER_INCH: Final = 72
RATIO_SIZE: Final = (436, 240)
HEATMAP_SIZE: Final = (699, 250)
# Line, whisker, marker in resolution order, matching the original Prism plots.
SERIES: Final = (
    ("#7fb7f0", "#cde2f9", "s"),
    ("#469bea", "#b0cff2", "^"),
    ("#2272ba", "#a9c3e0", "D"),
    ("#0b487e", "#a3b4c8", "H"),
)
SCALE: Final = ("#cbe1fb", "#a8ccf6", "#81b8f1", "#54a2ec", "#3987d1", "#2469a9", "#0b487e")
Condition: TypeAlias = tuple[float, int, int]


class _FigureDataError(ValueError): ...


@dataclass(frozen=True)
class _Point:
    ratio: float
    left: float
    right: float
    error: float
    lower: float
    upper: float
    missing: int

    def __post_init__(self) -> None:
        if not (
            0 < self.left <= self.ratio <= self.right
            and 0 < self.lower <= self.error <= self.upper
            and isfinite(self.upper)
            and isfinite(self.right)
            and 0 <= self.missing <= REPLICATES
        ):
            msg = f"Invalid beamtime quartiles or failure count in {self}"
            raise _FigureDataError(msg)

    @property
    def label(self) -> str:
        number = f"{self.error:.1f}" if self.error < TARGET else f"{self.error:.0f}"
        value = f">{CEILING}%" if self.error > CEILING else f"{number} %"
        return value + ("†" if 2 * self.missing >= REPLICATES else "")


Grid: TypeAlias = dict[Condition, _Point]


def _read_medians(path: Path) -> Grid:
    grid: Grid = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["model"] != "uniform":
                continue
            key = float(row["resolution"]), int(row["occupancy_pct"]), int(row["delays"])
            if key in grid or int(row["n"]) != REPLICATES:
                msg = f"Expected one median over {REPLICATES} replicates for {key} in {path}"
                raise _FigureDataError(msg)
            grid[key] = _Point(
                ratio=float(row["ratio"]),
                left=float(row["ratio_q25"]),
                right=float(row["ratio_q75"]),
                error=float(row["median_err"]),
                lower=float(row["err_q25"]),
                upper=float(row["err_q75"]),
                missing=int(row["missing_steps"]),
            )
    expected = set(product(RESOLUTIONS, OCCUPANCIES, DELAYS))
    if grid.keys() != expected:
        msg = f"Missing or unexpected beamtime conditions in {path}: {grid.keys() ^ expected}"
        raise _FigureDataError(msg)
    return grid


def _threshold(axes: Axes, grid: Grid, delays: int) -> None:
    # Draw shared cell edges only where the median crosses the 10% threshold.
    success = np.array(
        [
            [grid[resolution, occupancy, delays].error <= TARGET for resolution in RESOLUTIONS]
            for occupancy in OCCUPANCIES
        ],
    )
    for axis in (0, 1):
        rows, columns = np.nonzero(np.diff(success, axis=axis))
        for row, column in zip(rows, columns, strict=True):
            axes.plot(
                [column + axis, column + 1],
                [row + 1 - axis, row + 1],
                color="white",
                lw=1.5,
                linestyle=(0, (3, 1.5)),
            )


def _heatmaps(grid: Grid) -> Figure:
    width, height = HEATMAP_SIZE
    figure = Figure(figsize=(width / POINTS_PER_INCH, height / POINTS_PER_INCH))
    palette = LinearSegmentedColormap.from_list("Prism", SCALE)
    norm = LogNorm(vmin=1, vmax=CEILING, clip=True)
    for index, (letter, delays) in enumerate(zip("abc", DELAYS, strict=True)):
        axes = figure.add_axes(
            (45 / width + index * 204 / width, 41 / height, 173 / width, 173 / height),
        )
        axes.set(xlim=(0, 4), ylim=(4, 0))
        axes.set_xticks(np.arange(4) + 0.5, [f"{r:.1f}" for r in RESOLUTIONS])
        axes.set_yticks(np.arange(4) + 0.5, [str(b) for b in OCCUPANCIES])
        axes.set_xlabel("resolution (Å)", fontsize=10)
        if index == 0:
            axes.set_ylabel(r"occupancy ($\mathbfit{b}$, %)", fontsize=10)
        figure.text(
            (5 + index * 215) / width,
            0.935,
            rf"($\mathit{{{letter}}}$) {delays} delays",
            fontsize=12,
            weight="normal",
        )
        for col, resolution in enumerate(RESOLUTIONS):
            for row, occupancy in enumerate(OCCUPANCIES):
                point = grid[resolution, occupancy, delays]
                colour = palette(norm(point.error))
                axes.add_patch(Rectangle((col, row), 1, 1, facecolor=colour, edgecolor="none"))
                axes.text(
                    col + 0.5,
                    row + 0.5,
                    point.label,
                    ha="center",
                    va="center",
                    color="white" if point.error > WHITE_TEXT_THRESHOLD else "black",
                    weight="normal",
                )
        _threshold(axes, grid, delays)
    bar = figure.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=palette),
        cax=figure.add_axes((639 / width, 41 / height, 12 / width, 173 / height)),
    )
    bar.set_ticks([1, 10, 100, CEILING], labels=["1", "10", "100", f"≥ {CEILING}"])
    bar.ax.minorticks_off()
    bar.ax.tick_params(direction="in", length=2, pad=5)
    bar.set_label("median lifetime error (%)", rotation=270, labelpad=6, fontsize=10)
    return figure


def _ratio_plot(grid: Grid) -> Figure:
    width, height = RATIO_SIZE
    figure = Figure(figsize=(width / POINTS_PER_INCH, height / POINTS_PER_INCH))
    axes = figure.add_axes((56 / width, 57 / height, 261 / width, 174 / height))
    axes.set(xlim=(0.75, RATIO_LIMITS[1]), ylim=ERROR_LIMITS, yscale="log")
    axes.spines[["top", "right"]].set_visible(False)
    axes.set_xticks(np.linspace(*RATIO_LIMITS, 8))
    axes.set_xticks(np.linspace(1.1, 2.3, 7), minor=True)
    axes.yaxis.set_minor_locator(LogLocator(subs=range(2, 10)))
    axes.tick_params(axis="x", length=10, labelsize=13, pad=5)
    axes.tick_params(axis="y", length=7, labelsize=13)
    axes.tick_params(which="minor", width=1.75, length=5)
    axes.set_ylabel("median lifetime error (%)", fontsize=15)
    axes.set_xlabel(
        r"$R_{iso}$ ($F_{trig}$ vs $F_{ref}$) / $R_{iso}$ ($F_{ref}$ vs $F_{ref}$)",
        fontsize=14,
        labelpad=6,
    )
    # The short broken segment left of x = 1 is the original zero reference.
    axes.text(0, -0.065, "0", transform=axes.transAxes, va="top", ha="center", fontsize=13)
    axes.plot([0, 0], [0, -0.045], transform=axes.transAxes, color="black", clip_on=False)
    axes.spines["bottom"].set_bounds(*RATIO_LIMITS)
    axes.xaxis.get_major_ticks()[0].tick1line.set_visible(False)
    axes.plot([0, 0.095], [0, 0], transform=axes.transAxes, color="black", lw=2, clip_on=False)
    for start in (0.08, 0.135):
        axes.plot(
            [start, start + 0.03],
            [-0.02, 0.02],
            transform=axes.transAxes,
            color="black",
            lw=2,
            clip_on=False,
        )
    for resolution, (colour, whisker, marker) in zip(RESOLUTIONS, SERIES, strict=True):
        for occupancy in RATIO_OCCUPANCIES:
            points = [grid[resolution, occupancy, delay] for delay in DELAYS]
            if any(
                p.left < RATIO_LIMITS[0]
                or p.right > RATIO_LIMITS[1]
                or p.lower < ERROR_LIMITS[0]
                or p.upper > ERROR_LIMITS[1]
                for p in points
            ):
                msg = f"Plot limits clip the quartiles at {resolution} Å and {occupancy}%"
                raise _FigureDataError(msg)
            ratios = [p.ratio for p in points]
            errors = [p.error for p in points]
            xerr = [[p.ratio - p.left for p in points], [p.right - p.ratio for p in points]]
            yerr = [[p.error - p.lower for p in points], [p.upper - p.error for p in points]]
            axes.errorbar(
                ratios,
                errors,
                xerr=xerr,
                yerr=yerr,
                fmt="none",
                ecolor=whisker,
                elinewidth=1.1,
                capthick=1.1,
                capsize=4,
                zorder=1,
            )
            axes.plot(
                ratios,
                errors,
                marker=marker,
                color=colour,
                markersize=7.5,
                lw=2,
                markerfacecolor=colour if occupancy == RATIO_OCCUPANCIES[0] else "white",
                markeredgewidth=1.5,
                label=f"{resolution:.1f} Å {occupancy}%",
            )
    axes.legend(
        loc="center left",
        bbox_to_anchor=(1.09, 0.5),
        frameon=False,
        prop={"size": 14, "weight": "normal"},
        handlelength=1.1,
        handletextpad=0.6,
        borderaxespad=0,
        borderpad=0,
        labelspacing=0.58,
    )
    return figure


def _replace_panel(template: Path, component: bytes) -> bytes:
    """Replace Keynote's third marked object, leaving the sampling scheme untouched."""
    page = PdfReader(template).pages[0]
    graph = PdfReader(BytesIO(component)).pages[0]
    source = page.get_contents()
    panel = graph.get_contents()
    if source is None or panel is None or tuple(graph.mediabox[2:]) != RATIO_SIZE:
        msg = f"Unexpected page or component size in {template}"
        raise _FigureDataError(msg)
    # Keynote clips the imported 436 by 240 pt graph to this 760 pt wide rectangle.
    content, count = re.subn(
        rb"(/MCID\s+3\s*>>\s*BDC\s+Q\s+q\s+792 9\.651376 760 418\.3486 re W n).*?EMC",
        rb"\1 q 1.74311927 0 0 1.74311927 792 9.651376 cm /Beamtime Do Q EMC",
        source.get_data(),
        flags=re.DOTALL,
    )
    if count != 1:
        msg = f"Expected exactly one kinetic fit panel in {template}, found {count}"
        raise _FigureDataError(msg)
    form = DecodedStreamObject()
    form.set_data(panel.get_data())
    form[NameObject("/Type")] = NameObject("/XObject")
    form[NameObject("/Subtype")] = NameObject("/Form")
    form[NameObject("/BBox")] = graph.mediabox
    form[NameObject("/Resources")] = graph["/Resources"]
    resources = page["/Resources"]
    if not isinstance(resources, DictionaryObject):
        msg = f"No PDF resource dictionary in {template}"
        raise _FigureDataError(msg)
    forms = resources.setdefault(NameObject("/XObject"), DictionaryObject())
    if not isinstance(forms, DictionaryObject):
        msg = f"Invalid PDF form dictionary in {template}"
        raise _FigureDataError(msg)
    forms[NameObject("/Beamtime")] = form.flate_encode()
    source.set_data(content)
    page[NameObject("/Contents")] = source.flate_encode()
    writer = PdfWriter()
    writer.add_page(page)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def _pdf(figure: Figure) -> bytes:
    output = BytesIO()
    figure.savefig(output, format="pdf", metadata={"CreationDate": None})
    return output.getvalue()


def main(*, destination: Path = FIGURES) -> None:
    """Write the two beamtime figures and the standalone kinetic fit panel.

    Parameters
    ----------
    destination
        Existing directory for the three PDF exports.

    """
    grid = _read_medians(MEDIANS)
    with mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 9,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.linewidth": 1.15,
            "pdf.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.it": "sans:italic",
            "mathtext.bfit": "sans:italic:bold",
            "mathtext.rm": "sans:bold",
            "mathtext.default": "rm",
        },
    ):
        heatmaps = _pdf(_heatmaps(grid))
        with mpl.rc_context({"axes.linewidth": 2, "xtick.major.width": 2, "ytick.major.width": 2}):
            ratio = _pdf(_ratio_plot(grid))
    combined = _replace_panel(COMBINED, ratio)
    (destination / "beamtime_analysis.pdf").write_bytes(heatmaps)
    (destination / "riso_vs_fit.pdf").write_bytes(ratio)
    (destination / COMBINED.name).write_bytes(combined)


if __name__ == "__main__":
    main()

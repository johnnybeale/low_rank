"""rebuild figures 2 and 3 with python -m paper.scripts.wilson_main_figures."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeAlias

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ticker import LogLocator, NullFormatter
from numpy.typing import NDArray
from scipy.linalg import expm  # type: ignore[import-untyped]  # SciPy ships without stubs.

from .matched_populations import matched_populations

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D

Values: TypeAlias = NDArray[np.float64]
Row: TypeAlias = dict[str, str]
Quartiles: TypeAlias = tuple[float, float, float]
PAPER: Final = Path(__file__).resolve().parents[1]
KINETICS: Final = PAPER.parent / "pdb_modelling" / "wilson_kinetics"
DESIGN: Final = KINETICS.with_name("wilson_design")
MODEL: Final = "uniform"
REPLICATES: Final = 10
OCCUPANCIES: Final = (5, 10, 15, 20, 30, 50)
DELAYS: Final = (6, 8, 10, 14, 20, 28, 40)
RESOLUTIONS: Final = (1.0, 1.5, 2.0, 2.5, 3.0)
TIMES: Final = np.logspace(-10, -1, 300)
STATES: Final = ("dark", "I1", "I2", "I3", "I4", "I5")
STATE_COLOURS: Final = ("#3169d6", "#4b9de5", "#75d2e9", "#91d480", "#718c5b", "#364122")
RESOLUTION_COLOURS: Final = ("#fe9a00", "#e25a29", "#7e0d00", "#934dc9", "#6a89ff")
INPUT_COLOURS: Final = ("#8c510a", "#5ab4ac", "#1b665d")
INPUT_MARKERS: Final = ("o", "s", "^")
INPUTS: Final = (("fofo", "dF", "dI"), ("qfofo", "dF_sigma", "dI_sigma"))
LABELS: Final = (r"F$_{\mathrm{o}}$–F$_{\mathrm{o}}$", "ΔF", "ΔI")
WEIGHTED_LABELS: Final = (r"$q$" + LABELS[0], "ΔF/σ", "ΔI/σ")
LIFETIME_LABEL: Final = "pooled lifetime\nerror (%)"
POPULATION_LABEL: Final = "molecules in\nwrong state (%)"
# The manuscript's original Prism layouts use points for panel and page dimensions.
POINTS_PER_INCH: Final = 72
INPUT_PAGE: Final = (688, 566)
DESIGN_PAGE: Final = (729, 542)
PANEL_SIZE: Final = (251, 167)
POINT_SIZE: Final = 9.5


class FigureDataError(ValueError):
    """A Wilson B source table or example does not describe the expected series."""


@dataclass(frozen=True)
class _Condition:
    metric: str
    input_name: str
    resolution: float
    occupancy: int = 30
    delays: int = 28


Summary: TypeAlias = dict[_Condition, Quartiles]


def _rows(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] == MODEL and row.get("scale", "1") == "1":
                yield row


def _summaries() -> Summary:
    # The kinetics table contains step and sorted decay errors. The delay sweep
    # records only sorted decay errors. Both include the same 30%, 28-delay runs.
    results: Summary = {}
    for path in (KINETICS / "medians.csv", DESIGN / "grid_medians.csv"):
        for row in _rows(path):
            key = _Condition(
                row.get("metric", "decay_error_pct"),
                row["input"],
                float(row["resolution"]),
                occupancy=int(row.get("occupancy_pct", "30")),
                delays=int(row.get("delays", "28")),
            )
            low, median, high = (
                float(row["q25_pct"]),
                float(row["median_pct"]),
                float(row["q75_pct"]),
            )
            if int(row["n"]) != REPLICATES or not 0 < low <= median <= high < np.inf:
                msg = f"Invalid quartiles or replicate count for {key} in {path}"
                raise FigureDataError(msg)
            quartiles = (low, median, high)
            if key in results and not np.allclose(results[key], quartiles, rtol=1e-10, atol=0):
                msg = f"Inconsistent quartiles for {key} in {path}"
                raise FigureDataError(msg)
            results.setdefault(key, quartiles)
    return results


def _example(row: Row) -> tuple[Values, Values]:
    """Propagate matched and true populations on the grid used to score Fig. 3c,d."""
    with np.load(DESIGN / f"example_{row['panel']}.npz", allow_pickle=False) as fit:
        if (
            bool(fit["failed"])
            or str(fit["b_model"]) != MODEL
            or int(fit["seed"]) != int(row["seed"])
            or str(fit["donor"]) != row["donor"]
            or fit["t"].size != int(row["delays"])
            or not np.isclose(float(fit["occupancy"]) * 100, float(row["occupancy_pct"]))
            or not np.isclose(float(fit["resolution"]), float(row["resolution"]))
        ):
            msg = f"Inconsistent population example for {row['panel']}"
            raise FigureDataError(msg)
        rates = 1 / fit["tau_true"]
        matrix = np.diag(rates, k=-1) - np.diag(np.append(rates, 0.0))
        truth = np.asarray(expm(TIMES[:, None, None] * matrix)[:, :, 0], dtype=float).T
        fitted = matched_populations(fit, TIMES)
        log_ratios = np.log(rates / fit["K"].diagonal(offset=-1))
        step_error = 100 * np.expm1(np.sqrt(np.mean(log_ratios**2)))
        population_error = 100 * np.mean(np.abs(fitted - truth).sum(axis=0)) / 2
        if not np.allclose(
            (step_error, population_error),
            (float(row["step_error_pct"]), float(row["population_error_pct"])),
            rtol=1e-8,
            atol=0,
        ):
            msg = f"Curve and reported errors differ for {row['panel']}"
            raise FigureDataError(msg)
        return truth, fitted


def _page(size: tuple[int, int]) -> Figure:
    return Figure(figsize=(size[0] / POINTS_PER_INCH, size[1] / POINTS_PER_INCH))


def _panel(fig: Figure, index: int, title: str) -> Axes:
    width, height = fig.get_size_inches() * POINTS_PER_INCH
    row, column = divmod(index, 2)
    inputs = round(height) == INPUT_PAGE[1]
    bottom = ((351, 88) if inputs else (330, 56))[row]
    baseline = ((547, 281) if inputs else (523, 250))[row]
    fig.text(
        (5 + 350 * column) / width,
        baseline / height,
        rf"($\mathit{{{'abcd'[index]}}}$) {title}",
        fontsize=15.7,
    )
    ax = fig.add_axes(
        (
            (85 + 310 * column) / width,
            bottom / height,
            PANEL_SIZE[0] / width,
            PANEL_SIZE[1] / height,
        )
    )
    ax.tick_params(which="major", length=7, width=2, pad=2)
    ax.tick_params(axis="x", pad=5)
    ax.tick_params(which="minor", length=4, width=2)
    return ax


def _error_axis(ax: Axes, *, population: bool = False) -> None:
    lower = -2 if population else -1
    powers = np.arange(lower, lower + 5)
    ax.set_yscale("log")
    ax.set_ylim(10.0**lower, 10.0 ** (lower + 4))
    ax.set_yticks(10.0**powers, [rf"$\mathbf{{10^{{{power}}}}}$" for power in powers])
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(5.0,)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhline(10, color="black", linewidth=1, linestyle=(0, (0.05, 2.75)), zorder=0)


def _bars(ax: Axes, positions: Values, values: list[Quartiles]) -> Values:
    low, median, high = np.asarray(values).T
    ax.errorbar(
        positions,
        median,
        yerr=(median - low, high - median),
        fmt="none",
        ecolor="black",
        elinewidth=2,
        capsize=5,
        capthick=2,
        zorder=1,
    )
    return np.asarray(median, dtype=float)


def _input_figure(data: Summary) -> Figure:
    fig = _page(INPUT_PAGE)
    legend: list[Line2D] = []
    for index in range(4):
        population, weighted = divmod(index, 2)
        title = ("populations" if population else "lifetimes") + ", "
        ax = _panel(fig, index, title + ("weighted data" if weighted else "unweighted data"))
        _error_axis(ax, population=bool(population))
        ax.set_xlim(0.77, 3.23)
        ax.set_xticks(RESOLUTIONS, [f"{d:.1f}" for d in RESOLUTIONS])
        ax.set_xlabel("resolution (Å)")
        if not weighted:
            ax.set_ylabel(POPULATION_LABEL if population else LIFETIME_LABEL)
        metric = "population_error_pct" if population else "step_error_pct"
        for group, name in enumerate(INPUTS[weighted]):
            positions = np.asarray(RESOLUTIONS) + (group - 1) * 0.136
            median = _bars(ax, positions, [data[_Condition(metric, name, d)] for d in RESOLUTIONS])
            colour = INPUT_COLOURS[group]
            (line,) = ax.plot(
                positions,
                median,
                linestyle="none",
                marker=INPUT_MARKERS[group],
                markersize=POINT_SIZE,
                color=colour,
                markerfacecolor="none" if weighted else colour,
                markeredgewidth=2 if weighted else 0,
                label=(WEIGHTED_LABELS if weighted else LABELS)[group],
            )
            if not population:
                legend.append(line)
    fig.legend(
        handles=[legend[i] for i in (0, 3, 1, 4, 2, 5)],
        loc="lower center",
        ncols=6,
        handlelength=1,
        handletextpad=0.5,
        columnspacing=0.9,
        borderaxespad=0.5,
        borderpad=0,
        fontsize=16,
    )
    return fig


def _design_figure(data: Summary) -> Figure:
    fig = _page(DESIGN_PAGE)
    for index, grid in enumerate((OCCUPANCIES, DELAYS)):
        title = (
            "influence of occupancy (28 delays)",
            "influence of number of delays (30 % occupancy)",
        )
        ax = _panel(fig, index, title[index])
        _error_axis(ax)
        if index == 0:
            ax.set_ylabel(LIFETIME_LABEL)
            ax.set_xlabel(r"occupancy ($\mathbfit{b}$, %)")
            ax.set_xlim(0, 60)
            ax.set_xticks([0, 20, 40, 60])
            ax.set_xticks([10, 30, 50], minor=True)
        else:
            ax.set_xlabel("no. of delays")
            ax.set_xlim(0, 50)
            ax.set_xticks(np.arange(0, 51, 10))
            ax.set_xticks(np.arange(5, 50, 5), minor=True)
        for d, colour in reversed(tuple(zip(RESOLUTIONS, RESOLUTION_COLOURS, strict=True))):
            values = [
                data[_Condition("decay_error_pct", "qfofo", d, occupancy=x)]
                if index == 0
                else data[_Condition("decay_error_pct", "qfofo", d, delays=x)]
                for x in grid
            ]
            positions = np.asarray(grid, dtype=float)
            median = _bars(ax, positions, values)
            ax.plot(
                positions,
                median,
                "o-",
                color=colour,
                markersize=POINT_SIZE,
                markeredgewidth=0,
                label=f"{d:.1f} Å",
            )
        if index == 1:
            ax.legend(loc="center left", bbox_to_anchor=(1.04, 0.52), reverse=True)
    examples = {r["panel"]: r for r in _rows(DESIGN / "examples.csv")}
    # The stored examples follow the original numbering, before the figures were consolidated.
    for column, panel in enumerate(("4c", "4d")):
        row = examples[panel]
        truth, fitted = _example(row)
        ax = _panel(fig, column + 2, f"{float(row['step_error_pct']):.0f} % lifetime error example")
        ax.set_xscale("log")
        ax.set_xlim(5e-11, 5e-1)
        ticks = np.arange(-10, 0, 2)
        ax.set_xticks(10.0**ticks, [rf"$\mathbf{{10^{{{n}}}}}$" for n in ticks])
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=24))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("time (s)")
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0.1, 0.9, 5), minor=True)
        if column == 0:
            ax.set_ylabel("normalised population")
        targets = ax.plot(TIMES, truth.T, color="black", linestyle=(0, (3, 2.2)), clip_on=False)
        for curve, colour, name in zip(fitted, STATE_COLOURS, STATES, strict=True):
            ax.plot(TIMES, curve, color=colour, label=name, clip_on=False)
        if column == 1:
            handles, _ = ax.get_legend_handles_labels()
            targets[0].set_label("truth")
            ax.legend(
                handles=[*handles, targets[0]], loc="center left", bbox_to_anchor=(1.04, 0.46)
            )
    return fig


def _write_figures(directory: Path) -> None:
    data = _summaries()
    fonts = FontProperties(family=["Arial", "Liberation Sans", "DejaVu Sans"])
    font = FontProperties(fname=findfont(fonts)).get_name()
    with mpl.rc_context(
        {
            "font.family": font,
            "font.size": 13,
            "mathtext.fontset": "custom",
            "mathtext.rm": font,
            "mathtext.bf": f"{font}:bold",
            "mathtext.it": f"{font}:italic",
            "mathtext.bfit": f"{font}:bold:italic",
            "axes.labelsize": 15,
            "axes.labelweight": "bold",
            "axes.linewidth": 2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelpad": 5,
            "lines.linewidth": 2,
            "lines.dash_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 14,
            "legend.handlelength": 1.1,
            "legend.handletextpad": 0.6,
            "legend.labelspacing": 0.7,
            "pdf.fonttype": 42,
        }
    ):
        for draw, filename in (
            (_input_figure, "data-type_comp.pdf"),
            (_design_figure, "variable-tests.pdf"),
        ):
            fig = draw(data)
            for ax in fig.axes:
                for label in ax.get_xticklabels() + ax.get_yticklabels():
                    label.set_fontweight("bold")
            fig.savefig(directory / filename, metadata={"CreationDate": None})


if __name__ == "__main__":
    _write_figures(PAPER / "figures")

"""build figure S1 from the paired uncertainty sweep"""

from __future__ import annotations

import json
from math import isclose, isfinite
from pathlib import Path
from typing import Final, TypeAlias

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

PAPER: Final = Path(__file__).resolve().parents[1]
SWEEP: Final = PAPER / "si" / "uniform_errorfree"
FIGURE: Final = PAPER / "figures" / "sup-error-free-dtypes.pdf"
RESOLUTIONS: Final = (1.0, 1.5, 2.0, 2.5, 3.0)
FLOORS: Final = (0.0, 0.05)
ERROR_THRESHOLD: Final = 10.0  # Per cent.
FIGURE_INCHES: Final = (6.7, 3.7)
INPUTS: Final = (
    ("fofo", "$F_\\mathrm{o}$\N{EN DASH}$F_\\mathrm{o}$", "o", "#945000", -0.13),
    ("dF", r"$\Delta F$", "s", "#55b4ae", 0.0),
    ("dI", r"$\Delta I$", "^", "#12695e", 0.13),
)
METRICS: Final = (
    ("lifetime_err_pct", "lifetimes", "pooled lifetime\nerror (%)", (0.3, 4000.0)),
    ("wrong_state_pct", "populations", "molecules in\nwrong state (%)", (0.05, 100.0)),
)
TITLES: Final = ("standard tolerance", "relaxed tolerance")
RunKey: TypeAlias = tuple[str, float, float]
Errors: TypeAlias = dict[RunKey, dict[str, float]]


class InvalidSweepError(ValueError):
    """The sweep does not contain one comparable result per plotted condition."""


def _paired_errors(source: Path) -> Errors:
    results: Errors = {}
    for resolution in RESOLUTIONS:
        path = source / f"{resolution:.1f}.json"
        series = json.loads(path.read_text(encoding="utf-8"))
        if (
            series["b_model"] != "uniform"
            or not isclose(series["d"], resolution)
            or not isfinite(series["b_parameter"])
            or series["b_parameter"] <= 0
            or series["seed"] != 0
        ):
            msg = f"Unexpected Wilson simulation in {path}"
            raise InvalidSweepError(msg)
        for row in series["runs"]:
            floor = float(row["eps"])
            key = (row["input"], resolution, floor)
            errors = {name: float(row[name]) for name, *_ in METRICS}
            if key in results or any(
                not isfinite(value) or value <= 0 for value in errors.values()
            ):
                msg = f"Duplicate or invalid result for {key} in {source}"
                raise InvalidSweepError(msg)
            if floor and not isclose(float(row["sigma_rel"]), floor):
                msg = f"Unexpected relative uncertainty for {key} in {source}"
                raise InvalidSweepError(msg)
            results[key] = errors
    expected = {
        (name, resolution, floor)
        for name, *_ in INPUTS
        for resolution in RESOLUTIONS
        for floor in FLOORS
    }
    if results.keys() != expected:
        msg = f"Missing or unexpected conditions in {source}: {results.keys() ^ expected}"
        raise InvalidSweepError(msg)
    return results


def _comparison(errors: Errors) -> Figure:
    figure = Figure(figsize=FIGURE_INCHES)
    axes = figure.subplots(nrows=len(METRICS), ncols=len(FLOORS), squeeze=False)
    figure.subplots_adjust(
        left=0.135,
        right=0.985,
        top=0.91,
        bottom=0.222,
        hspace=0.64,
        wspace=0.44,
    )
    for row, (metric, quantity, ylabel, limits) in enumerate(METRICS):
        for column, (floor, title) in enumerate(zip(FLOORS, TITLES, strict=True)):
            axis = axes[row, column]
            letter = "abcd"[row * len(FLOORS) + column]
            panel = "($" + letter + "$)"
            axis.set_title(f"{panel} {quantity}, {title}", loc="left", fontsize=9, pad=6)
            axis.set_yscale("log")
            axis.set_ylim(*limits)
            axis.yaxis.set_minor_locator(NullLocator())
            axis.axhline(ERROR_THRESHOLD, color="black", linestyle=":", linewidth=0.75)
            axis.set_ylabel(ylabel, fontsize=8.5, weight="bold")
            axis.set_xticks(RESOLUTIONS, [f"{value:.1f}" for value in RESOLUTIONS])
            axis.set_xlim(0.73, 3.27)
            axis.tick_params(labelsize=8, length=3.5, width=0.9)
            axis.spines[["top", "right"]].set_visible(False)
            if row == len(METRICS) - 1:
                axis.set_xlabel("resolution (Å)", fontsize=8.5, weight="bold")
            for name, label, marker, colour, offset in INPUTS:
                values = [errors[name, resolution, floor][metric] for resolution in RESOLUTIONS]
                if not all(limits[0] < value < limits[1] for value in values):
                    msg = f"Axis limits {limits} clip {metric} for {name} at floor {floor}"
                    raise InvalidSweepError(msg)
                axis.plot(
                    [resolution + offset for resolution in RESOLUTIONS],
                    values,
                    linestyle="none",
                    marker=marker,
                    markersize=5.5,
                    markeredgewidth=0,
                    color=colour,
                    label=label,
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncols=len(INPUTS),
        frameon=False,
        fontsize=9,
        handlelength=1,
        handletextpad=0.35,
        borderaxespad=0.2,
    )
    return figure


if __name__ == "__main__":
    with rc_context({"pdf.fonttype": 42}):
        _comparison(_paired_errors(SWEEP)).savefig(FIGURE, metadata={"CreationDate": None})

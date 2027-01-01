"""plot resolution dependence of the paired TtCarH decay fits"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, TypeAlias

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

from ..wilson.settings import BANDS
from .settings import MAIN
from .summarise import LIMIT, QUANTILES, ROOT, Condition, Groups, load_groups

if TYPE_CHECKING:
    from matplotlib.axes import Axes

LegendEntry: TypeAlias = tuple[str, str, str, str, Literal["--", "-"]]
MODELS: Final[tuple[LegendEntry, ...]] = (
    ("original", "Original", "#646d79", "s", "--"),
    ("uniform", "Uniform B", "#00746a", "o", "-"),
    ("proportional", "Proportional B", "#b84a20", "D", "-"),
)
INK: Final = "#152a3b"
SECONDARY: Final = "#42596b"
LOW_OCCUPANCY: Final = 10
RESOLUTIONS: Final = np.asarray(list(BANDS))
OFFSET: Final = 0.047
TICKS: Final = (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)


def _panel(axis: Axes, groups: Groups, occupancy: int) -> None:
    maximum = 0.0
    minimum = np.inf
    for offset, (model, _, colour, marker, style) in zip((-OFFSET, 0, OFFSET), MODELS, strict=True):
        entries = [
            groups[Condition(model, occupancy, d, "qfofo", "decay_error_pct")] for d in RESOLUTIONS
        ]
        lower, median, upper = np.quantile(entries, QUANTILES, axis=1)
        minimum = min(minimum, float(lower.min()))
        maximum = max(maximum, float(upper.max()))
        axis.errorbar(
            RESOLUTIONS + offset,
            median,
            yerr=(median - lower, upper - median),
            color=colour,
            marker=marker,
            linestyle=style,
            linewidth=1.65,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.8,
            capsize=3.1,
            elinewidth=1.1,
            zorder=4,
        )
    bottom, top = minimum / 1.55, max(maximum * 1.48, LIMIT * 1.3)
    axis.set(yscale="log", ylim=(bottom, top), xlim=(0.85, 3.15))
    axis.yaxis.set_major_locator(FixedLocator([x for x in TICKS if bottom < x < top]))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}%"))
    axis.set_xticks(RESOLUTIONS, [f"{value:.1f}" for value in RESOLUTIONS])
    axis.tick_params(axis="both", length=0, colors=SECONDARY, labelsize=10, pad=7)
    axis.set_xlabel("Resolution limit (Å)", fontsize=11, color=SECONDARY, labelpad=9)
    axis.set_title(
        f"{occupancy}% occupancy", loc="left", fontsize=14, fontweight="bold", color=INK, pad=12
    )
    axis.grid(axis="y", color="#dee4e7", linewidth=0.75, zorder=0)
    axis.axhline(LIMIT, color=INK, linestyle=(0, (2, 3)), linewidth=1.0, zorder=2)
    for spine in axis.spines.values():
        spine.set_visible(False)


def _plot(groups: Groups) -> Figure:
    figure = Figure(figsize=(11, 5.4), facecolor="white")
    figure.text(
        0.054,
        0.90,
        "Lifetime recovery from q-weighted difference maps",
        color=INK,
        fontsize=19,
        fontweight="bold",
    )
    figure.text(
        0.055,
        0.839,
        "TtCarH   /   28 delays   /   Median pooled error in five sorted decay lifetimes",
        color=SECONDARY,
        fontsize=11,
    )
    handles = [
        Line2D(
            [0],
            [0],
            color=colour,
            marker=marker,
            linestyle=style,
            label=label,
            markersize=5,
            linewidth=1.6,
        )
        for _, label, colour, marker, style in MODELS
    ]
    figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.045, 0.804),
        ncol=3,
        frameon=False,
        fontsize=10.5,
        labelcolor=INK,
    )
    left, right = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.089, right=0.971, top=0.635, bottom=0.193, wspace=0.26)
    _panel(left, groups, MAIN)
    _panel(right, groups, LOW_OCCUPANCY)
    figure.text(
        0.055,
        0.038,
        "Bars show the interquartile range across ten seeds. The dotted line marks 10% error. Vertical scales differ between panels.",
        color=SECONDARY,
        fontsize=9.2,
    )
    return figure


if __name__ == "__main__":
    with mpl.rc_context({"font.family": "DejaVu Sans", "axes.axisbelow": True}):
        _plot(load_groups(ROOT / "scores.csv")).savefig(ROOT / "resolution.png", dpi=170)

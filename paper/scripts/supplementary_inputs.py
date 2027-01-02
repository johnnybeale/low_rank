"""plot figure S2 and the full set of kinetic fits from section 3.2."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeAlias
from zipfile import ZipFile

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from numpy.typing import NDArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes

FloatArray: TypeAlias = NDArray[np.float64]
Condition: TypeAlias = tuple[str, float]
PAPER: Final = Path(__file__).resolve().parents[1]
RUNS: Final = PAPER.parent / "pdb_modelling" / "wilson_kinetics" / "replicates.zip"
MODEL: Final = "uniform"
OCCUPANCY: Final = 0.30
# The repository PDF follows the order of inputs in Section 3.2.
INPUTS: Final = ("fofo", "dF", "dI", "qfofo", "dF_sigma", "dI_sigma")
RESOLUTIONS: Final = (1.0, 1.5, 2.0, 2.5, 3.0)
# The two variable transition sets, a high-resolution control and a matched map comparison.
SELECTED: Final = (("dI", 1.0), ("dI", 2.5), ("dI", 3.0), ("qfofo", 3.0))
INPUT_LABELS: Final = {"dI": r"$\Delta I$", "qfofo": r"$qF_{\mathrm{o}}$–$F_{\mathrm{o}}$"}
TITLES: Final = ("(a)  Population", "(b)  Lifetime error (%)", "(c)  Transitions")
STATES: Final = ("D", "I1", "I2", "I3", "I4", "I5")
COLOURS: Final = ("#677079", "#236bcc", "#d45b29", "#00816b", "#b47b00", "#bf397c")
REPLICATES: Final = 10
DELAYS: Final = 28
RATE_CUTOFF: Final = 0.05  # Fraction of the slowest decay rate, Appendix B.2.
TOLERANCE: Final = 10  # Per cent
ERROR_LIMIT: Final = 50  # Per cent
DISPLAY_MARGIN: Final = 5  # Leave space for off-scale markers.
MISSING_OFFSET: Final = 8  # Separate crosses from upward triangles.
INK: Final = "#172e42"
RULE: Final = "#bbc7cf"


class InvalidFitError(ValueError):
    """An archived fit is incomplete or belongs to a different experiment."""


@dataclass(frozen=True, kw_only=True)
class _Layout:
    height: float
    left: float
    top: float
    bottom: float
    wspace: float
    hspace: float
    title_y: float


FULL_PAGE: Final = _Layout(
    height=6.45,
    left=0.115,
    top=0.89,
    bottom=0.07,
    wspace=0.30,
    hspace=0.28,
    title_y=0.927,
)
SELECTED_PAGE: Final = _Layout(
    height=5.80,
    left=0.15,
    top=0.865,
    bottom=0.087,
    wspace=0.32,
    hspace=0.31,
    title_y=0.91,
)


def _read_runs(input_name: str, resolution: float) -> dict[str, FloatArray]:
    keys = ("t", "P", "Pkin", "K", "tau", "tau_true")
    arrays: dict[str, list[FloatArray]] = {key: [] for key in keys}
    with ZipFile(RUNS) as archive:
        for seed in range(REPLICATES):
            path = f"runs/{MODEL}/b30/{input_name}_{resolution:.1f}_{seed}.npz"
            with np.load(BytesIO(archive.read(path)), allow_pickle=False) as run:
                if (
                    run["failed"]
                    or run["P"].shape != (len(STATES), DELAYS)
                    or run["b_model"].item() != MODEL
                    or run["seed"].item() != seed
                    or not np.isclose(run["occupancy"], OCCUPANCY)
                    or not np.isclose(run["resolution"], resolution)
                ):
                    msg = f"Incomplete or mismatched population fit in {path}"
                    raise InvalidFitError(msg)
                for key, values in arrays.items():
                    values.append(np.asarray(run[key], dtype=np.float64))
    data = {key: np.stack(values) for key, values in arrays.items()}
    for key in ("t", "Pkin", "tau_true"):
        if not np.all(data[key] == data[key][0]):
            msg = f"Inconsistent {key} across replicates for {input_name}, {resolution} Å"
            raise InvalidFitError(msg)
    return data


def _populations(
    ax: Axes,
    data: dict[str, FloatArray],
    resolution: float,
    *,
    input_label: str = "",
) -> None:
    time = data["t"][0]
    for state, colour in enumerate(COLOURS):
        ax.plot(time, data["P"][:, state].T, color=colour, linewidth=0.6, alpha=0.55)
    ax.plot(time, data["Pkin"][0].T, color="black", linewidth=0.65, dashes=(2, 2))
    ax.set_xscale("log")
    ax.set(xticks=[1e-10, 1e-7, 1e-4, 1e-1], xlim=(time[0], time[-1]), ylim=(-0.03, 1.03))
    ax.set_yticks([0, 0.5, 1], labels=["0", "0.5", "1"])
    ax.text(
        -0.31 if input_label else -0.28,
        0.5,
        f"{input_label}\n{resolution:.1f} Å" if input_label else f"{resolution:.1f} Å",
        transform=ax.transAxes,
        va="center",
        ha="center",
        rotation=0 if input_label else 90,
        weight="bold",
        fontsize=7.5 if input_label else 8,
    )


def _lifetime_errors(ax: Axes, data: dict[str, FloatArray]) -> None:
    # A fitted decay lifetime is not necessarily the lifetime of a particular step.
    rates = np.diagonal(data["K"], offset=-1, axis1=1, axis2=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        errors = 100 * (1 / (rates * data["tau_true"]) - 1)
    steps = np.arange(1, len(STATES))
    positions = steps + np.linspace(-0.31, 0.31, REPLICATES)[:, None]
    ax.axhspan(-TOLERANCE, TOLERANCE, color="#dcefe7", linewidth=0)
    ax.axhline(0, color="#7b9a92", linewidth=0.5)
    inside = (rates > 0) & (np.abs(errors) <= ERROR_LIMIT)
    ax.scatter(positions[inside], errors[inside], s=5, color=INK, linewidths=0)
    for sign, marker in ((1, "^"), (-1, "v")):
        outside = (rates > 0) & (errors * sign > ERROR_LIMIT)
        ax.scatter(
            positions[outside],
            np.full(outside.sum(), sign * ERROR_LIMIT),
            marker=marker,
            s=9,
            color="#b2521b",
            linewidths=0,
        )
    # Keep missing steps distinct from adjacent off-scale lifetimes at the same step.
    missing = rates <= 0
    missing_height = ERROR_LIMIT + MISSING_OFFSET
    ax.scatter(
        positions[missing],
        np.full(missing.sum(), missing_height),
        marker="x",
        color="#a40035",
        s=8,
        linewidths=0.8,
    )
    limit = ERROR_LIMIT + DISPLAY_MARGIN
    ax.set(
        xlim=(0.5, len(STATES) - 0.5),
        xticks=steps,
        ylim=(-limit, missing_height + DISPLAY_MARGIN),
        yticks=[-ERROR_LIMIT, 0, ERROR_LIMIT],
    )


def _recovered_transitions(data: dict[str, FloatArray]) -> NDArray[np.bool_]:
    thresholds = RATE_CUTOFF / data["tau"].max(axis=1)
    off_diagonal = ~np.eye(len(STATES), dtype=bool)
    return (data["K"] > thresholds[:, None, None]) & off_diagonal


def _transitions(ax: Axes, data: dict[str, FloatArray]) -> None:
    # K[j, i] is the rate from i to j. Put the source state on the vertical axis.
    counts = _recovered_transitions(data).sum(axis=0).T
    ax.imshow(counts, cmap="Blues", vmin=0, vmax=REPLICATES, interpolation="none")
    for row, column in zip(*np.nonzero(counts), strict=True):
        count = counts[row, column]
        ax.text(
            column,
            row,
            str(count),
            ha="center",
            va="center",
            fontsize=6.4,
            color="white" if count > REPLICATES / 2 else INK,
        )
    ax.set_xticks(range(len(STATES)), labels=STATES)
    ax.set_yticks(range(len(STATES)), labels=STATES)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=1.5, labelsize=6.6)
    ax.spines[:].set_visible(False)


def _input_page(conditions: tuple[Condition, ...]) -> Figure:
    mixed_inputs = len({name for name, _ in conditions}) > 1
    layout = SELECTED_PAGE if mixed_inputs else FULL_PAGE
    figure = Figure(figsize=(5.64, layout.height))
    grid = figure.add_gridspec(
        len(conditions),
        len(TITLES),
        width_ratios=(1.85, 1.3, 0.91),
        left=layout.left,
        right=0.99,
        top=layout.top,
        bottom=layout.bottom,
        wspace=layout.wspace,
        hspace=layout.hspace,
    )
    for row, (input_name, resolution) in enumerate(conditions):
        data = _read_runs(input_name, resolution)
        population, error, counts = (
            figure.add_subplot(grid[row, col]) for col in range(len(TITLES))
        )
        label = INPUT_LABELS[input_name] if mixed_inputs else ""
        _populations(population, data, resolution, input_label=label)
        _lifetime_errors(error, data)
        _transitions(counts, data)
        last_row = row == len(conditions) - 1
        for ax in (population, error):
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(length=2, width=0.5, pad=2, labelbottom=last_row)
        if row == 0:
            for ax, title in zip((population, error, counts), TITLES, strict=True):
                figure.text(
                    ax.get_position().x0, layout.title_y, title, weight="bold", fontsize=7.8
                )
        if row and input_name != conditions[row - 1][0]:
            divider_y = population.get_position().y1 + 0.025
            figure.add_artist(Line2D([0.015, 0.99], [divider_y, divider_y], color=RULE, lw=0.6))
        if last_row:
            population.set_xlabel("Delay (s)")
            error.set_xlabel("Reaction step")
    handles = [Line2D([], [], color=c, linewidth=1.8) for c in COLOURS]
    handles.append(Line2D([], [], color="black", linewidth=0.8, dashes=(2, 2)))
    figure.legend(
        handles,
        ["Dark (D)", *STATES[1:], "True"],
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        columnspacing=1.5,
        handlelength=1.6,
    )
    return figure


def _write_figures(directory: Path) -> None:
    with mpl.rc_context(
        {
            "font.size": 7.2,
            "axes.linewidth": 0.55,
            "axes.edgecolor": RULE,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
        }
    ):
        _input_page(SELECTED).savefig(
            directory / "sup-selected.pdf", metadata={"CreationDate": None}
        )
        with PdfPages(directory / "sup-inputs.pdf", metadata={"CreationDate": None}) as pdf:
            for name in INPUTS:
                pdf.savefig(_input_page(tuple((name, d) for d in RESOLUTIONS)))


if __name__ == "__main__":
    _write_figures(PAPER / "figures")

"""rebuild figure 1 from the deposited data with python -m paper.scripts.ta_figure"""

from __future__ import annotations

from csv import reader

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from . import Array, InvalidSpectraError, align, factorise
from .settings import (
    DECAY_COLOURS,
    DELAY_TICKS,
    DISPLAYED_VALUES,
    FIGURE_INCHES,
    FIGURES,
    RANK,
    STATE_COLOURS,
    STATES,
    TABLES,
    WAVELENGTH_TICKS,
)


def _table(name: str, *, wavelengths: Array | None = None) -> Array:
    table = np.loadtxt(TABLES / f"{name}.csv", delimiter=",", skiprows=1, ndmin=2)
    if not np.isfinite(table).all():
        msg = f"Non-finite values in {name}"
        raise InvalidSpectraError(msg)
    if wavelengths is not None and not np.array_equal(table[:, 0], wavelengths):
        msg = f"Wavelengths in {name} do not match the simulated data"
        raise InvalidSpectraError(msg)
    return table


def _save(name: str, **columns: Array) -> None:
    np.savetxt(
        TABLES / f"{name}.csv",
        np.column_stack(tuple(columns.values())),
        delimiter=",",
        fmt="%.10g",
        header=",".join(columns),
        comments="",
    )


def _axes(figure: Figure, column: int, bottom: float, height: float, title: str) -> Axes:
    axes = figure.add_axes((0.09 + column * 0.493, bottom, 0.399, height))
    axes.tick_params(labelsize=8, length=3)
    axes.set_title(title, loc="left", fontsize=10, pad=6)
    axes.set_xticks(WAVELENGTH_TICKS)
    axes.set_xlim(WAVELENGTH_TICKS[0], WAVELENGTH_TICKS[-1])
    axes.set_xlabel(r"$\lambda$ (nm)", fontsize=9)
    return axes


def _heatmap(figure: Figure, wavelengths: Array, delays: Array, difference: Array) -> None:
    axes = _axes(figure, 0, 0.761, 0.199, r"($a$) Simulated data, normalised $\Delta A$")
    image = axes.pcolormesh(
        wavelengths,
        np.log10(delays),
        difference / np.abs(difference).max(),
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        rasterized=True,
        shading="nearest",
    )
    axes.set_yticks(np.log10(DELAY_TICKS), [str(value) for value in DELAY_TICKS])
    axes.set_ylabel("Delay (ps)", fontsize=9)
    colourbar = figure.colorbar(image, ax=axes, pad=0.04, aspect=16)
    colourbar.ax.tick_params(labelsize=7, length=2)


def _singular_values(axes: Axes, difference: Array) -> None:
    singular = np.linalg.svd(difference, compute_uv=False)
    relative = singular / singular[0]
    numbers = np.arange(1, len(relative) + 1, dtype=float)
    _save("fig1b_svd", component=numbers, singular_value=singular, relative=relative)
    gap = relative[RANK - 1] / relative[RANK]
    axes.set_yscale("log")
    axes.set_xlim(0.5, DISPLAYED_VALUES + 0.5)
    axes.set_ylim(0.001, 1.6)
    axes.set_xticks(numbers[:DISPLAYED_VALUES])
    axes.yaxis.set_minor_locator(NullLocator())
    axes.set_xlabel("Component", fontsize=9)
    axes.set_ylabel(r"$\sigma_i \,/\, \sigma_1$", fontsize=10)
    axes.grid(axis="y", color="0.9", linewidth=0.5)
    axes.plot(numbers[:DISPLAYED_VALUES], relative[:DISPLAYED_VALUES], color="0.55", lw=0.8)
    axes.plot(numbers[:RANK], relative[:RANK], "o", color=DECAY_COLOURS[2], ms=5)
    axes.plot(
        numbers[RANK:DISPLAYED_VALUES], relative[RANK:DISPLAYED_VALUES], "o", color="0.3", ms=3.5
    )
    top, bottom = relative[RANK - 1 : RANK + 1]
    axes.hlines(top, RANK, RANK + 2, lw=0.7, ls=":", color="0.4")
    axes.annotate(
        "",
        (RANK + 2, top),
        (RANK + 2, bottom),
        arrowprops={"arrowstyle": "<->", "color": "0.2", "lw": 0.9},
    )
    axes.text(RANK + 2.5, np.sqrt(top * bottom), f"{gap:.0f}×", fontsize=9, va="center")


def _decay(axes: Axes, wavelengths: Array) -> None:
    table = _table("fig1b_DAS", wavelengths=wavelengths)
    labels = ("0.494 ps", "40.5 ps", r"$\infty$")
    for curve, colour, label in zip(table[:, 1:].T, DECAY_COLOURS, labels, strict=True):
        axes.plot(wavelengths, curve, color=colour, label=label, lw=1.35)
    axes.axhline(0, color="0.25", lw=0.6, ls=":")
    axes.set_ylim(-1.2, 1.55)
    axes.set_ylabel("Amplitude", fontsize=9)
    axes.legend(
        loc="upper center",
        ncol=3,
        fontsize=7.5,
        frameon=False,
        handlelength=1.4,
        columnspacing=1,
        handletextpad=0.5,
    )


def _compare(axes: Axes, wavelengths: Array, estimate: Array, truth: Array) -> None:
    for index, (name, colour) in enumerate(zip(STATES, STATE_COLOURS, strict=True)):
        axes.plot(wavelengths, estimate[:, index], color=colour, lw=1.6, label=name)
    for index in range(RANK):
        axes.plot(
            wavelengths,
            truth[:, index],
            color="black",
            lw=0.8,
            ls="--",
            label="True" if index == 0 else None,
        )
    axes.legend(
        loc="upper center",
        ncol=4,
        fontsize=7.5,
        frameon=False,
        handlelength=1.5,
        columnspacing=1,
        handletextpad=0.5,
    )


def _nmf(axes: Axes, wavelengths: Array, difference: Array, reference: Array) -> None:
    ground = reference[:, -1]
    observed = difference + ground
    fits = factorise(observed)
    residual = observed - fits.reconstruction()
    rms = 100 * np.sqrt(np.mean(residual**2, axis=(1, 2))) / np.max(np.abs(difference))
    # The known spectra enter only after factorisation and calculation of the loss.
    truth = reference[:, 4:7] + ground[:, None]
    aligned = align(fits, truth)
    best = aligned[rms.argmin()]
    low, high = aligned.min(axis=0), aligned.max(axis=0)
    errors = 100 * np.linalg.norm(aligned - truth, axis=1) / np.linalg.norm(truth, axis=0)
    _save(
        "fig1d_starts",
        start=np.arange(1, len(rms) + 1, dtype=float),
        rms_pct=rms,
        **{f"error_{state}_pct": errors[:, i] for i, state in enumerate(STATES)},
    )
    columns = {"wavelength_nm": wavelengths}
    for index, (state, colour) in enumerate(zip(STATES, STATE_COLOURS, strict=True)):
        axes.fill_between(
            wavelengths, low[:, index], high[:, index], color=colour, alpha=0.32, lw=0
        )
        for label, values in (("best", best), ("min", low), ("max", high), ("true", truth)):
            columns[f"{label}_{state}"] = values[:, index]
    _save("fig1d_nmf", **columns)
    _compare(axes, wavelengths, best, truth)
    axes.set_ylabel("Absorbance", fontsize=9)
    axes.set_ylim(-0.04, 1.36)
    axes.set_yticks([0, 0.25, 0.5, 0.75, 1])


def _target(
    figure: Figure, column: int, wavelengths: Array, table: Array, title: str, residual_file: str
) -> None:
    axes = _axes(figure, column, 0.137, 0.187, title)
    _compare(axes, wavelengths, table[:, 1:4], table[:, 4:7])
    axes.set_ylim(-1.17, 1.58)
    axes.set_ylabel(r"$\Delta A$", fontsize=9)
    axes.set_xlabel("")
    axes.tick_params(labelbottom=False)
    axes.axhline(0, color="0.25", lw=0.6, ls=":")
    residual = _table(residual_file, wavelengths=wavelengths)
    strip = _axes(figure, column, 0.061, 0.061, "")
    strip.plot(wavelengths, residual[:, 1], color="black", lw=0.85)
    strip.plot(wavelengths, residual[:, 2], color=DECAY_COLOURS[1], lw=1, ls=":", zorder=3)
    strip.set_ylim(0, 2)
    strip.set_yticks([0, 1, 2])
    strip.set_ylabel("RMS (%)", fontsize=8)


def _main() -> None:
    # Keep the original input filenames so the existing simulation script still works.
    with (TABLES / "fig1a_data_matrix.csv").open(newline="", encoding="utf8") as source:
        wavelengths = np.array(
            [float(name.removesuffix("nm")) for name in next(reader(source))[1:]]
        )
    data = _table("fig1a_data_matrix")
    difference = np.ascontiguousarray(data[:, 1:])
    sequential = _table("fig1c_sequential_fit", wavelengths=wavelengths)
    reversible = _table("fig1d_reversible_fit", wavelengths=wavelengths)
    if not np.array_equal(sequential[:, 4:], reversible[:, 4:]):
        msg = "The two fits use different reference spectra"
        raise InvalidSpectraError(msg)
    figure = Figure(figsize=FIGURE_INCHES)
    _heatmap(figure, wavelengths, data[:, 0], difference)
    _singular_values(_axes(figure, 1, 0.761, 0.199, r"($b$) Singular values"), difference)
    _decay(_axes(figure, 0, 0.447, 0.199, r"($c$) Global decay fit"), wavelengths)
    _nmf(
        _axes(figure, 1, 0.447, 0.199, r"($d$) NMF of absolute spectra"),
        wavelengths,
        difference,
        reversible,
    )
    _target(
        figure,
        0,
        wavelengths,
        sequential,
        r"($e$) $A \rightarrow B \rightarrow C$",
        "fig1c_residual",
    )
    _target(
        figure,
        1,
        wavelengths,
        reversible,
        r"($f$) $A \rightleftarrows B \rightarrow C$, $k_{\mathrm{AB}}=k_{\mathrm{BA}}$",
        "fig1d_residual",
    )
    figure.savefig(FIGURES / "ta-example.pdf", dpi=400, metadata={"CreationDate": None})


if __name__ == "__main__":
    _main()

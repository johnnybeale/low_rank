"""render the cleaned TtCarH models and assemble supplementary figure S8.

Run from the repository root, with Gemmi, NumPy, Matplotlib and UCSF ChimeraX.
For example, using ChimeraX 1.10.1 on macOS:

    work=$(mktemp -d)
    python paper/scripts/carh_structures.py "$work" --prepare
    /Applications/ChimeraX-1.10.1.app/Contents/MacOS/ChimeraX --notools --exit "$work/views.cxc"
    python paper/scripts/carh_structures.py "$work"
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeAlias

import gemmi
import matplotlib as mpl
import matplotlib.image as mpimg
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes

PAPER: Final = Path(__file__).resolve().parents[1]
MODELS: Final = PAPER.parent / "pdb_modelling" / "states_clean"
STATES: Final = ("dark", "I1", "I2", "I3", "I4", "I5")
CHAINS: Final = "ABCD"
COLOURS: Final = ("#97a4b1", "#236bcc", "#d45b29", "#00816b", "#b47b00", "#bf397c")
POCKET: Final = "#148677"
COFACTOR: Final = "#cd7917"
INK: Final = "#172e42"
RMS_THRESHOLD: Final = 0.75  # Å, as in pdb_modelling/clean_states.py
MINIMUM_CHAINS: Final = 3
CSV_TOLERANCE: Final = 0.00501  # changed_residues.csv is rounded to 0.01 Å
VIEW_WIDTH: Final = 1100
VIEW_HEIGHT: Final = 990
PAGE_WIDTH: Final = 406.0  # Figure dimensions in printer's points at journal text width.
PANEL_GAP: Final = 12.0
PANEL_WIDTH: Final = (PAGE_WIDTH - 2 * PANEL_GAP) / 3
PANEL_HEIGHT: Final = PANEL_WIDTH * VIEW_HEIGHT / VIEW_WIDTH
ROW_PITCH: Final = 139.0
PAGE_HEIGHT: Final = 2 * ROW_PITCH
CARBON: Final = "C5\N{PRIME}"
DISTANCE_LABEL: Final = f"Co\N{EN DASH}{CARBON}"
FloatArray: TypeAlias = NDArray[np.float64]


class ModelMismatchError(ValueError):
    """The model coordinates or render disagree with the expected input."""


@dataclass(frozen=True)
class Comparison:
    """Store the highlighted residues and chain A distances."""

    residues: tuple[str, ...]
    distances: tuple[float | None, ...]


def _mean_positions(residue: gemmi.Residue) -> dict[str, FloatArray]:
    # Match the unweighted average over alternate positions used for model cleaning.
    positions: dict[str, list[list[float]]] = defaultdict(list)
    for atom in residue:
        positions[atom.name].append(atom.pos.tolist())
    return {name: np.mean(points, axis=0) for name, points in positions.items()}


def _displacement(first: gemmi.Residue, second: gemmi.Residue) -> float:
    dark = _mean_positions(first)
    state = _mean_positions(second)
    if not dark or dark.keys() != state.keys():
        msg = f"Atom names differ for {first} and {second}"
        raise ModelMismatchError(msg)
    shifts = np.stack([state[name] - point for name, point in dark.items()])
    return float(np.sqrt(np.mean(np.sum(shifts**2, axis=1))))


def _distance(model: gemmi.Model) -> float | None:
    ligands = {res.name: res for res in model["A"] if res.name in ("B12", "5AD")}
    if "5AD" not in ligands:
        return None
    cobalt = _mean_positions(ligands["B12"])["CO"]
    carbon = _mean_positions(ligands["5AD"])["C5'"]
    return float(np.linalg.norm(cobalt - carbon))


def _compare_models() -> Comparison:
    with (MODELS / "changed_residues.csv").open(newline="", encoding="utf-8") as stream:
        selected = {
            (row["state"], row["residue"]): [float(row[f"rms_{chain}"]) for chain in CHAINS]
            for row in csv.DictReader(stream)
        }
    residues = tuple(sorted({res for _, res in selected}, key=lambda res: int(res[3:])))
    models = [gemmi.read_structure(str(MODELS / f"{state}.cif"))[0] for state in STATES]
    distances = tuple(_distance(model) for model in models)
    if any(d is None for d in distances[:-1]) or distances[-1] is not None:
        msg = "Expected 5AD in chain A of dark through I4 only"
        raise ModelMismatchError(msg)
    reference = models[0]
    for name, model in zip(STATES[1:], models[1:], strict=True):
        for residue in residues:
            number = residue[3:]
            rms = np.array(
                [
                    _displacement(reference[chain][number][0], model[chain][number][0])
                    for chain in CHAINS
                ]
            )
            expected = selected.get((name, residue))
            if expected is None and not rms.any():
                continue
            if (
                expected is None
                or not np.allclose(rms, expected, atol=CSV_TOLERANCE, rtol=0)
                or np.count_nonzero(rms > RMS_THRESHOLD) < MINIMUM_CHAINS
            ):
                msg = f"Coordinate mismatch at {name} {residue}: {rms} vs {expected}"
                raise ModelMismatchError(msg)
    return Comparison(residues, distances)


def _commands(work: Path, comparison: Comparison) -> str:
    positions = ",".join(residue[3:] for residue in comparison.residues)
    corrin = ",".join(f"C{index}" for index in range(1, 20))
    size = f"width {VIEW_WIDTH} height {VIEW_HEIGHT} supersample 3"
    commands = [
        "windowsize 600 600",
        "camera ortho",
        "set bgColor white",
        "lighting soft depthCue false",
        *(f'open "{MODELS / state}.pdb"' for state in STATES),
        "hide atoms",
        "hide cartoons",
        "hide pseudobonds",
        "show #1/A cartoons",
        "color #1 #abbccc",
        f"color #1/A:{positions} {POCKET}",
        "show #1/A:B12,5AD atoms",
        f"color #1/A:B12,5AD {COFACTOR}",
        "style #1/A:B12,5AD stick",
        "size #1/A:B12,5AD stickRadius 0.25",
        "view orient",
        "turn x 140",
        "turn y 155",
        "turn z 55",
        "view",
        "zoom 1.31",
        f'save "{work}/dark.png" {size}',
        "hide cartoons",
        "hide atoms",
        "show /A:5AD atoms",
        f"show /A:B12@CO,N21,N22,N23,N24,{corrin} atoms",
        "show /A:131@CA,CB,CG,CD1,CD2,NE1,CE2,CE3,CZ2,CZ3,CH2 atoms",
        # The I5 model copies Trp131 from dark. Show those coordinates only once.
        "hide #6/A:131 atoms",
        "style stick",
        "size stickRadius 0.14",
        "size #1 stickRadius 0.105",
        *(f"color #{index} {colour}" for index, colour in enumerate(COLOURS, start=1)),
        "style /A:B12@CO sphere",
        "size /A:B12@CO atomRadius 0.46",
        "style /A:5AD@C5' sphere",
        "size /A:5AD@C5' atomRadius 0.32",
        # Fit the union once, without realigning any intermediate to its own binding site.
        "view orient",
        "turn x 166",
        "turn y 157",
        "view",
        "zoom 1.08",
        "hide #2-6 models",
    ]
    for index, state in enumerate(STATES[1:], start=2):
        commands.extend(
            [
                f"show #{index} models",
                f'save "{work}/{state}.png" {size}',
                f"hide #{index} models",
            ]
        )
    return "\n".join([*commands, "exit", ""])


def _key_atoms(ax: Axes) -> None:
    # Leader end points in the fixed projection of chain A in panel (b).
    labels = (
        ("Trp131", (0.386, 0.824), (0.055, 0.875)),
        (CARBON, (0.632, 0.616), (0.802, 0.695)),
        ("Co", (0.663, 0.259), (0.86, 0.122)),
        ("Adenosyl", (0.235, 0.350), (0.022, 0.183)),
    )
    for label, end, start in labels:
        ax.annotate(
            label,
            end,
            xytext=start,
            xycoords="axes fraction",
            va="center",
            arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.55, "shrinkB": 0},
        )


def _structures(figure: Figure, work: Path, comparison: Comparison) -> None:
    for index, (state, colour, distance) in enumerate(
        zip(STATES, COLOURS, comparison.distances, strict=True)
    ):
        row, column = divmod(index, 3)
        left = column * (PANEL_WIDTH + PANEL_GAP)
        top = PAGE_HEIGHT - row * ROW_PITCH
        ax = figure.add_axes(
            (
                left / PAGE_WIDTH,
                (top - 15 - PANEL_HEIGHT) / PAGE_HEIGHT,
                PANEL_WIDTH / PAGE_WIDTH,
                PANEL_HEIGHT / PAGE_HEIGHT,
            )
        )
        panel = mpimg.imread(work / f"{state}.png")
        if panel.shape[:2] != (VIEW_HEIGHT, VIEW_WIDTH):
            msg = f"Unexpected render dimensions for {state}: {panel.shape}"
            raise ModelMismatchError(msg)
        ax.imshow(panel, interpolation="none")
        ax.set_axis_off()
        header = (top - 9) / PAGE_HEIGHT
        figure.text(left / PAGE_WIDTH, header, f"({'abcdef'[index]})", weight="bold", fontsize=8)
        figure.text(
            (left + 16) / PAGE_WIDTH,
            header,
            "Dark" if index == 0 else state,
            weight="bold",
            fontsize=9,
            color=colour if index else INK,
        )
        separation = (
            f"{DISTANCE_LABEL}   {distance:.2f} Å" if distance is not None else "5AD unmodelled"
        )
        figure.text((left + PANEL_WIDTH) / PAGE_WIDTH, header, separation, ha="right")
        if index == 1:
            _key_atoms(ax)


def _assemble(work: Path, comparison: Comparison, destination: Path) -> None:
    with mpl.rc_context(
        {
            "font.size": 7.3,
            "text.color": INK,
            "pdf.fonttype": 42,
        }
    ):
        figure = Figure(figsize=(PAGE_WIDTH / 72, PAGE_HEIGHT / 72))
        _structures(figure, work, comparison)
        figure.savefig(
            destination,
            bbox_inches="tight",
            pad_inches=0.045,
            metadata={"CreationDate": None, "Title": "TtCarH models"},
        )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Working directory for the six renders")
    parser.add_argument("--prepare", action="store_true", help="Write the ChimeraX commands")
    options = parser.parse_args()
    work: Path = options.directory.resolve()
    comparison = _compare_models()
    if options.prepare:
        work.mkdir(exist_ok=True, parents=True)
        (work / "views.cxc").write_text(_commands(work, comparison), encoding="utf-8")
    else:
        _assemble(work, comparison, PAPER / "figures" / "sup-carh-structures.pdf")


if __name__ == "__main__":
    _main()

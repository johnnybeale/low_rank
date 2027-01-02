"""positive atomic displacement models for the CarH diffraction series"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path

import gemmi
import numpy as np
from numpy.typing import NDArray

from .settings import BANDS, PARAMETERS


class BFactorError(ValueError):
    """A physical B factor or the requested calibration is invalid."""


class BModel(StrEnum):
    """One common atomic B or one common multiplier for all six structures."""

    UNIFORM = auto()
    PROPORTIONAL = auto()


def atomic_b(structure: gemmi.Structure) -> NDArray[np.float64]:
    """Return the finite, positive isotropic B values in atom order.

    Raises
    ------
    BFactorError
        If anisotropic records could override the model or a site is invalid.
    """
    if len(structure) != 1:
        msg = f"Expected one model per state, got {len(structure)}"
        raise BFactorError(msg)
    values = []
    for site in structure[0].all():
        atom = site.atom
        if atom.aniso.nonzero() or not math.isfinite(atom.b_iso) or atom.b_iso <= 0:
            msg = f"Expected positive isotropic B at {site}, got {atom.b_iso} and {atom.aniso}"
            raise BFactorError(msg)
        values.append(atom.b_iso)
    if not values:
        msg = "Structure contains no atomic B factors"
        raise BFactorError(msg)
    return np.asarray(values, dtype=float)


@dataclass(frozen=True, kw_only=True)
class Calibration:
    """One positive common B in Å², or a dimensionless multiplier of the input Bs."""

    model: BModel
    resolution: float
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.model, BModel) or self.resolution not in BANDS:
            msg = f"Unsupported model {self.model!r} or resolution {self.resolution!r}"
            raise BFactorError(msg)
        if isinstance(self.value, bool) or not math.isfinite(self.value) or self.value <= 0:
            msg = f"Expected a finite positive {self.model} parameter, got {self.value!r}"
            raise BFactorError(msg)

    def apply(self, structure: gemmi.Structure) -> gemmi.Structure:
        """Return a recalibrated copy, leaving the supplied structure unchanged.

        The same multiplier applies to every state. Individual normalisation of
        each state would introduce artificial differences in the Bragg signal.
        """
        original = atomic_b(structure)
        result = structure.clone()
        values = (
            np.full_like(original, self.value)
            if self.model is BModel.UNIFORM
            else original * self.value
        )
        for site, value in zip(result[0].all(), values, strict=True):
            site.atom.b_iso = float(value)
        # Gemmi stores single-precision values. Also reject overflow or underflow on assignment.
        atomic_b(result)
        return result


def calibration(
    resolution: float, *, model: BModel = BModel.UNIFORM, table: Path = PARAMETERS
) -> Calibration:
    """Load a validated calibration for an exact resolution in Å.

    Raises
    ------
    BFactorError
        When the table has no unique matching row or the parameter is invalid.
    """
    with table.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if float(row["resolution"]) == resolution]
    if len(rows) != 1:
        msg = f"Expected one Wilson calibration at {resolution} Å, found {len(rows)}"
        raise BFactorError(msg)
    field = "uniform_b" if model is BModel.UNIFORM else "proportional_multiplier"
    return Calibration(model=model, resolution=resolution, value=float(rows[0][field]))

"""fit effective atomic B factors from relative Wilson slopes of the dark state"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Final, TypeAlias

import gemmi
import numpy as np
from numpy.typing import NDArray

from . import BFactorError, BModel, Calibration, atomic_b
from .settings import (
    BANDS,
    DONOR_DIR,
    DONORS_PER_LIMIT,
    FIT_TOLERANCE,
    LOW_RESOLUTION,
    MAXIMUM_MEAN,
    MINIMUM_MEAN,
    SHELL_COUNT,
)

optimise: Final = import_module("scipy.optimize")
Values: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class Reflections:
    """One crystal's spacings, measured or calculated intensities and symmetry factors."""

    spacing: Values
    intensity: Values
    epsilon: Values

    def __post_init__(self) -> None:
        if (
            self.spacing.ndim != 1
            or not self.spacing.size
            or any(
                array.shape != self.spacing.shape or not np.all(np.isfinite(array))
                for array in (self.spacing, self.intensity, self.epsilon)
            )
            or np.any(self.spacing <= 0)
            or np.any(self.epsilon <= 0)
        ):
            msg = "Expected matching finite reflection arrays with positive spacing and epsilon"
            raise BFactorError(msg)

    def log_profile(self, edges: Values) -> Values:
        """Calculate log mean I/epsilon per shell, retaining negative observations."""
        inverse_d2 = self.spacing**-2
        counts = np.histogram(inverse_d2, bins=edges)[0]
        sums = np.histogram(inverse_d2, bins=edges, weights=self.intensity / self.epsilon)[0]
        if np.any(counts == 0) or np.any(sums <= 0):
            msg = "Cannot fit an empty shell or a non-positive mean intensity"
            raise BFactorError(msg)
        profile: Values = np.log(sums / counts)
        return profile

    def intensity_ratio(self, resolution: float, *, high: float | None = None) -> float:
        """Return the mean outer-band intensity divided by the comparison-band mean."""
        boundary, start, end = BANDS[resolution]

        def _mean(lower: float, upper: float) -> float:
            values = self.intensity[(self.spacing >= lower) & (self.spacing < upper)]
            if not values.size or values.mean() <= 0:
                msg = f"No positive mean intensity for the band [{lower}, {upper}) Å"
                raise BFactorError(msg)
            return float(values.mean())

        return _mean(resolution if high is None else high, boundary) / _mean(start, end)


def donor_reflections(code: str) -> Reflections:
    """Read the donor's deposited intensities with finite, positive uncertainties."""
    path = DONOR_DIR / f"{code}-sf.cif.gz"
    block = gemmi.as_refln_blocks(gemmi.cif.read(str(path)))[0]
    intensity = np.asarray(block.make_float_array("intensity_meas"), dtype=float)
    sigma = np.asarray(block.make_float_array("intensity_sigma"), dtype=float)
    spacing = np.asarray(block.make_d_array(), dtype=float)
    epsilon = block.spacegroup.operations().epsilon_factor_array(block.make_miller_array())
    good = np.isfinite(intensity) & np.isfinite(spacing) & np.isfinite(sigma) & (sigma > 0)
    return Reflections(spacing[good], intensity[good], epsilon[good].astype(float))


@dataclass(frozen=True)
class Window:
    """Relative Wilson fit on a shared interval in reciprocal squared spacing."""

    edges: Values
    target: float

    def residual(self, sample: Reflections) -> float:
        """Return the model minus median donor B-equivalent slope in Å²."""
        return _slope_b(sample, self.edges) - self.target


def _slope_b(sample: Reflections, edges: Values) -> float:
    # The intercept absorbs the intensity scale. These are relative slopes,
    # without any claim that the raw slope gives an absolute atomic B.
    centres = (edges[:-1] + edges[1:]) / 2
    return -2 * float(np.polyfit(centres, sample.log_profile(edges), 1)[0])


def fit_window(
    donors: tuple[Reflections, ...],
    *,
    high: float,
    low: float = LOW_RESOLUTION,
    bins: int = SHELL_COUNT,
) -> Window:
    """Choose equal-width shells on the common measured support of three donors."""
    if len(donors) != DONORS_PER_LIMIT:
        msg = f"Expected {DONORS_PER_LIMIT} donors, got {len(donors)}"
        raise BFactorError(msg)
    high = max(high, *(float(d.spacing.min()) for d in donors))
    if not 0 < high < low or bins < 2:
        msg = f"Invalid resolution range {high}–{low} Å or bin count {bins}"
        raise BFactorError(msg)
    edges = np.linspace(low**-2, high**-2, bins + 1)
    return Window(edges, float(np.median([_slope_b(d, edges) for d in donors])))


@dataclass(frozen=True)
class DarkModel:
    """Dark-model inputs shared between trial atomic B values at one resolution."""

    resolution: float
    structure: gemmi.Structure
    indices: NDArray[np.int64]
    solvent: NDArray[np.complex128]
    spacing: Values
    epsilon: Values
    mean_b: float

    @classmethod
    def prepare(cls, structure: gemmi.Structure, *, resolution: float) -> DarkModel:
        """Calculate the fixed solvent term and geometry from the native dark model."""
        occupancies = [site.atom.occ for site in structure[0].all()]
        mean_b = float(np.average(atomic_b(structure), weights=occupancies))
        simulate = import_module("pdb_modelling.simulate")
        indices, solvent, _ = simulate.f_mask(structure, resolution=resolution)
        operations = structure.find_spacegroup().operations()
        epsilon = operations.epsilon_factor_array(indices.astype(np.int32)).astype(float)
        spacing = 1 / np.sqrt(simulate.inv_d2(structure.cell, indices))
        return cls(resolution, structure, indices, solvent, spacing, epsilon, mean_b)

    def sample(self, factors: NDArray[np.complex128]) -> Reflections:
        """Pair calculated intensities with the common dark-state Miller indices."""
        return Reflections(self.spacing, np.abs(factors) ** 2, self.epsilon)

    def predict(self, calibration: Calibration) -> Reflections:
        """Recalculate the atomic term, then add the unscaled solvent term."""
        if calibration.resolution != self.resolution:
            msg = f"Expected calibration at {self.resolution} Å, got {calibration.resolution}"
            raise BFactorError(msg)
        structure = calibration.apply(self.structure)
        simulate = import_module("pdb_modelling.simulate")
        indices, atoms = simulate.f_atoms(structure, resolution=self.resolution)
        if not np.array_equal(indices, self.indices):
            msg = "Atomic and solvent reflections do not match"
            raise BFactorError(msg)
        return self.sample(atoms + self.solvent)

    def fit(self, window: Window, *, model: BModel) -> Calibration:
        """Match the dark-state relative slope using strictly positive trial means.

        Returns
        -------
        Calibration
            A common atomic B or a multiplier shared by all states.

        Raises
        ------
        BFactorError
            If the supplied donors cannot be matched inside the positive search range.
        """

        def _trial(mean: float) -> Calibration:
            value = mean if model is BModel.UNIFORM else mean / self.mean_b
            return Calibration(model=model, resolution=self.resolution, value=float(value))

        def _objective(mean: float) -> float:
            return window.residual(self.predict(_trial(mean)))

        try:
            fitted = optimise.brentq(_objective, MINIMUM_MEAN, MAXIMUM_MEAN, xtol=FIT_TOLERANCE)
        except ValueError as error:
            msg = f"Could not fit {model} at {self.resolution} Å: {error}"
            raise BFactorError(msg) from error
        return _trial(fitted)

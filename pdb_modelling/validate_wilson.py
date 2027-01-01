"""calibrate and validate the two CarH models without running any kinetics"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Final, TypeAlias

import gemmi
import numpy as np
import structlog

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdb_modelling.validate_donor_errors import donor_rows
from pdb_modelling.wilson import (
    BFactorError,
    BModel,
    Calibration,
    atomic_b,
    calibration,
)
from pdb_modelling.wilson.fit import (
    DarkModel,
    Reflections,
    Window,
    donor_reflections,
    fit_window,
)
from pdb_modelling.wilson.settings import (
    ALTERNATE_LOW_RESOLUTION,
    BANDS,
    DIRECT_SAMPLE_SEED,
    DIRECT_SAMPLE_SIZE,
    MAX_DIRECT_ERROR,
    MAX_SLOPE_RESIDUAL,
    OUTER_QUANTILE,
    OUTPUT_DIR,
    ROOT,
    SHELL_COUNT,
    STATE_SET,
)

sweep: Final[ModuleType] = import_module("pdb_modelling.sweep")
log = structlog.get_logger()
Row: TypeAlias = Mapping[str, float | int | str]


@dataclass(frozen=True)
class _Check:
    parameters: Row
    fits: list[Row]


def _write(directory: Path, name: str, rows: Sequence[Row]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _fit_models(limit: float) -> _Check:
    codes = sweep.em.donors_for(limit)
    donors = tuple(donor_reflections(code) for code in codes)
    structure = gemmi.read_structure(str(ROOT / STATE_SET / "dark.cif"))
    structure.setup_entities()
    dark = DarkModel.prepare(structure, resolution=limit)
    boundary = BANDS[limit][0]
    windows = {
        "held": fit_window(donors, high=boundary),
        "full": fit_window(donors, high=limit),
        "wider": fit_window(donors, high=boundary, low=ALTERNATE_LOW_RESOLUTION),
        "coarser": fit_window(donors, high=boundary, bins=SHELL_COUNT // 2),
    }
    ratios = [donor.intensity_ratio(limit) for donor in donors]
    records: list[Row] = []
    parameters: dict[str, str | float] = {"resolution": limit, "donors": " ".join(codes)}
    for label, window in windows.items():
        for model in BModel:
            fit = dark.fit(window, model=model)
            sample = dark.predict(fit)
            residual = window.residual(sample)
            if not np.isfinite(residual) or abs(residual) > MAX_SLOPE_RESIDUAL:
                msg = f"Poor relative slope match at {limit} Å for {model} ({label}): {residual}"
                raise BFactorError(msg)
            if label == "held":
                field = "uniform_b" if model is BModel.UNIFORM else "proportional_multiplier"
                parameters[field] = fit.value
            records.append(
                dict(
                    resolution=limit,
                    model=model.value,
                    fit=label,
                    high=float(window.edges[-1] ** -0.5),
                    low=float(window.edges[0] ** -0.5),
                    bins=len(window.edges) - 1,
                    mean_b=fit.value if model is BModel.UNIFORM else fit.value * dark.mean_b,
                    residual_b=residual,
                    ratio=sample.intensity_ratio(limit),
                    donor_min=min(ratios),
                    donor_max=max(ratios),
                )
            )
        log.info("relative Wilson fits", resolution=limit, window=label)
    return _Check(parameters, records)


def _calibrate(directory: Path) -> None:
    checks = [_fit_models(limit) for limit in reversed(BANDS)]
    _write(directory, "fits.csv", [row for check in reversed(checks) for row in check.fits])
    _write(directory, "parameters.csv", [check.parameters for check in reversed(checks)])


def _profile_checks(limit: float, window: Window, series: dict[str, Reflections]) -> list[Row]:
    # Keep the same high-resolution cutoff across all five datasets even
    # when a deposited donor falls just short of the nominal resolution.
    high = max(limit, *(float(data.spacing.min()) for data in series.values()))
    boundary, start, end = BANDS[limit]
    outer_edges = np.array([boundary**-2, high**-2])
    reference_edges = np.array([end**-2, start**-2])
    rows: list[Row] = []
    for label, data in series.items():
        profile = data.log_profile(window.edges)
        outer = data.log_profile(outer_edges)
        reference = data.log_profile(reference_edges)
        rows.append(
            dict(
                resolution=limit,
                sample=label,
                high=high,
                ratio=data.intensity_ratio(limit, high=high),
                outer_over_fit_geomean=float(np.exp(outer[0] - profile.mean())),
                reference_over_fit_geomean=float(np.exp(reference[0] - profile.mean())),
                relative_b=window.residual(data),
            )
        )
    return rows


def _state_checks(
    treatment: Calibration,
    indices: np.ndarray[tuple[int, int], np.dtype[np.int64]],
    factors: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
    cell: gemmi.UnitCell,
) -> list[Row]:
    """Verify the FFT against an independent direct sum at high resolution."""
    inverse_d2 = sweep.em.inv_d2(cell, indices)
    outer = np.flatnonzero(inverse_d2 >= np.quantile(inverse_d2, OUTER_QUANTILE))
    rng = np.random.default_rng(seed=DIRECT_SAMPLE_SEED)
    selected = rng.choice(outer, DIRECT_SAMPLE_SIZE, replace=False)
    rows: list[Row] = []
    for state, combined in zip(sweep.pop.STATES, factors, strict=True):
        original = gemmi.read_structure(str(ROOT / STATE_SET / f"{state}.cif"))
        original.setup_entities()
        structure = treatment.apply(original)
        values = atomic_b(structure)
        expected = (
            np.full_like(values, treatment.value)
            if treatment.model is BModel.UNIFORM
            else atomic_b(original) * treatment.value
        )
        np.testing.assert_allclose(values, expected, rtol=np.finfo(np.float32).eps)
        # Recompute the native solvent term independently. Any second B shift or
        # accidental state swap in production will also appear in this residual.
        mask_indices, solvent, _ = sweep.sim.f_mask(original, resolution=treatment.resolution)
        np.testing.assert_array_equal(indices, mask_indices)
        calculator = gemmi.StructureFactorCalculatorX(structure.cell)
        exact = np.asarray(
            [
                calculator.calculate_sf_from_model(structure[0], indices[i].tolist())
                for i in selected
            ]
        )
        relative_error = float(
            np.linalg.norm(combined[selected] - solvent[selected] - exact) / np.linalg.norm(exact)
        )
        if not np.isfinite(relative_error) or relative_error > MAX_DIRECT_ERROR:
            msg = f"Direct sum mismatch for {state}, {treatment}: {relative_error}"
            raise BFactorError(msg)
        weights = [record.atom.occ for record in structure[0].all()]
        rows.append(
            dict(
                resolution=treatment.resolution,
                model=treatment.model.value,
                state=state,
                sites=len(values),
                minimum_b=float(values.min()),
                maximum_b=float(values.max()),
                mean_b=float(np.average(values, weights=weights)),
                solvent_b=float(sweep.sim.B_SOL),
                reflections=len(indices),
                relative_direct_error=relative_error,
            )
        )
    return rows


def _validate() -> None:
    if sweep.pop.STATE_SET != STATE_SET:
        msg = f"Expected {STATE_SET}, got {sweep.pop.STATE_SET}"
        raise BFactorError(msg)
    states: list[Row] = []
    measurements: list[Row] = []
    profiles: list[Row] = []
    for resolution in BANDS:
        series = {code: donor_reflections(code) for code in sweep.em.donors_for(resolution)}
        window = fit_window(tuple(series.values()), high=BANDS[resolution][0])
        structure = gemmi.read_structure(str(ROOT / STATE_SET / "dark.cif"))
        structure.setup_entities()
        dark = DarkModel.prepare(structure, resolution=resolution)
        for model in BModel:
            treatment = calibration(resolution, model=model)
            choice = None if model is BModel.UNIFORM else model.value
            (indices, factors, cell, _), metadata = sweep.diffraction_model(
                resolution,
                noise="donor",
                b_model=choice,
            )
            np.testing.assert_array_equal(indices, dark.indices)
            if not np.isfinite(factors).all() or metadata["b_model"] != model.value:
                msg = f"Invalid production factors or model for {treatment}"
                raise BFactorError(msg)
            series[model.value] = dark.sample(factors[0])
            residual = window.residual(series[model.value])
            if not np.isfinite(residual) or abs(residual) > MAX_SLOPE_RESIDUAL:
                msg = f"Production model disagrees with donor slope for {treatment}: {residual}"
                raise BFactorError(msg)
            states.extend(_state_checks(treatment, indices, factors, cell))
            measurements.extend(
                donor_rows(
                    resolution=resolution,
                    model=model.value,
                    indices=indices,
                    dark_factors=factors[0],
                    cell=cell,
                )
            )
            log.info("validated scattering", resolution=resolution, model=model.value)
        profiles.extend(_profile_checks(resolution, window, series))
    _write(OUTPUT_DIR, "states.csv", states)
    _write(OUTPUT_DIR, "profiles.csv", profiles)
    _write(OUTPUT_DIR, "donors.csv", measurements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit", action="store_true", help="regenerate and validate the Wilson table"
    )
    if parser.parse_args().refit:
        _calibrate(OUTPUT_DIR)
    _validate()

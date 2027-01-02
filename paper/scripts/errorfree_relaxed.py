"""repeat the paired uniform Wilson B runs without measurement errors for figure S1"""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import Final, TypeAlias

import numpy as np
import structlog
from numpy.typing import NDArray
from scipy.linalg import expm  # type: ignore[import-untyped]  # SciPy ships without stubs.

log = structlog.get_logger()
PAPER: Final = Path(__file__).resolve().parents[1]
OUTPUT: Final = PAPER / "si" / "uniform_errorfree"
RMS_FLOORS: Final = (0.0, 0.05)
RESOLUTIONS: Final = (1.0, 1.5, 2.0, 2.5, 3.0)
DELAYS: Final = 28
AVERAGING_DELAYS: Final = 200
OCCUPANCY: Final = 0.3
SEED: Final = 0
MAX_ROWS: Final = 8_000
MAP_SAMPLING: Final = 3
MAP_FLOOR_FACTOR: Final = 1.2
PERCENT: Final = 100.0
FloatArray: TypeAlias = NDArray[np.float64]
Signal: TypeAlias = FloatArray | NDArray[np.float32]


class InvalidFitError(ValueError):
    """The pooled lifetime error is undefined for a missing step."""


def _pooled_error(matrix: FloatArray, reference_rates: FloatArray) -> float:
    rates = matrix.diagonal(offset=-1)
    if np.any(rates <= 0) or not np.isfinite(rates).all():
        msg = f"Expected a positive finite rate for each simulated step, got {rates}"
        raise InvalidFitError(msg)
    log_ratios = np.log(reference_rates / rates)
    return float(PERCENT * (np.exp(np.sqrt(np.mean(log_ratios**2))) - 1))


def _run(resolution: float) -> None:
    sweep = import_module("sweep")
    analyse = import_module("analyse")
    populations = import_module("populations")
    solver = import_module("resolve")
    lowrank = import_module("lowrank")
    settings = {
        "n_delays": DELAYS,
        "f": OCCUPANCY,
        "dmin": resolution,
        "noise": False,
        "b_model": "uniform",
    }
    data = sweep.simulate_data(settings, SEED)
    delays = data["t"]
    reference_rates = 1 / np.array(sorted([populations.TAU_FORM, *populations.LIFETIMES]))
    states = len(reference_rates) + 1
    initial = np.eye(states)[0]
    reference = np.diag(reference_rates, k=-1) - np.diag(np.r_[reference_rates, 0.0])
    grid = np.logspace(np.log10(delays[0]), np.log10(delays[-1]), AVERAGING_DELAYS)
    truth = np.array([expm(reference * delay)[:, 0] for delay in grid]).T

    cell = data["cell"]
    spacing = resolution / MAP_SAMPLING
    size = [int(np.ceil(side / spacing / 2) * 2) for side in (cell.a, cell.b, cell.c)]
    mask = analyse.make_masks(size, cell)["cofactor"]

    def masked_map(factors: NDArray[np.complex128]) -> NDArray[np.float32]:
        density = analyse.to_map(data["hkl"], factors, cell, data["sg"], size)
        return np.asarray(density[mask], dtype=np.float32)

    # No measurement errors, so use exact amplitudes and intensities throughout.
    dark = np.abs(data["Fd"])
    triggered = np.abs(data["Ft"])
    amplitudes = np.abs(data["Fs"])
    differences = triggered - dark
    phase = np.exp(1j * np.angle(data["Fd"]))
    densities = np.array([masked_map(factors) for factors in data["Fs"]])
    inputs: dict[str, tuple[Signal, Signal, float, Signal]] = {
        "fofo": (
            np.array([masked_map(row * phase) for row in differences]).T,
            densities[0],
            MAP_FLOOR_FACTOR * densities[0].min(),
            (densities[1:] - densities[0]).T,
        ),
        "dF": (differences.T, dark, 0.0, (amplitudes[1:] - amplitudes[0]).T),
        "dI": (
            (triggered**2 - dark**2).T,
            dark**2,
            0.0,
            (amplitudes[1:] ** 2 - amplitudes[0] ** 2).T,
        ),
    }
    runs: list[dict[str, object]] = []
    for name, (signal, background, floor, expected) in inputs.items():
        rms = float(np.sqrt(np.mean(signal**2)))
        # The standard run estimates sigma from the residuals of the global fit.
        standard_sigma = 0.0
        for fraction in RMS_FLOORS:
            fit = solver.resolve(
                signal,
                delays,
                n=states,
                p0=initial,
                g=background,
                g_floor=floor,
                n_random=0,
                max_rows=MAX_ROWS,
                seed=SEED,
                sigma=max(standard_sigma, fraction * rms) if fraction else None,
            )
            if not fraction:
                standard_sigma = float(fit["sigma"])
            permutation, _, _ = lowrank.match(expected.T, fit["A"].T)
            order = [j for j in range(states) if j not in permutation] + list(permutation)
            matrix = fit["K"][np.ix_(order, order)]
            matched_initial = initial[order]
            trajectory = np.array([expm(matrix * delay) @ matched_initial for delay in grid]).T
            runs.append(
                {
                    "input": name,
                    "eps": fraction,
                    "sigma": float(fit["sigma"]),
                    "sigma_rel": float(fit["sigma"] / rms),
                    "lifetime_err_pct": _pooled_error(matrix, reference_rates),
                    "wrong_state_pct": float(
                        PERCENT * np.mean(0.5 * np.abs(trajectory - truth).sum(0))
                    ),
                    "alpha": float(fit["alpha"]),
                    "initial_populations": matched_initial.tolist(),
                }
            )
            del fit

    result = {
        "d": resolution,
        "b_model": data["extra"]["b_model"],
        "b_parameter": float(data["extra"]["b_parameter"]),
        "seed": SEED,
        "occupancy": OCCUPANCY,
        "delays": DELAYS,
        "averaging_delays": AVERAGING_DELAYS,
        "noise": False,
        "runs": runs,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{resolution:.1f}.json"
    path.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    log.info("saved paired fits", resolution=resolution, path=str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolution", nargs="+", type=float, choices=RESOLUTIONS)
    args = parser.parse_args()
    os.environ.update(F_ACT=str(OCCUPANCY), DARK_START="1", STATE_SET="states_clean")
    sys.path[:0] = [str(PAPER.parent / "pdb_modelling"), str(PAPER.parent)]
    for limit in args.resolution:
        _run(limit)

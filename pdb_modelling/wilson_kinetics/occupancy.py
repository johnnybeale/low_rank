"""compare sorted decay lifetimes at fixed sampling and different occupancies"""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from time import monotonic
from typing import Final, TypeAlias
from unittest.mock import patch

import gemmi
import numpy as np
import structlog
from numpy.typing import NDArray

from ..wilson import BModel
from ..wilson.settings import BANDS, DONOR_SEED_OFFSET
from .run import OUTPUT, Values, _Quadrature, si, sweep
from .settings import DELAYS, MAIN, NOISELESS, OCCUPANCIES, PERCENT, SEEDS, STATES

lowrank = import_module("lowrank")
log = structlog.get_logger()
SUPPLEMENTARY: Final = OUTPUT.parent / "supplementary"
DECAYS: Final = STATES - 1
Q_COEFFICIENT: Final = 0.05
SAMPLES_PER_LIMIT: Final = 3
CHECK_RTOL: Final = 1e-9
LIFETIME_FIELDS: Final = tuple(f"tau_{i + 1}" for i in range(DECAYS))
Factors: TypeAlias = NDArray[np.complex128]
Row: TypeAlias = dict[str, float | int | str]


@dataclass(frozen=True)
class _Grid:
    cell: gemmi.UnitCell
    group: gemmi.SpaceGroup
    miller: NDArray[np.int32]
    size: tuple[int, ...]
    indices: NDArray[np.intp]
    phases: Factors

    def q_maps(self, differences: Values, sigma: Values) -> NDArray[np.float32]:
        # Preserve the float32 maps, operation order and native mask of si_runs.
        mean_square = np.mean(differences**2, axis=0)
        q = 1 / (
            1 + sigma**2 / np.mean(sigma**2) + Q_COEFFICIENT * mean_square / mean_square.mean()
        )
        maps = np.empty((len(differences), len(self.indices)), dtype=np.float32)
        for target, delta in zip(maps, differences, strict=True):
            coefficients = (q * delta * self.phases).astype(np.complex64)
            asu = gemmi.ComplexAsuData(self.cell, self.group, self.miller, coefficients)
            grid = asu.transform_f_phi_to_map(exact_size=list(self.size))
            target[:] = np.asarray(grid).ravel(order="F")[self.indices]
            del grid
        return maps.T


@dataclass(frozen=True)
class _Series:
    model: BModel
    limit: float
    factors: Factors
    grid: _Grid
    inverse_d2: Values
    centric: NDArray[np.bool_]
    donors: tuple[str, ...]
    delays: Values
    populations: Values
    truth: Values

    @classmethod
    def prepare(cls, model: BModel, limit: float) -> _Series:
        (hkl, factors, cell, group), _ = sweep.diffraction_model(
            limit, noise="donor", b_model=model.value
        )
        spacing = limit / SAMPLES_PER_LIMIT
        size = tuple(int(np.ceil(length / spacing / 2) * 2) for length in (cell.a, cell.b, cell.c))
        grid = _Grid(
            cell,
            group,
            hkl.astype(np.int32),
            size,
            si._cofactor_indices(size, tuple(cell.parameters)),
            np.exp(1j * np.angle(factors[0])),
        )
        delays = np.logspace(-10, -1, DELAYS)
        return cls(
            model,
            limit,
            factors,
            grid,
            sweep.em.inv_d2(cell, hkl),
            sweep.em.centric_flags(hkl, group),
            tuple(sweep.em.donors_for(limit)),
            delays,
            sweep.pop.activated(delays),
            np.sort([sweep.pop.TAU_FORM, *sweep.pop.LIFETIMES]),
        )

    def light_factors(self, occupancy: int) -> Factors:
        f = occupancy / PERCENT
        weights = np.vstack([(1 - f) + f * self.populations[0], f * self.populations[1:]])
        return weights.T @ self.factors


@dataclass(frozen=True)
class _Reference:
    seed: int
    donor: str
    errors: object
    after_dark: np.random.Generator
    amplitude: Values
    sigma: Values

    @classmethod
    def measure(cls, series: _Series, seed: int, *, scale: float = 1.0) -> _Reference:
        donor = series.donors[seed % len(series.donors)]
        rng = np.random.default_rng(seed=DONOR_SEED_OFFSET + seed)
        dark = series.factors[0]
        errors = sweep.em.DonorErrors(
            np.abs(dark) ** 2, series.inverse_d2, sweep.em.load_donor(donor), rng, scale=scale
        )
        amplitude, sigma, *_ = sweep.em.observe_donor(
            dark, errors, rng, series.inverse_d2, series.centric
        )
        return cls(seed, donor, errors, rng, amplitude, sigma)

    def differences(self, series: _Series, occupancy: int) -> tuple[Values, Values]:
        # The donor jitter, dark measurement and stream of standard normal draws
        # are identical across occupancies. Recompute the light uncertainties.
        rng = deepcopy(self.after_dark)
        light = series.light_factors(occupancy)
        delta = np.empty(light.shape, dtype=float)
        sigma_light = np.empty_like(delta)
        for i, factors in enumerate(light):
            observed, sigma_light[i], *_ = sweep.em.observe_donor(
                factors, self.errors, rng, series.inverse_d2, series.centric
            )
            delta[i] = observed - self.amplitude
        return delta, np.sqrt(self.sigma**2 + np.mean(sigma_light**2, axis=0))


def _score(
    series: _Series,
    reference: _Reference | None,
    occupancy: int,
    name: str,
    data: Values | NDArray[np.float32],
) -> Row:
    row: Row = {
        "model": series.model.value,
        "resolution": series.limit,
        "occupancy": occupancy,
        "seed": reference.seed if reference is not None else NOISELESS,
        "donor": reference.donor if reference is not None else "none",
        "input": name,
    }
    # CKD's KineticSpace obtains these rates before assigning states. No
    # candidate search or population matching enters the sorted-lifetime score.
    try:
        seed = reference.seed if reference is not None else 0
        fit = lowrank.global_fit(data, series.delays, DECAYS, seed=seed)
        lifetimes = np.sort(1 / fit["rates"])
        if not np.all(np.isfinite(lifetimes) & (lifetimes > 0)):
            msg = f"Invalid fitted lifetimes {lifetimes}"
            raise ValueError(msg)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        log.warning("global fit failed", reason=str(error), **row)
        return {
            **row,
            "status": "failed",
            **dict.fromkeys(LIFETIME_FIELDS, ""),
            "error_pct": np.inf,
        }
    error_pct = PERCENT * np.expm1(np.sqrt(np.mean(np.log(lifetimes / series.truth) ** 2)))
    return {
        **row,
        "status": "ok",
        **dict(zip(LIFETIME_FIELDS, lifetimes.tolist(), strict=True)),
        "error_pct": float(error_pct),
    }


def _fit(series: _Series, reference: _Reference, occupancy: int) -> list[Row]:
    delta, sigma = reference.differences(series, occupancy)
    maps = _score(series, reference, occupancy, "qfofo", series.grid.q_maps(delta, sigma))
    reciprocal = _score(series, reference, occupancy, "dF_sigma", (delta * (1 / sigma)).T)
    return [maps, reciprocal]


def _check(series: _Series, reference: _Reference) -> None:
    # Compare to independently saved full CKD fits. This check writes no files.
    directory = OUTPUT / series.model.value / f"b{MAIN}"
    for row in _fit(series, reference, MAIN):
        file = directory / f"{row['input']}_{series.limit:.1f}_{reference.seed}.npz"
        with np.load(file) as full:
            np.testing.assert_equal(str(full["donor"]), reference.donor)
            np.testing.assert_equal(str(full["b_model"]), series.model.value)
            values = np.asarray([row[field] for field in LIFETIME_FIELDS], dtype=float)
            np.testing.assert_allclose(values, full["tau"], rtol=CHECK_RTOL, atol=0)
            log.info(
                "full fit confirmed",
                file=str(file),
                max_relative=float(np.max(np.abs(values / full["tau"] - 1))),
            )


def _run(
    model: BModel, limit: float, seeds: list[int], occupancies: list[int], *, check: bool
) -> None:
    series = _Series.prepare(model, limit)
    for seed in seeds:
        paths = {
            b: SUPPLEMENTARY / model.value / f"b{b}" / f"{limit:.1f}_{seed}.csv"
            for b in occupancies
        }
        if not check and all(file.exists() for file in paths.values()):
            continue
        reference = _Reference.measure(series, seed)
        if check:
            _check(series, reference)
            continue
        for occupancy, file in paths.items():
            if file.exists():
                continue
            start = monotonic()
            rows = _fit(series, reference, occupancy)
            file.parent.mkdir(parents=True, exist_ok=True)
            temporary = file.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(file)
            log.info("sorted lifetimes", file=str(file), seconds=round(monotonic() - start, 2))


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=BModel, choices=list(BModel))
    parser.add_argument("limits", nargs="+", type=float, choices=list(BANDS))
    parser.add_argument(
        "--occupancies", nargs="+", type=int, choices=OCCUPANCIES, default=OCCUPANCIES
    )
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--quadrature", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="verify against stored 30% CKD fits only"
    )
    args = parser.parse_args()
    context = (
        patch.object(sweep.em, "french_wilson", _Quadrature(args.quadrature))
        if args.quadrature
        else nullcontext()
    )
    with context:
        for limit in args.limits:
            _run(args.model, limit, args.seeds, args.occupancies, check=args.check)


if __name__ == "__main__":
    _main()

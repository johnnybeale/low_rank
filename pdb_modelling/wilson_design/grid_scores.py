"""score the paired sampling and uncertainty experiments using sorted decay times"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import Final, Literal, TypeAlias
from zipfile import ZipFile

import numpy as np
import structlog
from numpy.typing import NDArray

from ..wilson.settings import BANDS, DONOR_DIR
from ..wilson_kinetics import score
from ..wilson_kinetics.settings import DELAYS, MAIN, NOISELESS, PERCENT, SEEDS, STATES
from .settings import CONDITIONS, GRID, HERE, INPUTS, TIME_RANGE

log = structlog.get_logger()
REFERENCE: Final = score.HERE / "replicates.zip"
DECAYS: Final = STATES - 1
TOLERANCE: Final = 1e-10
TARGET: Final = 10.0
QUANTILES: Final = (0.25, 0.5, 0.75)
Values: TypeAlias = NDArray[np.float64]
Model: TypeAlias = Literal["original", "uniform"]
Row: TypeAlias = dict[str, str | int | float | None]


class GridScoreError(ValueError):
    """A stored result does not match its experimental condition."""


@dataclass(frozen=True)
class _Condition:
    resolution: float
    delays: int
    scale: int

    @property
    def seeds(self) -> tuple[int, ...]:
        return (*SEEDS, NOISELESS) if self.scale == 1 else SEEDS

    @property
    def archived(self) -> Path:
        return (
            score.GRID
            / f"d{self.resolution:.1f}_f{MAIN / PERCENT:.2f}_n{self.delays}_k{self.scale}"
        )

    def new_file(self, seed: int, *, root: Path = GRID) -> Path:
        return root / f"d{self.resolution:.1f}_n{self.delays}_k{self.scale}" / f"{seed}.csv"

    def donor(self, seed: int) -> str:
        if seed == NOISELESS:
            return "none"
        names = _donor_names(self.resolution)
        return names[seed % len(names)]


@cache
def _donor_names(resolution: float) -> tuple[str, ...]:
    table = json.loads((DONOR_DIR / "donors.json").read_text(encoding="utf-8"))
    return tuple(row["pdb"] for row in table[f"{resolution:.1f}"])


def _design() -> Iterator[_Condition]:
    for limit in BANDS:
        for count, scale in CONDITIONS:
            yield _Condition(limit, count, scale)


def _initial_lifetimes() -> Values:
    # The first start in lowrank._starts is equally spaced on a log-rate grid.
    times = np.logspace(*TIME_RANGE, DECAYS + 2)
    return times[1:-1]


def _score(
    condition: _Condition,
    seed: int,
    name: str,
    model: Model,
    lifetimes: Values | None,
) -> Row:
    common: Row = dict(
        model=model, **asdict(condition), seed=seed, donor=condition.donor(seed), input=name
    )
    if lifetimes is None:
        return {**common, "status": "failed", "error_pct": score.CAP, "initial_grid": 0}
    if (
        lifetimes.shape != (DECAYS,)
        or not np.isfinite(lifetimes).all()
        or np.any(lifetimes <= 0)
        or np.any(np.diff(lifetimes) < 0)
    ):
        msg = f"Invalid sorted lifetimes for {common}: {lifetimes}"
        raise GridScoreError(msg)
    error = score._pooled(np.log(lifetimes / score._reference("tau_true")))
    return {
        **common,
        "status": "capped" if error > score.CAP else "ok",
        "error_pct": min(error, score.CAP),
        "initial_grid": int(np.allclose(lifetimes, _initial_lifetimes(), atol=0, rtol=TOLERANCE)),
    }


def _original(condition: _Condition, seed: int) -> Iterator[Row]:
    path = condition.archived / f"{seed}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        data["point"] != condition.archived.name
        or data["seed"] != seed
        or data["d"] != condition.resolution
        or data["n_delays"] != condition.delays
        or data["f"] != MAIN / PERCENT
        or data["noise_scale"] != (0 if seed == NOISELESS else condition.scale)
        or data["donor"] != condition.donor(seed)
    ):
        msg = f"Unexpected archived parameters in {path}"
        raise GridScoreError(msg)
    for name in INPUTS:
        fit = data["inputs"][score.GRID_INPUTS[name]]
        times = None
        if fit["status"] == "ok":
            ratios = 1 + np.asarray(fit["lifetime_err_pct"], dtype=float) / PERCENT
            times = score._reference("tau_true") * ratios
        yield _score(condition, seed, name, "original", times)


def _baseline(condition: _Condition, seed: int, archive: ZipFile) -> Iterator[Row]:
    for name in INPUTS:
        path = f"runs/uniform/b{MAIN}/{name}_{condition.resolution:.1f}_{seed}.npz"
        with np.load(BytesIO(archive.read(path)), allow_pickle=False) as fit:
            if (
                str(fit["b_model"]) != "uniform"
                or float(fit["resolution"]) != condition.resolution
                or float(fit["occupancy"]) != MAIN / PERCENT
                or int(fit["seed"]) != seed
                or str(fit["donor"]) != ("" if seed < 0 else condition.donor(seed))
                or bool(fit["failed"])
                or len(fit["t"]) != DELAYS
            ):
                msg = f"Unexpected uniform-B baseline in {path}"
                raise GridScoreError(msg)
            yield _score(condition, seed, name, "uniform", fit["tau"])


def _new(condition: _Condition, seed: int, *, root: Path = GRID) -> Iterator[Row]:
    path = condition.new_file(seed, root=root)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if tuple(row["input"] for row in rows) != INPUTS:
        msg = f"Expected both inputs in {path}"
        raise GridScoreError(msg)
    for row in rows:
        if (
            row["model"] != "uniform"
            or float(row["resolution"]) != condition.resolution
            or int(row["occupancy"]) != MAIN
            or int(row["delays"]) != condition.delays
            or int(row["scale"]) != condition.scale
            or int(row["seed"]) != seed
            or row["donor"] != condition.donor(seed)
            or row["status"] not in ("ok", "failed")
        ):
            msg = f"Unexpected simulation parameters in {path}"
            raise GridScoreError(msg)
        times = None
        if row["status"] == "ok":
            times = np.asarray([float(row[f"tau_{i}"]) for i in range(1, STATES)])
        result = _score(condition, seed, row["input"], "uniform", times)
        error = result["error_pct"]
        if not isinstance(error, float) or not np.isclose(
            error,
            min(float(row["error_pct"]), score.CAP),
            rtol=TOLERANCE,
            atol=TOLERANCE,
        ):
            msg = f"Inconsistent lifetime error in {path}"
            raise GridScoreError(msg)
        yield result


def _rows(archive: ZipFile) -> Iterator[Row]:
    for condition in _design():
        for seed in condition.seeds:
            yield from _original(condition, seed)
            if (condition.delays, condition.scale) == (DELAYS, 1):
                yield from _baseline(condition, seed, archive)
            else:
                yield from _new(condition, seed)


def _summaries(rows: list[Row]) -> Iterator[Row]:
    lookup = {
        (r["resolution"], r["delays"], r["scale"], r["input"], r["model"], r["seed"]): r
        for r in rows
    }
    if len(lookup) != len(rows):
        msg = "Replicate repeated in the sampling grid"
        raise GridScoreError(msg)
    for cond in _design():
        for name in INPUTS:
            key = cond.resolution, cond.delays, cond.scale, name
            original: Values | None = None
            for model in ("original", "uniform"):
                series = [lookup[*key, model, seed] for seed in SEEDS]
                errors = np.asarray([r["error_pct"] for r in series], dtype=float)
                q1, median, q3 = np.quantile(errors, QUANTILES)
                yield dict(
                    model=model,
                    **asdict(cond),
                    input=name,
                    n=len(errors),
                    q25_pct=float(q1),
                    median_pct=float(median),
                    q75_pct=float(q3),
                    at_most_10_pct=int(np.count_nonzero(errors <= TARGET)),
                    initial_grid=sum(r["initial_grid"] == 1 for r in series),
                    failed=sum(r["status"] == "failed" for r in series),
                    median_paired_change_pp=(
                        None if original is None else float(np.median(errors - original))
                    ),
                    lower=None if original is None else int(np.count_nonzero(errors < original)),
                )
                original = errors


def _write(path: Path, rows: list[Row]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    log.info("scored sampling series", path=str(path), rows=len(rows))


if __name__ == "__main__":
    with ZipFile(REFERENCE) as baseline:
        records = list(_rows(baseline))
    medians = list(_summaries(records))
    _write(HERE / "grid_scores.csv", records)
    _write(HERE / "grid_medians.csv", medians)

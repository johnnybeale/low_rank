"""score paired TtCarH beamtime fits using the manuscript's matched reaction steps"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from functools import cache
from importlib import import_module
from itertools import product
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias

import numpy as np
import structlog
from numpy.typing import NDArray
from scipy.linalg import expm  # type: ignore[import-untyped]  # SciPy ships without stubs.

from paper.scripts.matched_populations import matched_populations

from ..wilson import calibration
from ..wilson.settings import DONOR_DIR
from ..wilson_kinetics.settings import PERCENT, SEEDS, STATES
from .settings import HERE, TIME_RANGE

log = structlog.get_logger()
guide = import_module("paper.scripts.decision_guide")
ARCHIVE: Final = HERE.parents[1] / str(guide.OUT)
UNIFORM: Final = HERE / "beam"
HALF_PATTERNS: Final = int(guide.TOTAL / 2)
EVALUATION_TIMES: Final = np.logspace(*TIME_RANGE, 300)
STEP_CAP: Final = 10_000.0  # The heatmap's 1,000% ceiling applies only after scoring.
TARGET: Final = 10.0
QUANTILES: Final = (0.25, 0.5, 0.75)
RTOL: Final = 1e-11
ATOL: Final = 1e-14
Arm: TypeAlias = Literal["original", "uniform"]
Status: TypeAlias = Literal["ok", "missing_step", "capped"]
Values: TypeAlias = NDArray[np.float64]
Fit: TypeAlias = Mapping[str, NDArray[Any]]
Row: TypeAlias = dict[str, str | int | float | None]


class BeamtimeScoreError(ValueError):
    """The input cannot be matched to a complete beamtime comparison."""


@dataclass(frozen=True)
class _Condition:
    resolution: float
    occupancy_pct: int
    delays: int

    @property
    def occupancy(self) -> float:
        return self.occupancy_pct / PERCENT

    @property
    def patterns_per_delay(self) -> int:
        return HALF_PATTERNS // self.delays

    def path(self, directory: Path, seed: int) -> Path:
        folder = str(guide.tag(self.resolution, self.occupancy, self.delays))
        return directory / folder / f"qfofo_{self.resolution:.1f}_{seed}.npz"


@dataclass(frozen=True)
class _Score:
    seed: int
    donor: str
    step_error_pct: float
    population_error_pct: float
    status: Status
    riso_ld: float
    riso_base: float
    riso_dd: float
    ratio: float


def _design() -> Iterator[_Condition]:
    for limit, occupancy, delays in product(guide.RES, guide.OCC, guide.NS):
        yield _Condition(limit, round(PERCENT * occupancy), delays)


@cache
def _donors(limit: float) -> tuple[str, ...]:
    table = json.loads((DONOR_DIR / "donors.json").read_text(encoding="utf-8"))
    return tuple(row["pdb"] for row in table[f"{limit:.1f}"])


@cache
def _truth(delays: int) -> tuple[Values, Values, Values, Values]:
    # All conditions share the same six-state kinetics and delay endpoints.
    anchor = next(_design()).path(ARCHIVE, SEEDS[0])
    with np.load(anchor, allow_pickle=False) as reference:
        rates = 1 / reference["tau_true"]
    matrix = np.diag(rates, k=-1) - np.diag(np.append(rates, 0.0))
    times = np.logspace(*TIME_RANGE, delays)

    def propagate(t: Values) -> Values:
        return np.asarray(expm(t[:, None, None] * matrix)[:, :, 0], dtype=float).T

    return rates, times, propagate(times), propagate(EVALUATION_TIMES)


def _step_error(matrix: Values, rates: Values) -> tuple[float, Status]:
    if matrix.shape != (STATES, STATES) or not np.isfinite(matrix).all():
        msg = f"Invalid six-state rate matrix {matrix}"
        raise BeamtimeScoreError(msg)
    forward = matrix.diagonal(offset=-1)
    if np.any(forward <= 0):
        return STEP_CAP, "missing_step"
    rms = float(np.sqrt(np.mean(np.square(np.log(rates) - np.log(forward)))))
    if rms > np.log1p(STEP_CAP / PERCENT):
        return STEP_CAP, "capped"
    return float(PERCENT * np.expm1(rms)), "ok"


def _check_fit(fit: Fit, condition: _Condition, seed: int, *, model: Arm, path: Path) -> str:
    if bool(fit["failed"]):
        msg = f"No fitted trajectory in {path}. Cannot report a ten-fit population median."
        raise BeamtimeScoreError(msg)
    # Historical files left the donor blank. Reconstruct it from the recorded schedule.
    names = _donors(condition.resolution)
    donor = names[seed % len(names)]
    metadata = {
        "b": condition.occupancy,
        "n_delays": condition.delays,
        "k_dark": guide.k_of(HALF_PATTERNS),
        "k_light": guide.k_of(condition.patterns_per_delay),
    }
    if model == "uniform":
        metadata.update(
            seed=seed,
            occupancy=condition.occupancy,
            resolution=condition.resolution,
            b_parameter=calibration(condition.resolution).value,
        )
        if str(fit.get("b_model")) != model or str(fit.get("donor")) != donor or "p0" not in fit:
            msg = f"Expected uniform B, donor {donor} and a matched initial population in {path}"
            raise BeamtimeScoreError(msg)
    elif str(fit["donor"]) not in ("", donor):
        msg = f"Expected donor {donor} in {path}"
        raise BeamtimeScoreError(msg)
    rates, times, populations, _ = _truth(condition.delays)
    for key, expected in dict(**metadata, t=times, Pkin=populations, tau_true=1 / rates).items():
        data = fit[key]
        if data.shape != np.shape(expected) or not np.allclose(
            data, expected, rtol=RTOL, atol=ATOL
        ):
            msg = f"Unexpected {key} in {path} for {condition}"
            raise BeamtimeScoreError(msg)
    return donor


def _score(directory: Path, condition: _Condition, seed: int, *, model: Arm) -> _Score:
    path = condition.path(directory, seed)
    with np.load(path, allow_pickle=False) as stored:
        fit = dict(stored)
    donor = _check_fit(fit, condition, seed, model=model, path=path)
    rates, _, _, reference = _truth(condition.delays)
    error, status = _step_error(fit["K"], rates)
    # A missing forward step need not preclude a useful population trajectory.
    fitted = matched_populations(fit, EVALUATION_TIMES)
    wrong = float(PERCENT * np.mean(np.abs(fitted - reference).sum(axis=0) / 2))
    peak, baseline, dark = (float(fit[k]) for k in ("riso_ld", "riso_base", "riso_dd"))
    if not np.isfinite([wrong, peak, baseline, dark]).all() or min(peak, baseline, dark) <= 0:
        msg = f"Invalid population or Riso score in {path}"
        raise BeamtimeScoreError(msg)
    return _Score(seed, donor, error, wrong, status, peak, baseline, dark, peak / baseline)


def _summary(scores: list[_Score], *, reference: list[_Score] | None = None) -> Row:
    if tuple(score.seed for score in scores) != SEEDS:
        msg = f"Expected exactly one score in order per seed, got {[s.seed for s in scores]}"
        raise BeamtimeScoreError(msg)
    errors = np.array([s.step_error_pct for s in scores])
    q1, median, q3 = np.quantile(errors, QUANTILES)
    ratio1, ratio, ratio3 = np.quantile([s.ratio for s in scores], QUANTILES)
    result: Row = dict(
        n=len(scores),
        median_err=float(median),
        err_q25=float(q1),
        err_q75=float(q3),
        median_wrong_state=float(np.median([s.population_error_pct for s in scores])),
        riso_ld=float(np.median([s.riso_ld for s in scores])),
        riso_base=float(np.median([s.riso_base for s in scores])),
        riso_dd=float(np.median([s.riso_dd for s in scores])),
        ratio=float(ratio),
        ratio_q25=float(ratio1),
        ratio_q75=float(ratio3),
        missing_steps=sum(s.status == "missing_step" for s in scores),
        at_most_10_pct=int(np.count_nonzero(errors <= TARGET)),
        median_paired_change_pp=None,
        lower=None,
        higher=None,
    )
    if reference is not None:
        if [(s.seed, s.donor) for s in scores] != [(s.seed, s.donor) for s in reference]:
            msg = "Original and uniform fits do not have the same seeds and donors"
            raise BeamtimeScoreError(msg)
        difference = errors - np.array([s.step_error_pct for s in reference])
        result.update(
            median_paired_change_pp=float(np.median(difference)),
            lower=int(np.count_nonzero(difference < 0)),
            higher=int(np.count_nonzero(difference > 0)),
        )
    return result


def _write(path: Path, rows: list[Row]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sampling(
    model: Arm, limit: float, occupancy: int, schedules: dict[int, list[_Score]]
) -> Iterator[Row]:
    # With four, three and three replicates from the three donors, a median
    # can depend on one particular crystal. Keep this sensitivity check separate.
    counts = tuple(int(n) for n in guide.NS)
    donors = _donors(limit)
    if any(
        [(s.seed, s.donor) for s in schedules[n]]
        != [(seed, donors[seed % len(donors)]) for seed in SEEDS]
        for n in counts
    ):
        msg = f"Unpaired sampling schedules at {limit} Å and {occupancy}% occupancy"
        raise BeamtimeScoreError(msg)
    errors = np.array([[s.step_error_pct for s in schedules[n]] for n in counts])
    for exclude in ("", *donors):
        keep = [s.donor != exclude for s in schedules[counts[0]]]
        subset = errors[:, keep]
        medians = np.median(subset, axis=1)
        best = np.flatnonzero(medians == medians.min())
        differences = subset[-1] - subset[0]
        yield dict(
            model=model,
            resolution=limit,
            occupancy_pct=occupancy,
            omitted_donor=exclude,
            retained=sum(keep),
            **{f"median_{n}_pct": float(v) for n, v in zip(counts, medians, strict=True)},
            best_delays=counts[int(best[0])] if len(best) == 1 else "tie",
            median_paired_30_minus_10_pp=float(np.median(differences)),
            seeds_lower_at_30_vs_10=int(np.count_nonzero(differences < 0)),
        )


def _main() -> None:
    replicates: list[Row] = []
    medians: list[Row] = []
    groups: dict[tuple[Arm, float, int], dict[int, list[_Score]]] = {}
    arms: tuple[tuple[Arm, Path], ...] = (("original", ARCHIVE), ("uniform", UNIFORM))
    for condition in _design():
        original = None
        for model, directory in arms:
            key = dict(
                model=model, **asdict(condition), patterns_per_delay=condition.patterns_per_delay
            )
            scores = [_score(directory, condition, seed, model=model) for seed in SEEDS]
            group = model, condition.resolution, condition.occupancy_pct
            groups.setdefault(group, {})[condition.delays] = scores
            replicates.extend({**key, **asdict(s)} for s in scores)
            medians.append({**key, **_summary(scores, reference=original)})
            if model == "original":
                original = scores
    _write(HERE / "beam_scores.csv", replicates)
    _write(HERE / "beam_medians.csv", medians)
    contrasts = [
        row
        for (arm, limit, occupancy), schedules in groups.items()
        for row in _sampling(arm, limit, occupancy, schedules)
    ]
    _write(HERE / "sampling.csv", contrasts)
    log.info("scored beamtime fits", fits=len(replicates), summaries=len(medians))


if __name__ == "__main__":
    _main()

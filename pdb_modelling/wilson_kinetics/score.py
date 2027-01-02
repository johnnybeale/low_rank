"""compare the saved Wilson fits with the original TtCarH simulations"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Final, Literal, TypeAlias

import numpy as np
import structlog
from numpy.typing import NDArray

from ..wilson import BModel, calibration
from ..wilson.settings import BANDS, DONOR_DIR
from .settings import (
    DELAYS,
    MAIN,
    NOISELESS,
    OCCUPANCIES,
    PERCENT,
    SEEDS,
    STATES,
    WEIGHT_LIMITS,
)

log = structlog.get_logger()
HERE: Final = Path(__file__).resolve().parent
ROOT: Final = HERE.parents[1]
ARCHIVE: Final = ROOT / "ra_si_runs" / "results"
WEIGHTS: Final = ROOT / "paper" / "planning" / "anomaly_1A" / "results.csv"
GRID: Final = ROOT / "ra_quality_grid" / "results"
INPUTS: Final = ("fofo", "qfofo", "dF", "dF_sigma", "dI", "dI_sigma")
GRID_INPUTS: Final = {"qfofo": "FoFo maps, q-weighted", "dF_sigma": "dF / sigma"}
CAP: Final = 1000.0
EDGE_CUTOFF: Final = 0.05  # Fraction of the slowest decay rate, as in Figure S2.
REFERENCE: Final = ARCHIVE / "qfofo_1.0_0.npz"
REFERENCE_RTOL: Final = 1e-11
REFERENCE_ATOL: Final = 1e-14
Values: TypeAlias = NDArray[np.float64]
Status: TypeAlias = Literal["ok", "missing_step", "capped", "failed", "decay_only"]


class ComparisonError(ValueError):
    """The stored runs cannot be matched to the intended experiment."""


@dataclass(frozen=True, kw_only=True)
class _Metrics:
    status: Status
    step_error_pct: float | None = None
    decay_error_pct: float | None = None
    population_error_pct: float | None = None
    exact_chain: int | None = None
    weighting_q_error_pct: float | None = None


@dataclass(frozen=True)
class _Series:
    occupancy_pct: int
    resolution: float
    seed: int
    donor: str

    def filename(self, name: str) -> str:
        """Return the SI filename for this input and series."""
        return f"{name}_{self.resolution:.1f}_{self.seed}.npz"


@dataclass(frozen=True)
class _Row:
    model: str
    series: _Series
    name: str
    metrics: _Metrics


def _pooled(log_ratios: Values) -> float:
    if log_ratios.shape != (STATES - 1,) or not np.isfinite(log_ratios).all():
        msg = f"Expected five finite log lifetime ratios, received {log_ratios}"
        raise ComparisonError(msg)
    return float(PERCENT * np.expm1(np.sqrt(np.mean(np.square(log_ratios)))))


@cache
def _reference(key: str) -> Values:
    with np.load(REFERENCE, allow_pickle=False) as anchor:
        values = np.asarray(anchor[key], dtype=np.float64)
    values.setflags(write=False)
    return values


def _metrics(
    *, matrix: Values, fitted: Values, truth: Values, lifetimes: Values, reference: Values
) -> _Metrics:
    # Figure 4 scores sorted decays even when a fitted step is absent in Figure 3.
    if (
        matrix.shape != (STATES, STATES)
        or fitted.shape != (STATES, DELAYS)
        or truth.shape != fitted.shape
        or lifetimes.shape != (STATES - 1,)
        or reference.shape != lifetimes.shape
        or not all(np.isfinite(x).all() for x in (matrix, fitted, truth, lifetimes, reference))
        or np.any(lifetimes <= 0)
        or np.any(reference <= 0)
    ):
        msg = "Invalid rate matrix, populations or lifetimes for the six-state experiment"
        raise ComparisonError(msg)
    decay = _pooled(np.log(np.sort(lifetimes)) - np.log(np.sort(reference)))
    rates = matrix.diagonal(offset=-1)
    status: Status
    if np.any(rates <= 0):
        step, status = CAP, "missing_step"
    else:
        step = _pooled(-np.log(rates) - np.log(reference))
        status = "capped" if step > CAP else "ok"
    # A microscopic step can have a positive rate yet fall below the SI edge threshold.
    edges = (matrix > EDGE_CUTOFF / lifetimes.max()) & ~np.eye(STATES, dtype=bool)
    chain = np.eye(STATES, k=-1, dtype=bool)
    return _Metrics(
        status=status,
        step_error_pct=min(step, CAP),
        decay_error_pct=min(decay, CAP),
        population_error_pct=float(PERCENT * np.abs(fitted - truth).sum(axis=0).mean() / 2),
        exact_chain=int(np.array_equal(edges, chain)),
    )


def _read_fit(path: Path, series: _Series, *, model: BModel | None) -> _Metrics:
    with np.load(path, allow_pickle=False) as fit:
        # The original SI files left the donor field empty. The matching grid
        # records retain the actual donor identifiers, checked below.
        if model is not None:
            expected = calibration(series.resolution, model=model)
            if (
                str(fit["b_model"]) != model.value
                or float(fit["b_parameter"]) != expected.value
                or float(fit["resolution"]) != series.resolution
                or float(fit["occupancy"]) != series.occupancy_pct / PERCENT
                or int(fit["seed"]) != series.seed
                or str(fit["donor"]) != series.donor
            ):
                msg = f"Mismatched run metadata in {path}, expected {model.value} and {series}"
                raise ComparisonError(msg)
        if bool(fit["failed"]):
            # A solver exception leaves no fitted trajectory. Never substitute
            # a population score for an absent trajectory.
            return _Metrics(status="failed", step_error_pct=CAP, decay_error_pct=CAP)
        for key in ("t", "Pkin", "tau_true"):
            datum = fit[key]
            anchor = _reference(key)
            if datum.shape != anchor.shape or not np.allclose(
                datum, anchor, rtol=REFERENCE_RTOL, atol=REFERENCE_ATOL
            ):
                msg = f"{key} in {path} differs from the original simulation"
                raise ComparisonError(msg)
        return _metrics(
            matrix=fit["K"],
            fitted=fit["P"],
            truth=fit["Pkin"],
            lifetimes=fit["tau"],
            reference=fit["tau_true"],
        )


def _grid_scores(series: _Series) -> dict[str, _Metrics]:
    fraction = series.occupancy_pct / PERCENT
    folder = f"d{series.resolution:.1f}_f{fraction:.2f}_n{DELAYS}_k1"
    path = GRID / folder / f"{series.seed}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        record["donor"] != series.donor
        or record["seed"] != series.seed
        or record["f"] != fraction
        or record["d"] != series.resolution
        or record["n_delays"] != DELAYS
        or record["noise_scale"] != 1
    ):
        msg = f"Mismatched archive metadata in {path}, expected {series}"
        raise ComparisonError(msg)
    scores: dict[str, _Metrics] = {}
    for name, label in GRID_INPUTS.items():
        fit = record["inputs"][label]
        if fit["status"] != "ok":
            scores[name] = _Metrics(status="failed", decay_error_pct=CAP)
            continue
        errors = np.asarray(fit["lifetime_err_pct"], dtype=float)
        decay = _pooled(np.log1p(errors / PERCENT))
        scores[name] = _Metrics(status="decay_only", decay_error_pct=min(decay, CAP))
    return scores


def _weight_controls() -> dict[_Series, _Metrics]:
    with WEIGHTS.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    # A separate experiment supplied the original weighting table. Its q
    # baseline differs slightly from the SI series even for the same seed.
    controls = {
        _Series(MAIN, float(row["d"]), int(row["seed"]), row["donor"]): _Metrics(
            status="ok",
            step_error_pct=float(row["err_invsigma"]),
            weighting_q_error_pct=float(row["err_q"]),
        )
        for row in rows
    }
    if len(controls) != len(rows) or len(rows) != len(WEIGHT_LIMITS) * len(SEEDS):
        msg = f"Expected a unique weight comparison for each limit and seed in {WEIGHTS}"
        raise ComparisonError(msg)
    return controls


def _supplementary_scores(path: Path, series: _Series, model: BModel) -> dict[str, _Metrics]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(GRID_INPUTS) or {r["input"] for r in rows} != set(GRID_INPUTS):
        msg = f"Expected one score for each grid input in {path}"
        raise ComparisonError(msg)
    scores: dict[str, _Metrics] = {}
    for row in rows:
        if (
            row["model"] != model.value
            or int(row["occupancy"]) != series.occupancy_pct
            or float(row["resolution"]) != series.resolution
            or int(row["seed"]) != series.seed
            or row["donor"] != series.donor
            or row["status"] not in ("ok", "failed")
        ):
            msg = f"Mismatched supplementary record in {path}, expected {model.value} and {series}"
            raise ComparisonError(msg)
        if row["status"] == "failed":
            scores[row["input"]] = _Metrics(status="failed", decay_error_pct=CAP)
            continue
        tau = np.array([float(row[f"tau_{i}"]) for i in range(1, STATES)])
        if np.any(tau <= 0) or np.any(np.diff(tau) < 0):
            msg = f"Expected positive sorted lifetimes in {path}, got {tau}"
            raise ComparisonError(msg)
        decay = _pooled(np.log(tau / _reference("tau_true")))
        if not np.isclose(decay, float(row["error_pct"])):
            msg = f"Stored pooled decay error in {path} disagrees with the fitted lifetimes"
            raise ComparisonError(msg)
        scores[row["input"]] = _Metrics(status="decay_only", decay_error_pct=min(decay, CAP))
    return scores


def _series(runs: Path, *, allow_partial: bool = False) -> Iterator[_Series]:
    # A missing occupancy directory must not silently remove a whole series.
    pairs = {(occupancy, limit) for occupancy in (*OCCUPANCIES, MAIN) for limit in BANDS}
    if allow_partial:
        pairs = {(MAIN, limit) for limit in BANDS}
        for path in runs.glob("*/b*/*.npz"):
            occupancy = int(path.parent.name[1:])
            _, limit_text, _ = path.stem.rsplit("_", 2)
            pairs.add((occupancy, float(limit_text)))
        for path in (runs.parent / "supplementary").glob("*/b*/*.csv"):
            pairs.add((int(path.parent.name[1:]), float(path.stem.split("_")[0])))
    donors = json.loads((DONOR_DIR / "donors.json").read_text(encoding="utf-8"))
    for occupancy, limit in sorted(pairs):
        names = [row["pdb"] for row in donors[f"{limit:.1f}"]]
        if occupancy == MAIN:
            yield _Series(occupancy, limit, NOISELESS, "")
        for seed in SEEDS:
            yield _Series(occupancy, limit, seed, names[seed % len(names)])


def _rows(runs: Path, *, allow_partial: bool) -> Iterator[_Row]:
    controls = _weight_controls()
    for series in _series(runs, allow_partial=allow_partial):
        main = series.occupancy_pct == MAIN
        names = INPUTS if main else tuple(GRID_INPUTS)
        if main and series.resolution in WEIGHT_LIMITS and series.seed != NOISELESS:
            names = (*names, "invsigma")
        grid = _grid_scores(series) if series.seed != NOISELESS else {}
        for name in names:
            if not main:
                original = grid[name]
            elif name == "invsigma":
                original = controls[series]
            else:
                original = _read_fit(ARCHIVE / series.filename(name), series, model=None)
            yield _Row("original", series, name, original)
        for model in BModel:
            arm = Path(model.value) / f"b{series.occupancy_pct}"
            extra = (
                runs.parent / "supplementary" / arm / f"{series.resolution:.1f}_{series.seed}.csv"
            )
            if not main and extra.is_file():
                for name, score in _supplementary_scores(extra, series, model).items():
                    yield _Row(model.value, series, name, score)
                continue
            q_error: float | None = None
            for name in names:
                path = runs / arm / series.filename(name)
                if allow_partial and not path.is_file():
                    continue
                metrics = _read_fit(path, series, model=model)
                if name == "qfofo":
                    q_error = metrics.step_error_pct
                elif name == "invsigma":
                    metrics = replace(metrics, weighting_q_error_pct=q_error)
                yield _Row(model.value, series, name, metrics)


def _write(output: Path, rows: Iterable[_Row]) -> None:
    # Validate the entire comparison before replacing a previous table.
    records = [
        {
            "model": row.model,
            **asdict(row.series),
            "input": row.name,
            **asdict(row.metrics),
        }
        for row in rows
    ]
    columns = (
        "model",
        "occupancy_pct",
        "resolution",
        "seed",
        "input",
        "donor",
        "step_error_pct",
        "decay_error_pct",
        "population_error_pct",
        "status",
        "exact_chain",
        "weighting_q_error_pct",
    )
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    log.info("scored kinetic fits", rows=len(records), output=str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--output", type=Path, default=HERE / "scores.csv")
    parser.add_argument("--allow-partial", action="store_true", help="preview unfinished runs")
    args = parser.parse_args()
    _write(args.output, _rows(args.runs, allow_partial=args.allow_partial))

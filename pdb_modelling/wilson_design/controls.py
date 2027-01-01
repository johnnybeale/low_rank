"""repeat the two illustrated CKD fits and check the beamtime error scale"""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final, Literal, TypeAlias
from unittest.mock import patch

import numpy as np
import structlog

from paper.scripts.matched_populations import matched_populations

from ..wilson_kinetics.run import _Quadrature, si, sweep
from ..wilson_kinetics.settings import PERCENT, SEEDS
from .beam import MODEL, Data, _riso, guide
from .beam_scores import EVALUATION_TIMES, _donors, _step_error, _truth
from .settings import HERE

log = structlog.get_logger()
ARCHIVE: Final = HERE.parents[1] / "paper" / "planning" / "drafts" / "examples_3A"
EXAMPLE_SEED: Final = 0
I3: Final = 3
I4: Final = 4
LIMIT: Final = 2.5
CUTOFFS: Final = (LIMIT, 3.0, 4.0)
PROBE_DELAY: Final = 1e-8  # 10 ns in the experimental comparison
PROBE_OCCUPANCY: Final = 0.25
QUANTILES: Final = (0.25, 0.5, 0.75)
Row: TypeAlias = dict[str, float | int | str]


class ControlError(ValueError):
    """A saved example is inconsistent with the reported experiment."""


@dataclass(frozen=True)
class _Example:
    panel: str
    archive: str
    resolution: float
    delays: int
    occupancy_pct: int

    @property
    def filename(self) -> str:
        return f"qfofo_{self.resolution:.1f}_{EXAMPLE_SEED}.npz"


# These are the specific examples selected in paper/scripts/fig_part2ab.py.
EXAMPLES: Final = (_Example("4c", "n8_25", 2.5, 8, 30), _Example("4d", "b5", 3.0, 28, 5))


@dataclass(frozen=True)
class _Probe:
    measurement: Literal["half_sets", "light_dark"]
    patterns: int
    scale: float
    measured: tuple[float, ...]
    previous: tuple[float, ...]


# Targets from the header of paper/scripts/decision_guide.py (commit 098be70).
# The calibration seeds were not archived. This is a check on the beamtime seeds.
PROBES: Final = (
    _Probe("half_sets", 16000, 4.0, (15.1, 12.6, 9.5), (15.4, 12.9, 10.4)),
    _Probe("light_dark", 32000, 2.75, (12.8, 9.8, 7.1), (13.4, 10.3, 8.1)),
)


def _score(path: Path, example: _Example, model: str) -> Row:
    with np.load(path, allow_pickle=False) as fit:
        if bool(fit["failed"]):
            msg = f"Example fit failed for {path}"
            raise ControlError(msg)
        donor = _donors(example.resolution)[EXAMPLE_SEED]
        if model == MODEL and (
            int(fit["seed"]) != EXAMPLE_SEED
            or str(fit["donor"]) != donor
            or str(fit["b_model"]) != MODEL
            or not np.isclose(float(fit["occupancy"]), example.occupancy_pct / PERCENT)
        ):
            msg = f"Inconsistent donor, seed, occupancy or B model for {path}"
            raise ControlError(msg)
        rates, expected, true_frames, truth = _truth(example.delays)
        np.testing.assert_allclose(fit["t"], expected, atol=0)
        np.testing.assert_allclose(fit["Pkin"], true_frames, atol=1e-9)
        np.testing.assert_allclose(fit["tau_true"], 1 / rates, atol=0)
        fitted = matched_populations(fit, EVALUATION_TIMES)
        error, status = _step_error(fit["K"], rates)
        if status != "ok":
            msg = f"Cannot compare individual step lifetimes for {path}, status {status}"
            raise ControlError(msg)
        return dict(
            panel=example.panel,
            model=model,
            occupancy_pct=example.occupancy_pct,
            resolution=example.resolution,
            delays=example.delays,
            seed=EXAMPLE_SEED,
            donor=donor,
            step_error_pct=error,
            population_error_pct=float(PERCENT * np.mean(np.abs(fitted - truth).sum(axis=0)) / 2),
            i3_lifetime_ratio=float(rates[I3] / fit["K"][I4, I3]),
            i4_peak_ratio=float(fitted[I4].max() / truth[I4].max()),
        )


def _fit(example: _Example) -> list[Row]:
    original = _score(ARCHIVE / example.archive / example.filename, example, "original")
    simulate = sweep.simulate_data

    def with_delays(params: Data, index: int) -> Data:
        experiment: Data = simulate(dict(params, n_delays=example.delays), index)
        return experiment

    with TemporaryDirectory(dir=HERE) as staging:
        with patch.object(sweep, "simulate_data", with_delays):
            si.run_task(
                staging,
                example.resolution,
                EXAMPLE_SEED,
                ["qfofo"],
                b_model=MODEL,
                occupancy=example.occupancy_pct / PERCENT,
            )
        result = Path(staging) / example.filename
        uniform = _score(result, example, MODEL)
        result.replace(HERE / f"example_{example.panel}.npz")
    return [original, uniform]


def _measure(probe: _Probe, scale: float, seed: int) -> list[Row]:
    # Simulate and convert once to 2.5 Å, then evaluate nested reflection sets.
    params = dict(
        n_delays=1,
        t=[PROBE_DELAY],
        f=PROBE_OCCUPANCY,
        dmin=LIMIT,
        b_model=MODEL,
        noise="donor",
        noise_scale=scale,
    )
    data = sweep.simulate_data(params, seed)
    reference = data["Fd_obs"]
    second = data["Fd_obs2"] if probe.measurement == "half_sets" else data["Ft_obs"][0]
    rows: list[Row] = []
    for cutoff in CUTOFFS:
        selected = data["s2"] <= cutoff**-2
        rows.append(
            dict(
                measurement=probe.measurement,
                scale=scale,
                cutoff=cutoff,
                seed=seed,
                donor=str(data["extra"]["donor"]),
                reflections=int(selected.sum()),
                riso_pct=PERCENT * _riso(reference[selected], second[selected]),
            )
        )
    return rows


def _calibration() -> tuple[list[Row], list[Row]]:
    runs: list[Row] = []
    summaries: list[Row] = []
    for probe in PROBES:
        for source, scale in (
            ("historical_check", probe.scale),
            ("counting_law", float(guide.k_of(probe.patterns))),
        ):
            values = [_measure(probe, scale, seed) for seed in SEEDS]
            runs.extend(row for rows in values for row in rows)
            for i, cutoff in enumerate(CUTOFFS):
                errors = np.asarray([rows[i]["riso_pct"] for rows in values], dtype=float)
                q1, median, q3 = np.quantile(errors, QUANTILES)
                summaries.append(
                    dict(
                        measurement=probe.measurement,
                        scale_source=source,
                        scale=scale,
                        cutoff=cutoff,
                        measured_pct=probe.measured[i],
                        historical_simulated_pct=(
                            probe.previous[i] if source == "historical_check" else ""
                        ),
                        uniform_q25_pct=float(q1),
                        uniform_median_pct=float(median),
                        uniform_q75_pct=float(q3),
                    )
                )
    return runs, summaries


def _write(filename: str, rows: list[Row]) -> None:
    with (HERE / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    log.info("wrote control results", file=filename, rows=len(rows))


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quadrature", type=Path)
    args = parser.parse_args()
    context = (
        patch.object(sweep.em, "french_wilson", _Quadrature(args.quadrature))
        if args.quadrature
        else nullcontext()
    )
    with context:
        _write("examples.csv", [row for example in EXAMPLES for row in _fit(example)])
        measurements, medians = _calibration()
        _write("calibration_seeds.csv", measurements)
        _write("calibration.csv", medians)


if __name__ == "__main__":
    _main()

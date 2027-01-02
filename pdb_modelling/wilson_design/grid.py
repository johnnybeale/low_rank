"""paired TtCarH sampling and uncertainty series at 30% occupancy"""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import Final
from unittest.mock import patch

import numpy as np
import structlog

from ..wilson import BModel
from ..wilson.settings import BANDS
from ..wilson_kinetics.occupancy import Row, _fit, _Reference, _score, _Series
from ..wilson_kinetics.run import _Quadrature, sweep
from ..wilson_kinetics.settings import DELAYS, MAIN, NOISELESS, SEEDS
from .settings import CONDITIONS, GRID, TIME_RANGE

log = structlog.get_logger()
DEFAULT_SEEDS: Final = (*SEEDS, NOISELESS)


def _at_delays(base: _Series, count: int) -> _Series:
    delays = np.logspace(*TIME_RANGE, count)
    return replace(base, delays=delays, populations=sweep.pop.activated(delays))


def _noiseless(series: _Series) -> list[Row]:
    dark = np.abs(series.factors[0])
    delta = np.abs(series.light_factors(MAIN)) - dark
    maps = series.grid.q_maps(delta, np.ones_like(dark))
    return [
        _score(series, None, MAIN, name, data)
        for name, data in (("qfofo", maps), ("dF_sigma", delta.T))
    ]


def _save(path: Path, rows: list[Row], count: int, scale: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=[*rows[0], "delays", "scale"], lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "delays": count, "scale": scale})
    temporary.replace(path)


def _run(limit: float, seeds: list[int], destination: Path) -> None:
    base = _Series.prepare(BModel.UNIFORM, limit)
    for seed in seeds:
        for count, scale in CONDITIONS:
            # The previous uniform-B run already contains the shared 28-delay reference.
            if (count, scale) == (DELAYS, 1) or (seed == NOISELESS and scale > 1):
                continue
            path = destination / f"d{limit:.1f}_n{count}_k{scale}" / f"{seed}.csv"
            if path.exists():
                continue
            start = monotonic()
            series = _at_delays(base, count)
            if seed == NOISELESS:
                rows = _noiseless(series)
            else:
                reference = _Reference.measure(series, seed, scale=scale)
                rows = _fit(series, reference, MAIN)
            _save(path, rows, count, scale)
            log.info("finished series", file=str(path), seconds=round(monotonic() - start, 2))


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("limits", nargs="+", type=float, choices=list(BANDS))
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=DEFAULT_SEEDS, default=DEFAULT_SEEDS
    )
    parser.add_argument("--output", type=Path, default=GRID)
    parser.add_argument("--quadrature", type=Path)
    args = parser.parse_args()
    context = (
        patch.object(sweep.em, "french_wilson", _Quadrature(args.quadrature))
        if args.quadrature
        else nullcontext()
    )
    with context:
        for limit in args.limits:
            _run(limit, args.seeds, args.output)


if __name__ == "__main__":
    _main()

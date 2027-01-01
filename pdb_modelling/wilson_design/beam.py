"""repeat the three-day TtCarH beamtime experiment with a uniform Wilson B"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any, Final, TypeAlias
from unittest.mock import patch

import numpy as np
import structlog

from ..wilson import BModel
from ..wilson_kinetics.run import Values, _Quadrature, si, sweep
from ..wilson_kinetics.settings import PERCENT, SEEDS

log = structlog.get_logger()
guide = import_module("paper.scripts.decision_guide")
OUTPUT: Final = Path(__file__).resolve().parent / "beam"
OCCUPANCIES: Final = tuple(round(b * PERCENT) for b in guide.OCC)
BASELINE_OFFSET: Final = 3000
DARK_REFERENCE_DELAYS: Final = 2
HALF_PATTERNS: Final = float(guide.TOTAL / 2)
MODEL: Final = BModel.UNIFORM.value
Data: TypeAlias = dict[str, Any]


class BaselineMismatchError(ValueError):
    """The pooled and single-delay reference draws use different donors."""


def _riso(reference: Values, measurement: Values) -> float:
    total = reference.sum()
    return float(np.abs(reference - measurement * total / measurement.sum()).sum() / total)


def _light_scale(delays: int) -> float:
    return float(guide.k_of(HALF_PATTERNS / delays))


@lru_cache(maxsize=1)
def _dark_controls(limit: float, delays: int, seed: int) -> tuple[float, Values]:
    # The two intervening light frames determine the position of the second
    # dark draw in the original RNG stream. Neither dark depends on occupancy.
    params = dict(
        n_delays=DARK_REFERENCE_DELAYS,
        f=guide.OCC[0],
        dmin=limit,
        b_model=MODEL,
        noise="donor",
        noise_scale=_light_scale(delays),
    )
    paired = sweep.simulate_data(params, seed)
    baseline = sweep.simulate_data(params, seed + BASELINE_OFFSET)
    if paired["extra"]["donor"] != baseline["extra"]["donor"]:
        msg = f"Unmatched baseline donor for {limit} Å and seed {seed}"
        raise BaselineMismatchError(msg)
    return _riso(paired["Fd_obs"], paired["Fd_obs2"]), baseline["Fd_obs"]


def _run(directory: Path, limit: float, delays: int, occupancy: int, seed: int) -> None:
    fraction = occupancy / PERCENT
    folder = directory / guide.tag(limit, fraction, delays)
    filename = f"qfofo_{limit:.1f}_{seed}.npz"
    target = folder / filename
    if target.is_file():
        return
    start = monotonic()
    light = _light_scale(delays)
    dark = float(guide.k_of(HALF_PATTERNS))
    dark_pair, reference = _dark_controls(limit, delays, seed)
    simulate = sweep.simulate_data
    measurements: dict[str, float] = {}

    def simulate_beamtime(params: Data, index: int) -> Data:
        experiment: Data = simulate(
            dict(params, n_delays=delays, noise_scale=light, noise_scale_dark=dark), index
        )
        pooled = experiment["Fd_obs"]
        measurements["riso_ld"] = max(_riso(pooled, frame) for frame in experiment["Ft_obs"])
        measurements["riso_base"] = _riso(reference, pooled)
        return experiment

    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as staging:
        with patch.object(sweep, "simulate_data", simulate_beamtime):
            si.run_task(staging, limit, seed, ["qfofo"], b_model=MODEL, occupancy=fraction)
        temporary = Path(staging) / filename
        with np.load(temporary, allow_pickle=False) as fit:
            result = dict(fit)
        np.savez(
            temporary,
            **result,
            riso_ld=measurements["riso_ld"],
            riso_base=measurements["riso_base"],
            k_light=light,
            k_dark=dark,
            b=fraction,
            n_delays=delays,
            riso_dd=dark_pair,
        )
        temporary.replace(target)
    log.info(
        "beamtime fit",
        file=str(target),
        failed=bool(result["failed"]),
        seconds=round(monotonic() - start, 2),
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("limits", nargs="+", type=float, choices=guide.RES)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--delays", nargs="+", type=int, choices=guide.NS, default=guide.NS)
    parser.add_argument(
        "--occupancies", nargs="+", type=int, choices=OCCUPANCIES, default=OCCUPANCIES
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--quadrature", type=Path)
    args = parser.parse_args()
    context = (
        patch.object(sweep.em, "french_wilson", _Quadrature(args.quadrature))
        if args.quadrature
        else nullcontext()
    )
    with context:
        for limit in args.limits:
            for seed in args.seeds:
                for delays in args.delays:
                    for occupancy in args.occupancies:
                        _run(args.output, limit, delays, occupancy, seed)


if __name__ == "__main__":
    _main()

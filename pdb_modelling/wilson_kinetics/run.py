"""paired resolution series on the manuscript's native grids"""

from __future__ import annotations

import argparse
import ctypes
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from time import monotonic
from typing import Final, TypeAlias
from unittest.mock import patch

import numpy as np
import structlog
from numpy.typing import NDArray

from ..wilson import BModel
from ..wilson.settings import BANDS
from .settings import MAIN, NOISELESS, OCCUPANCIES, PERCENT, SEEDS, WEIGHT_LIMITS

si = import_module("paper.scripts.si_runs")
sweep = import_module("sweep")
log = structlog.get_logger()
Values: TypeAlias = NDArray[np.float64]
OUTPUT: Final = Path(__file__).resolve().parent / "runs"
SHELL_COUNT: Final = 20
MINIMUM_MEAN: Final = 1e-6
BUFFER_COUNT: Final = 6


class _Quadrature:
    """Use the same 120 French–Wilson nodes with vectorised exponential evaluation."""

    def __init__(self, library: Path) -> None:
        self.integrate = ctypes.CDLL(str(library.resolve())).integrate
        self.integrate.argtypes = [ctypes.c_long, *([ctypes.c_void_p] * BUFFER_COUNT)]
        self.integrate.restype = None

    def __call__(
        self, observed: Values, sigma: Values, s2: Values, centric: NDArray[np.bool_]
    ) -> tuple[Values, Values]:
        edges = np.quantile(s2, np.linspace(0, 1, SHELL_COUNT + 1))
        shell = np.clip(np.searchsorted(edges, s2) - 1, 0, SHELL_COUNT - 1)
        means = np.array(
            [max(float(np.mean(observed[shell == i])), MINIMUM_MEAN) for i in range(SHELL_COUNT)]
        )[shell]
        amplitudes = np.empty(len(observed))
        deviations = np.empty(len(observed))
        arrays = observed, sigma, means, centric, amplitudes, deviations
        if any(not x.flags.c_contiguous or x.shape != (len(observed),) for x in arrays):
            msg = "Expected aligned, contiguous vectors"
            raise ValueError(msg)
        if centric.dtype != np.bool_ or any(
            x.dtype != np.float64 for x in arrays if x is not centric
        ):
            msg = "Expected float64 observations and a Boolean centric flag"
            raise TypeError(msg)
        self.integrate(len(observed), *(x.ctypes.data for x in arrays))
        return amplitudes, deviations


def _run(model: BModel, limit: float, occupancy: int, seed: int) -> None:
    directory = OUTPUT / model.value / f"b{occupancy}"
    inputs = list(si.INPUTS) if occupancy == MAIN else ["qfofo", "dF_sigma"]
    if occupancy == MAIN and limit in WEIGHT_LIMITS and seed >= 0:
        inputs.append("invsigma")
    start = monotonic()
    si.run_task(
        str(directory), limit, seed, inputs, b_model=model.value, occupancy=occupancy / PERCENT
    )
    log.info(
        "finished series",
        model=model.value,
        resolution=limit,
        seed=seed,
        occupancy=occupancy,
        seconds=round(monotonic() - start, 2),
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=BModel, choices=list(BModel))
    parser.add_argument("limits", nargs="+", type=float, choices=list(BANDS))
    parser.add_argument(
        "--occupancies", nargs="+", type=int, choices=[MAIN, *OCCUPANCIES], default=[MAIN]
    )
    parser.add_argument("--seeds", nargs="+", type=int, choices=[*SEEDS, NOISELESS])
    parser.add_argument("--quadrature", type=Path, help="optional Accelerate library on macOS")
    args = parser.parse_args()
    context = (
        patch.object(sweep.em, "french_wilson", _Quadrature(args.quadrature))
        if args.quadrature
        else nullcontext()
    )
    with context:
        for occupancy in args.occupancies:
            for limit in args.limits:
                seeds = args.seeds or ([*SEEDS, NOISELESS] if occupancy == MAIN else SEEDS)
                for seed in seeds:
                    _run(args.model, limit, occupancy, seed)


if __name__ == "__main__":
    _main()

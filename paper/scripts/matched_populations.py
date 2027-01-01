"""propagate fitted populations in the state order used for scoring"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm  # type: ignore[import-untyped]  # SciPy ships without stubs.

if TYPE_CHECKING:
    from collections.abc import Mapping

FloatArray: TypeAlias = NDArray[np.float64]
# Matrix exponentiation and the fitted exponential expansion differ by up to 2.1e-8.
POPULATION_ATOL: Final = 1e-6


class InitialPopulationError(ValueError):
    """The initial population cannot be verified against the fitted trajectory."""


def matched_populations(run: Mapping[str, FloatArray], delays: FloatArray) -> FloatArray:
    """Evaluate a fitted trajectory after matching states to their reference signals.

    Parameters
    ----------
    run
        Matched rate matrix K, fitted populations P at times t and optional initial vector p0.
        Older fits started in a single state but did not record its index after matching.
    delays
        Evaluation times in seconds.

    Returns
    -------
    FloatArray
        Populations with one row per matched state and one column per evaluation time.

    Raises
    ------
    InitialPopulationError
        If the saved trajectory is inconsistent or its initial state cannot be identified.
    """
    matrix, times, fitted = run["K"], run["t"], run["P"]
    states = matrix.shape[0] if matrix.ndim else 0
    if (
        not states
        or matrix.shape != (states, states)
        or times.ndim != 1
        or not times.size
        or fitted.shape != (states, times.size)
        or delays.ndim != 1
    ):
        msg = f"Incompatible shapes: {matrix.shape}, {times.shape}, {fitted.shape}, {delays.shape}"
        raise InitialPopulationError(msg)
    if not all(np.isfinite(array).all() for array in (matrix, times, fitted, delays)):
        msg = "Non-finite rate matrix, delays or fitted populations"
        raise InitialPopulationError(msg)

    # Each column is the trajectory from one possible starting state. Use every saved delay.
    candidates = np.asarray(expm(times[:, None, None] * matrix), dtype=np.float64)
    if "p0" in run:
        initial = run["p0"]
        if initial.shape != (states,) or not np.allclose(
            candidates @ initial,
            fitted.T,
            rtol=0,
            atol=POPULATION_ATOL,
        ):
            msg = f"Saved initial vector {initial} does not reproduce the fitted populations"
            raise InitialPopulationError(msg)
    else:
        errors = np.max(np.abs(candidates - fitted.T[:, :, None]), axis=(0, 1))
        matches = np.flatnonzero(errors <= POPULATION_ATOL)
        if matches.size != 1:
            msg = f"Expected a unique starting state, found {matches.size} with errors {errors}"
            raise InitialPopulationError(msg)
        initial = np.eye(states)[matches[0]]

    return np.asarray(expm(delays[:, None, None] * matrix) @ initial, dtype=np.float64).T

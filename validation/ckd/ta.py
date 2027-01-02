"""compare both CKD signal criteria on the reversible example in Section 3.1"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import sqrt
from pathlib import Path
from typing import Any, Final, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

import datasets
import lowrank
import resolve
from ckd_signal import DEFAULT_SIGNAL_BUDGET

# The tutorial writes publication files on import. Recreate its second dataset here.
GROUND: Final = (500.0, 40.0, 1.0)
CENTRES: Final = (450.0, 530.0, 610.0)
INITIAL: Final = np.array([1.0, 0.0, 0.0])
TRUE_REVERSE: Final = 1.0  # per ps
TRUE_EDGES: Final = [(0, 1, 1.0), (1, 0, TRUE_REVERSE), (1, 2, 0.05)]
NOISE: Final = 0.01
FRACTION: Final = 1.0
RANDOM_STARTS: Final = 60
SEED: Final = 0
Real: TypeAlias = NDArray[np.float64]
Fit: TypeAlias = dict[str, Any]


class _Check(TypedDict):
    reverse_per_ps: float
    feasible: bool
    signal_loss: float


def _loss(solution: Fit, scale: Real) -> float:
    # Independently propagate the row scales with the pseudoinverse of P.
    leverage = np.linalg.norm(np.linalg.pinv(solution["P"]), axis=0)
    standardised = solution["A_abs"] / (scale[:, None] * leverage)
    return float(np.mean(np.minimum(standardised, 0.0) ** 2, axis=0).max())


def _check_scheme(space: resolve.KineticSpace, scale: Real, *, reverse: float) -> _Check:
    # As in ta_tutorial.py, preserve the fitted eigenvalues at each fixed reverse rate.
    forward_sum = float(space.rates.sum()) - reverse
    product = float(space.rates.prod())
    forward = (forward_sum + sqrt(forward_sum**2 - 4 * product)) / 2
    edges = [(0, 1, forward), (1, 0, reverse), (1, 2, product / forward)]
    matrix = lowrank.K_from_edges(len(INITIAL), edges)
    modes = resolve._model_M(matrix, INITIAL, space.rates)
    theta = space.theta_of(modes)
    return _Check(
        reverse_per_ps=reverse,
        feasible=bool(space.infeasibility(theta, FRACTION) < resolve.FEAS_TOL),
        signal_loss=_loss(space.unpack(theta, FRACTION), scale),
    )


def _analyse(data: Real, truth: Fit, ground: Real, *, budget: float | None) -> Fit:
    fit = resolve.resolve(
        data,
        truth["t"],
        n=len(INITIAL),
        p0=INITIAL,
        g=ground,
        n_random=RANDOM_STARTS,
        seed=SEED,
        alpha_fixed=FRACTION,
        signal_budget=budget,
    )
    space = fit["space"]
    residual = data - space.DAS @ space.B
    local = np.linalg.norm(residual, axis=1) / sqrt(data.shape[1] - len(INITIAL))
    scale = np.maximum(local, space.sigma)
    solutions = fit["solutions"]
    selected = next(s["kind"] for s in solutions if s["K"] is fit["K"])
    fallback = selected == "least-infeasible"
    # Ranges in resolve are aligned to the preferred solution. Identify A, B, C by spectra.
    order, _, _ = lowrank.match(truth["A"].T, fit["A"].T)
    first, middle, last = map(int, order)
    ranges = resolve.rate_constant_ranges(fit)
    reverse_range = ranges.get((middle, first), (0.0, 0.0))
    maximum_loss = max(_loss(s, scale) for s in solutions) if not fallback else None
    return {
        "signal_budget": budget,
        "lifetimes_ps": (1 / space.rates).tolist(),
        "relative_residual": float(fit["resid"]),
        "feasible_chains": int(fit["n_feasible_candidates"]),
        "solution_counts": dict(Counter(s["kind"] for s in solutions)),
        "selected": selected,
        "fallback": fallback,
        "preferred_edges": None if fallback else int(fit["n_edges"]),
        "preferred_rates_per_ps": None
        if fallback
        else {
            name: float(fit["K"][j, i])
            for name, i, j in (("AB", first, middle), ("BA", middle, first), ("BC", middle, last))
        },
        "sampled_reverse_range_per_ps": None if fallback else reverse_range,
        "mean_relative_spectral_error": (
            None if fallback else float(lowrank.score(truth, fit["A"], fit["P"])["err_A"])
        ),
        "spread": None if fallback else float(fit["spread"]),
        "band_coverage": None if fallback else float(resolve.coverage(fit, truth)),
        "largest_accepted_signal_loss": maximum_loss,
        "checked_schemes": [
            _check_scheme(space, scale, reverse=reverse) for reverse in (0.0, TRUE_REVERSE)
        ],
    }


def _compare() -> Fit:
    matrix = lowrank.K_from_edges(len(INITIAL), TRUE_EDGES)
    data, truth = datasets.make(
        matrix, INITIAL, list(CENTRES), ground=GROUND, noise=NOISE, seed=SEED
    )
    ground = lowrank.gaussian_spectra(truth["wl"], [GROUND[0]], GROUND[1], GROUND[2])[:, 0]
    return {
        "seed": SEED,
        "random_starts": RANDOM_STARTS,
        "noise": NOISE,
        "fixed_fraction": FRACTION,
        "legacy": _analyse(data, truth, ground, budget=None),
        "consolidated": _analyse(data, truth, ground, budget=DEFAULT_SIGNAL_BUDGET),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    report = json.dumps(_compare(), indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report + "\n", encoding="utf-8")

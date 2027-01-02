"""compare the two CKD signal constraints on paired noisy CarH series"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Final, TypeAlias

import numpy as np
import structlog
from numpy.typing import NDArray

import lowrank
import resolve
from ckd_signal import DEFAULT_SIGNAL_BUDGET
from paper.scripts import si_runs

log = structlog.get_logger()
Fit: TypeAlias = dict[str, Any]
Record: TypeAlias = dict[str, float | int | str | bool | None]
Real: TypeAlias = NDArray[np.float64]
PERCENT: Final = 100.0
LIFETIME_CAP: Final = 1000.0
SEEDS: Final = tuple(seed for seed in si_runs.SEEDS if seed >= 0)
POPULATION_ATOL: Final = 1e-12
ARCHIVE: Final = Path(__file__).resolve().parents[2] / "ra_si_runs" / "results"
MODES: Final = {"legacy": None, "aggregate": DEFAULT_SIGNAL_BUDGET}


def _metrics(matrix: Real, populations: Real, rates: Real, data: si_runs.SimulationInput) -> Record:
    # Match Appendix B's microscopic step scoring, including its cap for Fig. 3.
    step_rates = np.diag(matrix, k=-1)
    valid = bool(np.all(step_rates > 0))
    error = None
    if valid:
        ratio = step_rates * data.lifetimes
        error = float(PERCENT * np.expm1(np.sqrt(np.mean(np.log(ratio) ** 2))))
    transitions = (matrix > resolve.EDGE_REL * rates.min()) & ~np.eye(len(matrix), dtype=bool)
    truth: NDArray[np.bool_] = np.eye(len(matrix), k=-1, dtype=bool)
    population_error = np.mean(np.abs(populations - data.populations).sum(axis=0)) / 2
    return dict(
        exact_chain=bool(np.array_equal(transitions, truth)),
        positive_steps=valid,
        lifetime_pct=error,
        capped_pct=LIFETIME_CAP if error is None else min(error, LIFETIME_CAP),
        population_pct=float(PERCENT * population_error),
    )


def _archive(resolution: float, seed: int, data: si_runs.SimulationInput) -> Record:
    with np.load(ARCHIVE / f"{data.name}_{resolution:.1f}_{seed}.npz") as saved:
        np.testing.assert_equal(bool(saved["failed"]), False)
        np.testing.assert_allclose(saved["Pkin"], data.populations, atol=POPULATION_ATOL)
        np.testing.assert_allclose(saved["tau_true"], data.lifetimes)
        return _metrics(saved["K"], saved["P"], 1 / saved["tau"], data)


def _loss(fit: Fit) -> float:
    # Check the returned solutions independently of the production profiling routine.
    space = fit["space"]
    rows = space.rows
    residual = space.X[rows] - space.DAS_c @ space.B
    local = np.linalg.norm(residual, axis=1) / np.sqrt(len(space.t) - space.n)
    scale = np.maximum(space.sigma, local)
    worst = 0.0
    for solution in fit["solutions"]:
        leverage = np.linalg.norm(np.linalg.pinv(solution["P"]), axis=0)
        deficit = np.maximum(-solution["A_abs"][rows], 0)
        loss = np.mean((deficit / (scale[:, None] * leverage)) ** 2, axis=0)
        worst = max(worst, float(loss.max()))
    return worst


def _fit(data: si_runs.SimulationInput, *, seed: int, budget: float | None) -> Record:
    fit = resolve.resolve(
        data.signal,
        data.delays,
        n=len(si_runs.INITIAL_POPULATIONS),
        p0=si_runs.INITIAL_POPULATIONS,
        g=data.reference,
        g_floor=data.floor,
        max_rows=si_runs.MAX_ROWS,
        n_random=si_runs.RANDOM_STARTS,
        seed=max(seed, 0),
        signal_budget=budget,
    )
    matched, _, _ = lowrank.match(data.state_signals.T, fit["A"].T)
    order = [i for i in range(fit["n"]) if i not in matched] + matched.tolist()
    scores = _metrics(fit["K"][np.ix_(order, order)], fit["P"][order], fit["rates"], data)
    solutions = fit["solutions"]
    selected = next(s for s in solutions if s["K"] is fit["K"])
    result: Record = dict(
        **scores,
        selected=selected["kind"],
        candidates=fit["n_feasible_candidates"],
        continuous=sum(s["kind"] == "sparse" for s in solutions),
        alpha=float(fit["alpha"]),
    )
    if budget is not None:
        result["max_loss"] = _loss(fit) if fit["feasible"] else None
    return result


def _run(args: argparse.Namespace) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as output:
        writer = None
        for resolution in args.resolutions:
            for seed in args.seeds:
                for data in si_runs.simulation_inputs(resolution, seed, inputs=args.inputs):
                    record: Record = dict(
                        d=resolution, seed=seed, donor=data.donor, input=data.name
                    )
                    for name, value in _archive(resolution, seed, data).items():
                        record[f"stored_{name}"] = value
                    for mode, budget in MODES.items():
                        for name, value in _fit(data, seed=seed, budget=budget).items():
                            record[f"{mode}_{name}"] = value
                    if writer is None:
                        writer = csv.DictWriter(
                            output, fieldnames=list(record), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(record)
                    output.flush()
                    log.info("paired CKD fit", **record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New CSV file for the paired measurements")
    parser.add_argument(
        "--resolutions", nargs="+", type=float, choices=si_runs.RES, default=si_runs.RES
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        choices=si_runs.SEEDS,
        default=SEEDS,
        help="Noise replicates (default 0–9). Use -1 for the error-free reference.",
    )
    parser.add_argument("--inputs", nargs="+", choices=si_runs.INPUTS, default=si_runs.INPUTS)
    _run(parser.parse_args())

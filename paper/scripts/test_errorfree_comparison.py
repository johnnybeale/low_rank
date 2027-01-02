"""check the plotted Figure S1 values against the individual fits"""

from __future__ import annotations

import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.linalg import expm  # type: ignore[import-untyped]  # SciPy ships without stubs.

from paper.scripts import errorfree_comparison as comparison
from paper.scripts import supplementary_inputs as inputs
from paper.scripts.matched_populations import matched_populations


def test_standard_fits_match_uniform_archive() -> None:
    """Reconstruct both standard-tolerance errors from the separate noiseless archive."""
    # Noiseless simulations formerly defaulted to the deposited atomic B factors.
    results = comparison._paired_errors(comparison.SWEEP)
    with ZipFile(inputs.RUNS) as archive:
        for resolution in comparison.RESOLUTIONS:
            path = comparison.SWEEP / f"{resolution:.1f}.json"
            series = json.loads(path.read_text(encoding="utf-8"))
            assert series["noise"] is False
            assert series["delays"] == 28
            assert series["averaging_delays"] == 200
            assert np.isclose(series["occupancy"], 0.3)
            for name, *_ in comparison.INPUTS:
                member = f"runs/uniform/b30/{name}_{resolution:.1f}_-1.npz"
                with np.load(BytesIO(archive.read(member)), allow_pickle=False) as fit:
                    np.testing.assert_allclose(series["b_parameter"], fit["b_parameter"])
                    lifetimes = fit["tau_true"]
                    rates = fit["K"].diagonal(offset=-1)
                    log_errors = np.log(1 / (rates * lifetimes))
                    lifetime_error = 100 * np.expm1(np.sqrt(np.mean(log_errors**2)))
                    delays = np.geomspace(fit["t"][0], fit["t"][-1], 200)
                    truth = np.diag(1 / lifetimes, k=-1) - np.diag(np.r_[1 / lifetimes, 0.0])
                    expected = expm(delays[:, None, None] * truth)[:, :, 0].T
                    difference = matched_populations(fit, delays) - expected
                    population_error = 50 * np.mean(np.abs(difference).sum(axis=0))
                    observed = results[name, resolution, 0.0]
                    np.testing.assert_allclose(
                        [observed["lifetime_err_pct"], observed["wrong_state_pct"]],
                        [lifetime_error, population_error],
                        rtol=1e-8,
                    )


@pytest.mark.parametrize(
    ("panel", "floor", "metric"),
    [
        (0, 0.0, "lifetime_err_pct"),
        (1, 0.05, "lifetime_err_pct"),
        (2, 0.0, "wrong_state_pct"),
        (3, 0.05, "wrong_state_pct"),
    ],
)
def test_figure_s1_smoke(panel: int, floor: float, metric: str) -> None:
    """Check all markers against the same uncertainty sweep at both tolerances."""
    # The older unpaired baseline used a different time grid.
    figure = comparison._comparison(comparison._paired_errors(comparison.SWEEP))
    axis = figure.axes[panel]
    assert axis.get_yscale() == "log"
    reference, *series = axis.lines
    np.testing.assert_allclose(np.asarray(reference.get_ydata(), dtype=np.float64), 10.0)
    for line, name in zip(series, ("fofo", "dF", "dI"), strict=True):
        expected: list[float] = []
        for resolution in comparison.RESOLUTIONS:
            source = comparison.SWEEP / f"{resolution:.1f}.json"
            runs = json.loads(source.read_text(encoding="utf-8"))["runs"]
            (value,) = [
                run[metric]
                for run in runs
                if run["input"] == name and np.isclose(run["eps"], floor)
            ]
            expected.append(float(value))
        plotted = np.asarray(line.get_ydata(), dtype=np.float64)
        np.testing.assert_allclose(plotted, expected, rtol=1e-12)

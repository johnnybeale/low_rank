"""checks for the TtCarH delay series, noise scaling and archived baselines"""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from pdb_modelling.wilson import BModel
from pdb_modelling.wilson_design import grid, grid_scores
from pdb_modelling.wilson_design.settings import DELAY_COUNTS, INPUTS
from pdb_modelling.wilson_kinetics.occupancy import _fit, _Reference, _Series
from pdb_modelling.wilson_kinetics.run import sweep
from pdb_modelling.wilson_kinetics.settings import SEEDS


def test_design() -> None:
    # The nominal 28-delay series is the common origin of both sweeps.
    design = list(grid_scores._design())
    assert len(set(design)) == len(design) == 60
    assert sum(len(cond.seeds) for cond in design) == 635
    assert sum(-1 in cond.seeds for cond in design) == 35
    with ZipFile(grid_scores.REFERENCE) as archive:
        baseline = [
            row
            for cond in design
            if cond.delays == 28 and cond.scale == 1
            for seed in cond.seeds
            for row in grid_scores._baseline(cond, seed, archive)
        ]
        assert len(baseline) == 110
        assert all(row["status"] == "ok" for row in baseline)


def test_archived_delays_and_uncertainties() -> None:
    # The 177% plateau comes from the deterministic start, not a measured lifetime.
    q_medians = []
    starts = []
    for count in DELAY_COUNTS:
        condition = grid_scores._Condition(1.0, count, 1)
        original = [next(grid_scores._original(condition, seed)) for seed in SEEDS]
        q_medians.append(np.median(np.asarray([r["error_pct"] for r in original], dtype=float)))
        starts.append(sum(r["initial_grid"] == 1 for r in original))
    np.testing.assert_allclose(
        q_medians, [176.8, 5.653, 6.401, 3.620, 1.401, 1.775, 1.171], rtol=5e-4
    )
    assert starts == [7, 0, 0, 0, 0, 0, 0]
    for name, expected in zip(INPUTS, (25.89, 21.80), strict=True):
        rows = [
            row["error_pct"]
            for seed in SEEDS
            for row in grid_scores._original(grid_scores._Condition(1.0, 28, 8), seed)
            if row["input"] == name
        ]
        np.testing.assert_allclose(np.median(np.asarray(rows, dtype=float)), expected, atol=0.005)


@pytest.mark.parametrize(("delays", "scale"), [(8, 1), (28, 4)])
def test_grid_smoke(tmp_path: Path, delays: int, scale: int) -> None:
    # Reusing the unscaled dark would change both the differences and their weights.
    condition = grid_scores._Condition(3.0, delays, scale)
    series = grid._at_delays(_Series.prepare(BModel.UNIFORM, 3.0), delays)
    seed = 1
    reference = _Reference.measure(series, seed, scale=scale)
    delta, sigma = reference.differences(series, 30)
    params = dict(
        n_delays=delays, f=0.3, dmin=3.0, noise="donor", noise_scale=scale, b_model="uniform"
    )
    standard = sweep.simulate_data(params, seed)
    expected = np.sqrt(standard["sigF_d"] ** 2 + np.mean(standard["sigF_t"] ** 2, axis=0))
    np.testing.assert_array_equal(series.delays, standard["t"])
    np.testing.assert_array_equal(delta, standard["Ft_obs"] - standard["Fd_obs"])
    np.testing.assert_array_equal(sigma, expected)
    rows = _fit(series, reference, 30)
    path = condition.new_file(seed, root=tmp_path)
    grid._save(path, rows, delays, scale)
    scored = list(grid_scores._new(condition, seed, root=tmp_path))
    assert [row["input"] for row in scored] == list(INPUTS)
    assert all(row["status"] == "ok" for row in scored)
    path.write_text(path.read_text().replace(reference.donor, "OTHER"))
    with pytest.raises(grid_scores.GridScoreError, match="parameters"):
        list(grid_scores._new(condition, seed, root=tmp_path))


def test_invalid_grid_results() -> None:
    condition = grid_scores._Condition(2.0, 8, 1)
    failed = grid_scores._score(condition, 0, "qfofo", "uniform", None)
    assert failed["status"] == "failed"
    error = failed["error_pct"]
    assert isinstance(error, float)
    np.testing.assert_allclose(error, 1000.0)
    for invalid in (np.array([1, 2, 3, np.nan, 5]), np.arange(5, dtype=float), np.ones(6)):
        with pytest.raises(grid_scores.GridScoreError, match="Invalid sorted"):
            grid_scores._score(condition, 0, "qfofo", "uniform", invalid)

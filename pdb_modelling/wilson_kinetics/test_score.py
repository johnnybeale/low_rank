"""checks against the archived inputs, occupancy and map-weighting experiments"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from pdb_modelling.wilson import BModel
from pdb_modelling.wilson.settings import BANDS
from pdb_modelling.wilson_kinetics import score


def test_full_design(tmp_path: Path) -> None:
    # Discovering the design from completed files hid a missing occupancy folder.
    series = list(score._series(tmp_path / "runs"))
    assert len(series) == 305
    assert sum(s.seed == -1 for s in series) == 5
    assert len(set(series)) == len(series)


def test_original_scores_smoke(tmp_path: Path) -> None:
    """Reproduce all 330 archived measurements and the separate weighting controls."""
    # The original results store raw errors, including infinity for a missing step.
    source = score.ROOT / "paper" / "figures" / "csv" / "fig_part1_pooled_runs.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        expected = {
            (r["input"], float(r["resolution_A"]), int(r["seed"])): (
                min(float(r["e_tau_pct"]), 1000.0),
                float(r["m_wrong_pct"]),
            )
            for r in csv.DictReader(stream)
        }
    target = tmp_path / "scores.csv"
    score._write(target, score._rows(tmp_path / "runs", allow_partial=True))
    with target.open(encoding="utf-8", newline="") as stream:
        results = {
            (r["input"], float(r["resolution"]), int(r["seed"])): r for r in csv.DictReader(stream)
        }
    assert len(results) == 350
    assert len(expected) == 330
    for key, values in expected.items():
        fit = results[key]
        measured = (float(fit["step_error_pct"]), float(fit["population_error_pct"]))
        # Original figure data were saved to five significant figures.
        np.testing.assert_allclose(measured, values, rtol=5e-5)
    statuses = Counter(
        row["status"] for (name, _, seed), row in results.items() if name == "dI" and seed >= 0
    )
    assert statuses == {"ok": 42, "missing_step": 7, "capped": 1}
    # The original SI counted extra or missing transitions independently of failed fits.
    recovered = [sum(int(results["dI", d, s]["exact_chain"]) for s in range(10)) for d in BANDS]
    assert recovered == [7, 10, 10, 8, 7]
    q_main = [
        np.median([float(results["qfofo", d, s]["step_error_pct"]) for s in range(10)])
        for d in BANDS
    ]
    np.testing.assert_allclose(q_main, [1.775, 0.648, 1.010, 2.987, 4.943], atol=0.0005)
    # The q baseline of the separate weighting experiment is distinct at 1.0 Å.
    q_weight_test = [float(results["invsigma", 1.0, s]["weighting_q_error_pct"]) for s in range(10)]
    np.testing.assert_allclose(np.median(q_weight_test), 1.86, atol=0.005)


def test_wrong_step_preserves_decay_score() -> None:
    """A reversed lifetime assignment can give a perfect sorted decay score."""
    lifetimes = np.arange(1.0, 6.0)
    fitted = np.full((6, 28), 1 / 6)
    metrics = score._metrics(
        matrix=np.diag(1 / lifetimes[::-1], k=-1),
        fitted=fitted,
        truth=fitted,
        lifetimes=lifetimes,
        reference=lifetimes,
    )
    assert metrics.step_error_pct is not None
    assert metrics.step_error_pct > 100.0
    assert metrics.decay_error_pct is not None
    np.testing.assert_allclose(metrics.decay_error_pct, 0.0, atol=1e-12)
    assert metrics.exact_chain == 1


def test_archive_grid() -> None:
    """Check the 10% occupancy point against Supplementary Table S2."""
    scores = [
        score._grid_scores(score._Series(10, 1.0, seed, ("2ABB", "5SY4", "2VHA")[seed % 3]))
        for seed in range(10)
    ]
    for name, value in (("qfofo", 16.69), ("dF_sigma", 1.68)):
        errors = [fit[name].decay_error_pct for fit in scores]
        assert None not in errors
        np.testing.assert_allclose(np.median(np.asarray(errors, dtype=float)), value, atol=0.005)
        assert all(fit[name].step_error_pct is None for fit in scores)


def test_supplementary_donor_and_error_checks(tmp_path: Path) -> None:
    """Check pairing, missing fits and the stored sorted-decay error."""
    path = tmp_path / "1.0_0.csv"
    tau = ",".join(str(x) for x in score._reference("tau_true"))
    path.write_text(
        "model,resolution,occupancy,seed,donor,input,status,tau_1,tau_2,tau_3,tau_4,tau_5,error_pct\n"
        f"uniform,1.0,10,0,2ABB,qfofo,ok,{tau},0\n"
        "uniform,1.0,10,0,2ABB,dF_sigma,failed,,,,,,inf\n",
        encoding="utf-8",
    )
    series = score._Series(10, 1.0, 0, "2ABB")
    scores = score._supplementary_scores(path, series, BModel.UNIFORM)
    assert scores["qfofo"].decay_error_pct is not None
    np.testing.assert_allclose(scores["qfofo"].decay_error_pct, 0.0, atol=1e-12)
    assert scores["dF_sigma"].status == "failed"
    assert scores["dF_sigma"].decay_error_pct is not None
    np.testing.assert_allclose(scores["dF_sigma"].decay_error_pct, 1000.0)
    with pytest.raises(score.ComparisonError, match="Mismatched"):
        score._supplementary_scores(path, score._Series(10, 1.0, 0, "5SY4"), BModel.UNIFORM)
    path.write_text(
        path.read_text(encoding="utf-8").replace(f"{tau},0", f"{tau},88"), encoding="utf-8"
    )
    with pytest.raises(score.ComparisonError, match="disagrees"):
        score._supplementary_scores(path, series, BModel.UNIFORM)

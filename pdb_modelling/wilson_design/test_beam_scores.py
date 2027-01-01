"""regression checks for the three-day beamtime analysis"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pdb_modelling.wilson_design import beam_scores as beam
from pdb_modelling.wilson_kinetics.settings import SEEDS


def test_archive_smoke() -> None:
    # Matching only K, without its initial vector, biased some population scores.
    with (beam.ARCHIVE / "summary.csv").open(encoding="utf-8", newline="") as stream:
        archive = {
            beam._Condition(float(r["d"]), round(float(r["b"]) * 100), int(r["delays"])): r
            for r in csv.DictReader(stream)
        }
    assert len(archive) == 48
    assert set(archive) == set(beam._design())
    statuses: Counter[str] = Counter()
    for condition, expected in archive.items():
        rows = [beam._score(beam.ARCHIVE, condition, i, model="original") for i in SEEDS]
        assert len(rows) == int(expected["reps"]) == 10
        assert all(isinstance(row, beam._Score) for row in rows)
        statuses.update(row.status for row in rows)
        summary = beam._summary(rows)
        for name in (
            "median_err",
            "err_q25",
            "err_q75",
            "median_wrong_state",
            "riso_ld",
            "riso_base",
            "riso_dd",
            "ratio",
            "ratio_q25",
            "ratio_q75",
        ):
            # The original table stores four significant figures.
            value = summary[name]
            assert isinstance(value, float)
            np.testing.assert_allclose(float(f"{value:.4g}"), float(expected[name]), rtol=1e-12)
    assert statuses == {"ok": 419, "missing_step": 55, "capped": 6}


def test_paired_beamtime_scores() -> None:
    # The median of paired changes need not be the difference of the medians.
    original = [
        beam._Score(i, "5HIE", float(i + 1), 1.5, "ok", 0.12, 0.1, 0.11, 1.2) for i in SEEDS
    ]
    changes = [1.0] * 6 + [-5.0] * 4
    updated = [
        replace(row, step_error_pct=row.step_error_pct + change)
        for row, change in zip(original, changes, strict=True)
    ]
    result = beam._summary(updated, reference=original)
    assert result["lower"] == 4
    assert result["higher"] == 6
    assert result["at_most_10_pct"] == 10
    change = result["median_paired_change_pp"]
    assert isinstance(change, float)
    np.testing.assert_allclose(change, 1.0)
    with pytest.raises(beam.BeamtimeScoreError, match="seed"):
        beam._summary(updated[:-1], reference=original)
    with pytest.raises(beam.BeamtimeScoreError, match="donor"):
        beam._summary([replace(updated[0], donor="incorrect"), *updated[1:]], reference=original)


def test_verify_beamtime_metadata(tmp_path: Path) -> None:
    # An original run filed under the new model must never enter the comparison.
    condition = beam._Condition(2.0, 20, 30)
    with np.load(condition.path(beam.ARCHIVE, 0), allow_pickle=False) as archive:
        fit = dict(archive)
    path = condition.path(tmp_path, 0)
    with pytest.raises(beam.BeamtimeScoreError, match="Unexpected k_light"):
        beam._check_fit(
            {**fit, "k_light": np.asarray(1.0)}, condition, 0, model="original", path=path
        )
    with pytest.raises(beam.BeamtimeScoreError, match="No fitted trajectory"):
        beam._check_fit(
            {**fit, "failed": np.asarray(True)}, condition, 0, model="original", path=path
        )
    with pytest.raises(beam.BeamtimeScoreError, match="uniform B"):
        beam._check_fit(
            {**fit, "b_model": np.asarray("proportional")}, condition, 0, model="uniform", path=path
        )


def test_missing_and_capped_rates() -> None:
    # Only a missing forward rate contributes to the heatmap's dagger.
    rates = np.ones(5)
    for rate, status in ((0.0, "missing_step"), (1e-20, "capped")):
        error, actual = beam._step_error(np.diag(np.full(5, rate), k=-1), rates)
        np.testing.assert_allclose(error, 10_000.0)
        assert actual == status
    with pytest.raises(beam.BeamtimeScoreError, match="matrix"):
        beam._step_error(np.full((6, 6), np.nan), rates)


def test_donor_sensitivity() -> None:
    # Dropping a donor must exclude the same seeds from every schedule.
    donors = beam._donors(2.0)
    fits = {
        n: [
            beam._Score(i, donors[i % 3], 10000.0, 0.0, "capped", 0.1, 0.1, 0.1, 1.0) for i in SEEDS
        ]
        for n in (10, 20, 30)
    }
    rows = list(beam._sampling("uniform", 2.0, 20, fits))
    assert [r["retained"] for r in rows] == [10, 6, 7, 7]
    assert all(r["best_delays"] == "tie" for r in rows)
    fits[20].reverse()
    with pytest.raises(beam.BeamtimeScoreError, match="Unpaired"):
        list(beam._sampling("uniform", 2.0, 20, fits))
